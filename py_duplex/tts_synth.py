"""Unified 24 kHz streaming TTS synthesizer for RWKV-Duplex.

Supports:
  - Custom multi-speaker `Qwen3-TTS-12Hz-0.6B-Anime8` (O(1) speaker switching, 4-frame CUDA-Graph streaming,
    4 ms zero-loss C0/C1 cosine boundary smoothing for click-free, phase-intact streaming)
  - `Qwen3-TTS-12Hz-{0.6B,1.7B}-Base` zero-shot ICL cloning (cached studio anchor prompt)
  - `ZipVoice-Distill` INT8 ONNX on CPU (0 MiB GPU VRAM fallback)
"""
from __future__ import annotations

import contextlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from py_duplex.audio_utils import (
    CROSSFADE_SAMPLES,
    SR_AUDIO,
    load_wav_mono,
    resample_linear,
    smooth_chunk_boundary,
    trim_silence,
)
from py_duplex.config import ROOT
from py_duplex.tts_expressive import (
    EMOTION_MAP,
    MARCH7TH_VOICE_BANK,
    parse_emotion_and_clean,
)
from py_duplex.voices import voice_display_label

VIVIAN_REF = (
    ROOT / "build/v4_inputs/vivian.wav",
    "今天的天气真好，我们一起去江边走走吧，顺便拍几张照片。",
)
_SPEAKABLE_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7afA-Za-z0-9]")


def _has_speakable_text(text: str) -> bool:
    return bool(text and _SPEAKABLE_RE.search(text))


def tts_path(models_dir: Path, variant: str, tts_size: str = "1.7B") -> str:
    name = f"Qwen3-TTS-12Hz-{tts_size}-{variant}"
    local = models_dir / name
    return str(local) if local.is_dir() else f"Qwen/{name}"


class AssistantSynth:
    """Unified 24 kHz streaming TTS backend for both Web/Mobile server and offline vocal demo."""

    def __init__(
        self,
        models_dir: Path,
        device: str,
        voice: str,
        tts_backend: str = "qwen",
        tts_size: str = "0.6B",
        max_seq_len: int = 256,
        chunk_size: int = 4,
        tts_model: Optional[str] = None,
    ) -> None:
        self.bank = MARCH7TH_VOICE_BANK if voice == "march7th" else {"neutral": VIVIAN_REF}
        self.device = device
        self.tts_backend = tts_backend
        self.tts_size = tts_size
        self.chunk_size = max(0, int(chunk_size))
        self.is_custom_voice = False
        self._voices: List[Dict[str, str]] = []
        self.active_speaker: str = voice
        rw, rt = self.bank["neutral"]
        self.anchor_wav = str(rw)
        self.anchor_txt = rt
        self._anchor_prompt = None
        self._zipvoice_tts = None
        self._zipvoice_ref_samples: List[float] = []
        self._zipvoice_ref_sr: int = SR_AUDIO

        if tts_backend == "zipvoice":
            self._init_zipvoice(models_dir, voice)
            return

        self._init_qwen(models_dir, device, voice, tts_size, max_seq_len, tts_model)

    def _sync_cuda(self) -> None:
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def _init_zipvoice(self, models_dir: Path, voice: str) -> None:
        import sherpa_onnx

        zdir = models_dir / "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
        if not zdir.is_dir():
            raise FileNotFoundError(f"ZipVoice INT8 model dir not found: {zdir}")
        print(f"[tts] Assistant voice: {voice} (ZipVoice-Distill INT8 CPU, 0 MiB VRAM)", flush=True)
        tts_cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                zipvoice=sherpa_onnx.OfflineTtsZipvoiceModelConfig(
                    tokens=str(zdir / "tokens.txt"),
                    encoder=str(zdir / "encoder.int8.onnx"),
                    decoder=str(zdir / "decoder.int8.onnx"),
                    vocoder=str(zdir / "vocos_24khz.onnx"),
                    data_dir=str(zdir / "espeak-ng-data"),
                    lexicon=str(zdir / "lexicon.txt"),
                ),
                num_threads=8,
                provider="cpu",
            )
        )
        self._zipvoice_tts = sherpa_onnx.OfflineTts(tts_cfg)
        ref_path = Path(self.anchor_wav)
        if not ref_path.is_file():
            ref_path = zdir / "ref_nahida_24k.wav"
            self.anchor_txt = "在以前的研究里。"
        raw, sr_a = load_wav_mono(ref_path)
        self._zipvoice_ref_samples = resample_linear(raw, sr_a, SR_AUDIO).tolist()
        self._zipvoice_ref_sr = SR_AUDIO
        lbl, tag = voice_display_label(voice)
        self._voices = [{"id": voice, "name": lbl, "tag": tag}]
        self.active_speaker = voice
        print("[tts] Ready (CPU INT8)!", flush=True)

    def _init_qwen(
        self,
        models_dir: Path,
        device: str,
        voice: str,
        tts_size: str,
        max_seq_len: int,
        tts_model: Optional[str],
    ) -> None:
        from faster_qwen3_tts import FasterQwen3TTS

        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.set_device(device)

        if tts_model:
            model_ref = tts_model
        else:
            anime_best = models_dir / f"Qwen3-TTS-12Hz-{tts_size}-Anime8" / "best"
            if anime_best.is_dir() and (anime_best / "model.safetensors").is_file():
                model_ref = str(anime_best)
            else:
                model_ref = tts_path(models_dir, "Base", tts_size=tts_size)

        print(
            f"[tts] Loading {model_ref} (voice={voice}, max_seq_len={max_seq_len}, chunk_size={self.chunk_size})",
            flush=True,
        )
        self.model = FasterQwen3TTS.from_pretrained(
            model_ref,
            device=device,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            max_seq_len=max_seq_len,
        )
        # Lock low-variance acoustic codebook sampling (RVQ 1..15) BEFORE CUDA Graph capture
        pg = getattr(self.model, "predictor_graph", None)
        if pg is not None:
            pg.temperature = 0.45
            pg.top_k = 20
            pg.top_p = 0.85

        self.is_custom_voice = getattr(self.model.model.model, "tts_model_type", "") == "custom_voice"
        if self.is_custom_voice:
            spk_map = getattr(self.model.model.model.config.talker_config, "spk_id", None) or {}
            ordered = sorted(spk_map.items(), key=lambda kv: kv[1])
            meta_file = Path(model_ref) / "voices_meta.json"
            meta_zh: Dict[str, str] = {}
            if meta_file.is_file():
                try:
                    for item in json.loads(meta_file.read_text(encoding="utf-8")).get("speakers", []):
                        meta_zh[str(item["id"]).lower()] = str(item.get("name_zh", item["id"]))
                except Exception:
                    pass
            self._voices = []
            for sid_name, _ in ordered:
                low = sid_name.lower()
                lbl, tag = voice_display_label(low, meta_zh.get(low, sid_name))
                self._voices.append({"id": low, "name": lbl, "tag": tag})
            valid_ids = {v["id"] for v in self._voices}
            if voice.lower() in valid_ids:
                self.active_speaker = voice.lower()
            elif "march7th" in valid_ids:
                self.active_speaker = "march7th"
            elif self._voices:
                self.active_speaker = self._voices[0]["id"]

            warm_kw: Dict[str, Any] = dict(
                text="你好呀，很高兴见到你。",
                speaker=self.active_speaker,
                language="Chinese",
                max_new_tokens=32,
                temperature=0.55,
                top_k=30,
                top_p=0.90,
                repetition_penalty=1.05,
            )
            if self.chunk_size > 0 and hasattr(self.model, "generate_custom_voice_streaming"):
                with contextlib.closing(
                    self.model.generate_custom_voice_streaming(**warm_kw, chunk_size=self.chunk_size)
                ) as warm_gen:
                    for _ in warm_gen:
                        pass
            else:
                self.model.generate_custom_voice(**warm_kw)
            self._sync_cuda()
            print(
                f"[tts] Ready CustomVoice ({len(self._voices)} speakers, active={self.active_speaker}, chunk_size={self.chunk_size})!",
                flush=True,
            )
            return

        raw, sr_a = load_wav_mono(self.anchor_wav)
        anc_24k = resample_linear(raw, sr_a, SR_AUDIO)
        self.anchor_spk_emb = self.model.model.model.extract_speaker_embedding(anc_24k, SR_AUDIO)
        try:
            self._anchor_prompt = self.model.model.create_voice_clone_prompt(
                ref_audio=(anc_24k, SR_AUDIO),
                ref_text=self.anchor_txt,
                x_vector_only_mode=False,
            )
            self._anchor_prompt[0].ref_spk_embedding = self.anchor_spk_emb
        except Exception:
            self._anchor_prompt = None

        lbl, tag = voice_display_label(voice)
        self._voices = [{"id": voice, "name": lbl, "tag": tag}]
        self.active_speaker = voice

        warm_kw = dict(
            text="嗨，我是三月七。",
            language="Chinese",
            max_new_tokens=32,
            temperature=0.45,
            top_k=20,
            top_p=0.85,
            repetition_penalty=1.05,
        )
        if self._anchor_prompt is not None:
            warm_kw["voice_clone_prompt"] = self._anchor_prompt
            warm_kw["ref_text"] = self.anchor_txt
        else:
            warm_kw["ref_audio"] = self.anchor_wav
            warm_kw["ref_text"] = self.anchor_txt
        if self.chunk_size > 0 and hasattr(self.model, "generate_voice_clone_streaming"):
            with contextlib.closing(
                self.model.generate_voice_clone_streaming(**warm_kw, chunk_size=self.chunk_size)
            ) as warm_gen:
                for _ in warm_gen:
                    pass
        else:
            self.model.generate_voice_clone(**warm_kw)
        self._sync_cuda()
        print(f"[tts] Ready (chunk_size={self.chunk_size})!", flush=True)

    def available_voices(self) -> List[Dict[str, str]]:
        return list(self._voices)

    def has_voice(self, voice_id: str) -> bool:
        vid = (voice_id or "").strip().lower()
        return bool(vid) and any(v["id"] == vid for v in self._voices)

    def set_voice(self, voice_id: str) -> bool:
        vid = (voice_id or "").strip().lower()
        if self.has_voice(vid):
            self.active_speaker = vid
            return True
        return False

    @staticmethod
    def _postprocess(w: np.ndarray, add_tail_pause_s: float = 0.0) -> np.ndarray:
        w = trim_silence(w, SR_AUDIO, thresh=0.004, pad_ms=65)
        w = np.clip(w * 0.85, -0.94, 0.94).astype(np.float32)
        fn = min(len(w) // 4, int(0.012 * SR_AUDIO))
        if fn > 4:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float32)))
            w[:fn] *= ramp
            w[-fn:] *= ramp[::-1]
        if add_tail_pause_s > 0.0:
            w = np.concatenate([w, np.zeros(int(round(add_tail_pause_s * SR_AUDIO)), dtype=np.float32)])
        return w

    def _build_qwen_gen_kwargs(
        self,
        clean_txt: str,
        prev_raw: Optional[np.ndarray],
        prev_txt: str,
    ) -> Dict[str, Any]:
        gen_kw: Dict[str, Any] = dict(
            text=clean_txt,
            language="Chinese",
            max_new_tokens=220,
            temperature=0.45,
            top_k=20,
            top_p=0.85,
            repetition_penalty=1.05,
        )
        if prev_raw is not None and len(prev_raw) > 0 and prev_txt:
            tail_sil = np.zeros(int(0.35 * SR_AUDIO), dtype=np.float32)
            ref_arr = np.concatenate([prev_raw[-int(6.0 * SR_AUDIO):], tail_sil]).astype(np.float32)
            p_items = self.model.model.create_voice_clone_prompt(
                ref_audio=(ref_arr, SR_AUDIO),
                ref_text=prev_txt,
                x_vector_only_mode=False,
            )
            p_items[0].ref_spk_embedding = self.anchor_spk_emb
            gen_kw["voice_clone_prompt"] = p_items
            gen_kw["ref_text"] = prev_txt
        elif self._anchor_prompt is not None:
            gen_kw["voice_clone_prompt"] = self._anchor_prompt
            gen_kw["ref_text"] = self.anchor_txt
        else:
            gen_kw["ref_audio"] = self.anchor_wav
            gen_kw["ref_text"] = self.anchor_txt
        return gen_kw

    def iter_segment_chunks(
        self,
        seg: Dict[str, Any],
        prev_raw: Optional[np.ndarray] = None,
        prev_txt: str = "",
        add_tail_pause_s: float = 0.115,
        cancel_ev: Any = None,
    ):
        """True sub-segment streaming TTS generator with zero-loss C0/C1 boundary smoothing.

        Yields `(chunk_f32_24k, is_last, full_raw_24k_or_none, clean_txt)`.
        """
        emo_key = EMOTION_MAP.get(seg.get("emotion", "自然"), "neutral")
        _, clean_txt = parse_emotion_and_clean(str(seg.get("text", "")), default_emotion=emo_key)
        if not _has_speakable_text(clean_txt):
            return

        if torch.cuda.is_available() and self.tts_backend != "zipvoice" and str(self.device).startswith("cuda"):
            torch.cuda.set_device(self.device)

        if self.tts_backend == "zipvoice":
            aud = self._zipvoice_tts.generate(
                clean_txt,
                prompt_text=self.anchor_txt,
                prompt_samples=self._zipvoice_ref_samples,
                sample_rate=self._zipvoice_ref_sr,
                speed=1.02,
                num_steps=6,
            )
            raw_24k = resample_linear(
                np.asarray(aud.samples, dtype=np.float32), int(aud.sample_rate), SR_AUDIO
            )
            yield self._postprocess(raw_24k, add_tail_pause_s=add_tail_pause_s), True, raw_24k, clean_txt
            return

        if self.is_custom_voice:
            cv_kw: Dict[str, Any] = dict(
                text=clean_txt,
                speaker=self.active_speaker,
                language="Chinese",
                max_new_tokens=220,
                temperature=0.55,
                top_k=30,
                top_p=0.90,
                repetition_penalty=1.05,
            )
            if self.chunk_size <= 0 or not hasattr(self.model, "generate_custom_voice_streaming"):
                wavs, sr = self.model.generate_custom_voice(**cv_kw)
                raw_24k = resample_linear(
                    np.asarray(wavs[0] if isinstance(wavs, (list, tuple)) else wavs, dtype=np.float32).reshape(-1),
                    int(sr),
                    SR_AUDIO,
                )
                yield self._postprocess(raw_24k, add_tail_pause_s=add_tail_pause_s), True, raw_24k, clean_txt
                return
            gen = self.model.generate_custom_voice_streaming(**cv_kw, chunk_size=self.chunk_size)
        else:
            gen_kw = self._build_qwen_gen_kwargs(clean_txt, prev_raw, prev_txt)
            if self.chunk_size <= 0 or not hasattr(self.model, "generate_voice_clone_streaming"):
                wavs, sr = self.model.generate_voice_clone(**gen_kw)
                raw_24k = resample_linear(
                    np.asarray(wavs[0] if isinstance(wavs, (list, tuple)) else wavs, dtype=np.float32).reshape(-1),
                    int(sr),
                    SR_AUDIO,
                )
                yield self._postprocess(raw_24k, add_tail_pause_s=add_tail_pause_s), True, raw_24k, clean_txt
                return
            gen = self.model.generate_voice_clone_streaming(**gen_kw, chunk_size=self.chunk_size)

        raw_parts: List[np.ndarray] = []
        prev_last: Optional[float] = None

        with contextlib.closing(gen) as stream:
            for audio_chunk, sr, _timing in stream:
                if cancel_ev is not None and cancel_ev.is_set():
                    return
                arr = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
                if len(arr) == 0:
                    continue
                c_24k = resample_linear(arr, int(sr), SR_AUDIO)
                raw_parts.append(c_24k)
                out = c_24k.copy()
                if prev_last is None:
                    idx = np.where(np.abs(out) >= 0.004)[0]
                    if len(idx) > 0:
                        lo = max(0, int(idx[0]) - int(0.025 * SR_AUDIO))
                        out = out[lo:]
                    if len(out) == 0:
                        continue
                    out = np.clip(out * 0.85, -0.94, 0.94).astype(np.float32)
                    fn = min(len(out) // 4, int(0.006 * SR_AUDIO))
                    if fn > 4:
                        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float32)))
                        out[:fn] *= ramp
                else:
                    out = np.clip(out * 0.85, -0.94, 0.94).astype(np.float32)
                    out = smooth_chunk_boundary(prev_last, out, CROSSFADE_SAMPLES)

                prev_last = float(out[-1])
                yield out, False, None, clean_txt

        if cancel_ev is not None and cancel_ev.is_set():
            return
        if not raw_parts or prev_last is None:
            return

        full_raw = np.concatenate(raw_parts).astype(np.float32)
        fade_n = int(0.010 * SR_AUDIO)
        tail_ramp = (
            prev_last
            * 0.5
            * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
        ).astype(np.float32)
        pause_n = max(int(0.004 * SR_AUDIO), int(round(add_tail_pause_s * SR_AUDIO)))
        tail_chunk = np.concatenate([tail_ramp, np.zeros(pause_n, dtype=np.float32)]).astype(np.float32)
        yield tail_chunk, True, full_raw, clean_txt

    def iter_turn_segments(self, segments: List[Dict[str, Any]]):
        """Yields each synthesized 24 kHz segment upon completion (blocking-per-segment fallback)."""
        if torch.cuda.is_available() and self.tts_backend != "zipvoice" and str(self.device).startswith("cuda"):
            torch.cuda.set_device(self.device)
        prev_raw: Optional[np.ndarray] = None
        prev_txt: str = ""
        n_segs = len(segments)
        for idx, seg in enumerate(segments):
            emo_key = EMOTION_MAP.get(seg.get("emotion", "自然"), "neutral")
            _, clean_txt = parse_emotion_and_clean(str(seg.get("text", "")), default_emotion=emo_key)
            if not _has_speakable_text(clean_txt):
                yield np.zeros(0, dtype=np.float32)
                continue
            if self.tts_backend == "zipvoice":
                aud = self._zipvoice_tts.generate(
                    clean_txt,
                    prompt_text=self.anchor_txt,
                    prompt_samples=self._zipvoice_ref_samples,
                    sample_rate=self._zipvoice_ref_sr,
                    speed=1.02,
                    num_steps=6,
                )
                raw_24k = resample_linear(np.asarray(aud.samples, dtype=np.float32), int(aud.sample_rate), SR_AUDIO)
            elif self.is_custom_voice:
                wavs, sr = self.model.generate_custom_voice(
                    text=clean_txt,
                    speaker=self.active_speaker,
                    language="Chinese",
                    max_new_tokens=220,
                    temperature=0.55,
                    top_k=30,
                    top_p=0.90,
                    repetition_penalty=1.05,
                )
                raw_24k = resample_linear(
                    np.asarray(wavs[0] if isinstance(wavs, (list, tuple)) else wavs, dtype=np.float32).reshape(-1),
                    int(sr),
                    SR_AUDIO,
                )
            else:
                gen_kw = self._build_qwen_gen_kwargs(clean_txt, prev_raw, prev_txt)
                wavs, sr = self.model.generate_voice_clone(**gen_kw)
                raw_24k = resample_linear(
                    np.asarray(wavs[0] if isinstance(wavs, (list, tuple)) else wavs, dtype=np.float32).reshape(-1),
                    int(sr),
                    SR_AUDIO,
                )
            prev_raw = raw_24k
            prev_txt = clean_txt
            tail_pause = 0.22 if idx + 1 < n_segs else 0.0
            yield self._postprocess(raw_24k, add_tail_pause_s=tail_pause)

    def synth_turn_segments(self, segments: List[Dict[str, Any]]) -> List[np.ndarray]:
        return list(self.iter_turn_segments(segments))
