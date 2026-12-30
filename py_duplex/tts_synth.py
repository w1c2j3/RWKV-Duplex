"""Unified 24 kHz streaming TTS synthesizer for RWKV-Duplex.

Supports:
  - 100% Pure All-RWKV `Rwkv7MelFlowTTS (V6) + Rwkv7VocosVocoder` (`tts_backend="rwkv"` / `"rwkv_pure"`,
    `0` Attention layers, `0` ConvTranspose1d upsamplers, `0` borrowed weights, `0` `qwen_tts`/`transformers`
    imports; monotonic duration-aligned OT-CFM + analytical `iSTFT` 24 kHz synthesis across Mandarin, English,
    and Code-Switching for 8 built-in anime voices, with seamless V5 fallback)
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
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def _has_speakable_text(text: str) -> bool:
    return bool(text and _SPEAKABLE_RE.search(text))


def _detect_tts_language(text: str) -> str:
    if text and not _CJK_RE.search(text) and _LATIN_RE.search(text):
        return "English"
    return "Chinese"


_CLAUSE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;\n])\s*")


def _weighted_speech_chars(s: str) -> float:
    return sum(2.2 if ord(ch) > 127 else 1.0 for ch in s)


def _split_melflow_clauses(clean_txt: str, min_clause_chars: int = 24) -> List[str]:
    """Keeps natural 1-2 sentence conversational replies unified so prosody & breath pauses flow smoothly,
    splitting multi-sentence paragraphs (`> 72` CJK chars or `> 158` ASCII chars) cleanly at sentence boundaries."""
    if not _has_speakable_text(clean_txt):
        return []
    max_w = 158.4  # ~72 Mandarin Hanzi or ~158 English ASCII chars (~25-30 English words)
    min_w = float(min_clause_chars) * 2.2
    if _weighted_speech_chars(clean_txt) <= max_w:
        return [clean_txt]
    raw_parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(clean_txt) if _has_speakable_text(p)]
    if len(raw_parts) <= 1:
        return [clean_txt]
    merged: List[str] = []
    buf = ""
    for part in raw_parts:
        buf = f"{buf} {part}".strip() if (buf and buf[-1].isascii() and part[0].isascii()) else f"{buf}{part}"
        if _weighted_speech_chars(buf) >= min_w:
            merged.append(buf)
            buf = ""
    if buf:
        if merged:
            sep = " " if (merged[-1][-1].isascii() and buf[0].isascii()) else ""
            merged[-1] = f"{merged[-1]}{sep}{buf}"
        else:
            merged.append(buf)
    return merged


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
        vocoder_model: Optional[str] = None,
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
        self._rwkv_talker = None
        self._rwkv_codec = None
        self._pure_vocoder = None
        self._is_pure_rwkv_v5: bool = False
        self._is_pure_melflow_v6: bool = False
        self._rwkv_speaker_ids: Dict[str, int] = {}
        self._rwkv_world_tok = None
        self._rwkv_ecapa_bank: Dict[str, torch.Tensor] = {}

        if tts_backend in {"rwkv", "rwkv7", "rwkv_talker", "rwkv_pure"}:
            force_pure = tts_backend == "rwkv_pure"
            self.tts_backend = "rwkv"
            self._init_rwkv_talker(models_dir, device, voice, tts_model, vocoder_model, force_pure=force_pure)
            return

        if tts_backend == "zipvoice":
            self._init_zipvoice(models_dir, voice)
            return

        self._init_qwen(models_dir, device, voice, tts_size, max_seq_len, tts_model)

    def _sync_cuda(self) -> None:
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def _init_rwkv_talker(
        self,
        models_dir: Path,
        device: str,
        voice: str,
        tts_model: Optional[str],
        vocoder_model: Optional[str] = None,
        force_pure: bool = True,
    ) -> None:
        import torch.nn.functional as F
        from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids
        from all_rwkv.talker.pure_rwkv_talker import Rwkv7PureTalkerV5, SPEAKER_IDS
        from all_rwkv.talker.pure_rwkv_vocoder import Rwkv7CausalVocoder
        from all_rwkv.talker.tokenizer import get_world_tokenizer

        if torch.cuda.is_available() and str(device).startswith("cuda"):
            torch.cuda.set_device(device)

        ckpt_candidates = []
        if tts_model:
            ckpt_candidates.append(Path(tts_model))
        ckpt_candidates.extend([
            models_dir / "pure_melflow_v6_bilingual.pt",
            models_dir / "bilingual_allrwkv_1p5b/pure_melflow_v6_bilingual.pt",
            models_dir / "pure_melflow_v6/best.pt",
            models_dir / "runs/pure_melflow_v6/best.pt",
            models_dir / "pure_talker_v5_bilingual.pt",
            models_dir / "bilingual_allrwkv_1p5b/pure_talker_v5_bilingual.pt",
            models_dir / "pure_talker_v5_s2/best.pt",
            models_dir / "runs/pure_talker_v5_s2/best.pt",
        ])
        ckpt_path = next((p for p in ckpt_candidates if p.is_file()), None)
        if ckpt_path is None:
            raise FileNotFoundError(
                "Pure RWKV-7 TTS checkpoint not found in: " + ", ".join(str(p) for p in ckpt_candidates)
            )

        dt = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        ck_head = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        arch = str(ck_head.get("arch", ""))
        del ck_head

        self._rwkv_speaker_ids = dict(SPEAKER_IDS)
        if arch in ("rwkv7_pure_melflow_v7", "rwkv7_pure_melflow_v6") or "melflow" in ckpt_path.name.lower():
            from all_rwkv.talker.pure_rwkv_melflow import Rwkv7MelFlowTTS
            from all_rwkv.talker.pure_rwkv_vocos import Rwkv7VocosVocoder

            self._is_pure_melflow_v6 = True
            self._is_pure_rwkv_v5 = True
            print(
                f"[tts-rwkv-pure] Loading 100% Pure RWKV-7 MelFlow ({arch or 'V7'}, `0` Attention) from {ckpt_path} on {device}...",
                flush=True,
            )
            self._rwkv_talker = Rwkv7MelFlowTTS.from_checkpoint(ckpt_path, device=device, dtype=dt)
            n_embd = 1024

            voc_candidates = []
            if vocoder_model:
                voc_candidates.append(Path(vocoder_model))
            voc_candidates.extend([
                ckpt_path.parent / "pure_vocos_24k.pt",
                models_dir / "pure_vocos_24k.pt",
                models_dir / "bilingual_allrwkv_1p5b/pure_vocos_24k.pt",
                ckpt_path.parent.parent / "pure_vocos_v1/best.pt",
                models_dir / "pure_vocos_v1/best.pt",
                models_dir / "runs/pure_vocos_v1/best.pt",
            ])
            voc_path = next((p for p in voc_candidates if p.is_file()), None)
            if voc_path is None:
                raise FileNotFoundError(
                    "Pure RWKV-7 Vocos 24kHz checkpoint not found in: " + ", ".join(str(p) for p in voc_candidates)
                )
            print(
                f"[tts-rwkv-pure] Loading 100% Pure RWKV-7 Vocos iSTFT 24kHz Vocoder (`0` Attention) from {voc_path}...",
                flush=True,
            )
            self._pure_vocoder = Rwkv7VocosVocoder.from_checkpoint(voc_path, device=device, dtype=dt)
        else:
            self._is_pure_rwkv_v5 = True
            print(
                f"[tts-rwkv-pure] Loading 100% Pure RWKV-7 Talker V5 (`0` Attention) from {ckpt_path} on {device}...",
                flush=True,
            )
            self._rwkv_talker = Rwkv7PureTalkerV5.from_checkpoint(ckpt_path, device=device, dtype=dt)
            n_embd = self._rwkv_talker.backbone.n_embd

            voc_candidates = []
            if vocoder_model:
                voc_candidates.append(Path(vocoder_model))
            voc_candidates.extend([
                ckpt_path.parent / "pure_vocoder_24k.pt",
                ckpt_path.parent / "pure_vocoder.pt",
                models_dir / "pure_vocoder_24k.pt",
                models_dir / "bilingual_allrwkv_1p5b/pure_vocoder_24k.pt",
                ckpt_path.parent.parent / "pure_vocoder_v1/best.pt",
                models_dir / "pure_vocoder_v1/best.pt",
                models_dir / "runs/pure_vocoder_v1/best.pt",
            ])
            voc_path = next((p for p in voc_candidates if p.is_file()), None)
            if voc_path is None:
                raise FileNotFoundError(
                    "Pure RWKV-7 Vocoder checkpoint not found in: " + ", ".join(str(p) for p in voc_candidates)
                )
            print(
                f"[tts-rwkv-pure] Loading 100% Pure RWKV-7 Causal 24kHz Vocoder (`0` Attention) from {voc_path}...",
                flush=True,
            )
            self._pure_vocoder = Rwkv7CausalVocoder.from_checkpoint(voc_path, device=device, dtype=dt)
            self._rwkv_world_tok = get_world_tokenizer()

        # Load 8-character ECAPA speaker embedding bank
        ecapa_candidates = [
            ckpt_path.parent / "speaker_init_embeds.pt",
            models_dir / "speaker_init_embeds.pt",
            models_dir / "bilingual_allrwkv_1p5b/speaker_init_embeds.pt",
            models_dir / "datasets/anime8_curated/speaker_init_embeds.pt",
            models_dir / "datasets_raw/anime8_meta/speaker_init_embeds.pt",
            ckpt_path.parent.parent.parent / "datasets_raw/anime8_meta/speaker_init_embeds.pt",
        ]
        ecapa_pt = next((p for p in ecapa_candidates if p.is_file()), None)
        self._rwkv_ecapa_bank = {}
        if ecapa_pt is not None:
            raw_eb = torch.load(str(ecapa_pt), map_location="cpu", weights_only=False)
            for k, v in raw_eb.items():
                emb = v["embed"] if isinstance(v, dict) else v
                self._rwkv_ecapa_bank[str(k).lower()] = F.normalize(emb.float(), dim=-1)
        if not self._rwkv_ecapa_bank:
            for spk in self._rwkv_speaker_ids:
                v_f = torch.zeros(n_embd, dtype=torch.float32)
                v_f[0] = 1.0
                self._rwkv_ecapa_bank[spk] = v_f

        self._voices = []
        for spk, _ in sorted(self._rwkv_speaker_ids.items(), key=lambda kv: kv[1]):
            lbl, tag = voice_display_label(spk)
            self._voices.append({"id": spk, "name": lbl, "tag": tag})
        low_v = (voice or "march7th").strip().lower()
        self.active_speaker = low_v if any(v["id"] == low_v for v in self._voices) else "march7th"
        self.is_custom_voice = True

        # Warmup through Pure RWKV-7 TTS + Pure Vocoder
        ec = self._rwkv_ecapa_bank[self.active_speaker]
        aid = self._rwkv_speaker_ids.get(self.active_speaker, 0) + 1
        if self._is_pure_melflow_v6:
            use_amp = torch.cuda.is_available() and str(self.device).startswith("cuda")
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
            with amp_ctx:
                mel_w, f0_w = self._rwkv_talker.synthesize_mel(
                    "你好呀，Nice to meet you!", ec, anime_spk_id=aid, return_f0=True
                )
                if mel_w.shape[-1] > 1:
                    _ = self._pure_vocoder.decode_mel(mel_w, f0_hz=f0_w)
            v_num = getattr(self._rwkv_talker.cfg, "version", 6)
            p_mode = getattr(self._pure_vocoder.cfg, "phase_mode", "inst_freq")
            ver_tag = f"Pure RWKV-7 MelFlow V{v_num} + Pure Vocos ({p_mode}) 24kHz"
        else:
            tids = self._rwkv_world_tok.encode("你好呀，Nice to meet you!")[:64]
            pids = text_to_phoneme_ids("你好呀，Nice to meet you!")
            codes = self._rwkv_talker.generate(
                ec,
                tids,
                pids,
                anime_spk_id=aid,
                max_frames=12,
                min_frames=6,
                temp_g0=0.62,
                top_k_g0=40,
                top_p_g0=0.92,
                temp_rest=0.45,
                top_k_rest=25,
                top_p_rest=0.95,
                rep_penalty=1.03,
                cfg_scale=1.55,
            )
            if codes.shape[0] > 0:
                _ = self._decode_rwkv_codes_24k(codes)
            ver_tag = "Pure RWKV-7 Talker V5 + Pure Vocoder"
        self._sync_cuda()
        print(
            f"[tts-rwkv-pure] Ready 100% {ver_tag} ({len(self._voices)} speakers, active={self.active_speaker}, chunk_size={self.chunk_size})!",
            flush=True,
        )

    def _decode_rwkv_codes_24k(self, codes_t: torch.Tensor) -> np.ndarray:
        if codes_t.numel() == 0:
            return np.zeros(0, dtype=np.float32)
        wav_t = self._pure_vocoder.decode_codes(codes_t.to(device=self.device, dtype=torch.long))
        return wav_t.detach().cpu().numpy().astype(np.float32, copy=False)

    def _synth_rwkv_full_24k(self, clean_txt: str) -> np.ndarray:
        spk = self.active_speaker if self.active_speaker in self._rwkv_ecapa_bank else "march7th"
        ec = self._rwkv_ecapa_bank[spk]
        aid = self._rwkv_speaker_ids.get(spk, 0) + 1
        if self._is_pure_melflow_v6:
            use_amp = torch.cuda.is_available() and str(self.device).startswith("cuda")
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
            with amp_ctx:
                mel, f0_hat = self._rwkv_talker.synthesize_mel(
                    clean_txt, ec, anime_spk_id=aid, return_f0=True
                )
                if mel.shape[-1] <= 1:
                    return np.zeros(0, dtype=np.float32)
                wav_t = self._pure_vocoder.decode_mel(mel, f0_hz=f0_hat)
            return wav_t.detach().cpu().numpy().astype(np.float32, copy=False)

        from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids

        tids = self._rwkv_world_tok.encode(clean_txt)[:160]
        pids = text_to_phoneme_ids(clean_txt)
        codes = self._rwkv_talker.generate(
            ecapa_embed=ec,
            text_ids=tids,
            ph_ids=pids,
            anime_spk_id=aid,
            max_frames=240,
            min_frames=6,
            temp_g0=0.62,
            top_k_g0=40,
            top_p_g0=0.92,
            temp_rest=0.45,
            top_k_rest=25,
            top_p_rest=0.95,
            rep_penalty=1.03,
            cfg_scale=1.55,
        )
        return self._decode_rwkv_codes_24k(codes)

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
    def _closemic_hp_and_norm(w: np.ndarray, target_rms: float = 0.088) -> np.ndarray:
        """Zero-phase `82 Hz` high-pass + median-anchored (`p58`) close-mic loudness + soft-knee `+6 dB` stress crest guard."""
        if len(w) < 96:
            return np.asarray(w, dtype=np.float32)
        wf = np.asarray(w, dtype=np.float32) - float(np.mean(w))
        sp = np.fft.rfft(wf)
        fq = np.fft.rfftfreq(len(wf), d=1.0 / float(SR_AUDIO))
        hp = 1.0 / np.sqrt(1.0 + (82.0 / np.maximum(fq, 1.0)) ** 4)
        hp[0] = 0.0
        wf = np.fft.irfft(sp * hp, n=len(wf)).astype(np.float32)
        hop_e = 240  # 10 ms envelope frames @ 24 kHz
        n_f = len(wf) // hop_e
        if n_f >= 3:
            fr_rms = np.sqrt(np.mean(wf[: n_f * hop_e].reshape(n_f, hop_e) ** 2, axis=1) + 1e-12)
            p95 = float(np.percentile(fr_rms, 95))
            act = fr_rms[fr_rms > max(0.008, p95 * 0.18)]
            if len(act) >= 2:
                # Smooth 20 ms soft-knee syllable crest limiter: prevents single +12 dB spikes while preserving natural +5.8 dB prosody!
                ref_lvl = float(np.percentile(act, 58))
                knee = max(1e-4, ref_lvl * 1.58)   # +3.97 dB linear passband
                ceil_extra = ref_lvl * 0.38        # asymptotes smoothly at ~1.96x (+5.85 dB max syllable crest)
                fr_pad = np.pad(fr_rms, (1, 1), mode="edge")
                fr_max3 = np.maximum(fr_pad[:-2], np.maximum(fr_pad[1:-1], fr_pad[2:]))
                fr_smooth = np.convolve(fr_pad, np.array([0.25, 0.50, 0.25], dtype=np.float32), mode="valid")
                fr_env = np.maximum(fr_rms, 0.65 * fr_max3 + 0.35 * fr_smooth)
                over = np.maximum(0.0, fr_env - knee)
                target_env = np.where(fr_env > knee, knee + ceil_extra * np.tanh(over / max(1e-5, ceil_extra)), fr_env)
                gain_f = np.clip(target_env / np.maximum(fr_env, 1e-6), 0.12, 1.0).astype(np.float32)
                t_cent = (np.arange(n_f, dtype=np.float32) + 0.5) * hop_e
                gain_s = np.interp(np.arange(len(wf), dtype=np.float32), t_cent, gain_f).astype(np.float32)
                wf = wf * gain_s
                # Re-measure p58 voiced level so short interjections ("Hello!", "嗨！") match full-sentence loudness!
                fr_post = np.sqrt(np.mean(wf[: n_f * hop_e].reshape(n_f, hop_e) ** 2, axis=1) + 1e-12)
                act_post = fr_post[fr_post > max(0.008, float(np.percentile(fr_post, 95)) * 0.18)]
                if len(act_post) >= 2:
                    anchor = float(np.percentile(act_post, 58))
                    max_g = 1.55 if (len(wf) < int(1.15 * SR_AUDIO)) else 2.35
                    wf = wf * min(max_g, (target_rms * 0.92) / max(1e-4, anchor))
        return np.clip(wf, -0.92, 0.92).astype(np.float32)

    @staticmethod
    def _postprocess(w: np.ndarray, add_tail_pause_s: float = 0.0) -> np.ndarray:
        w = trim_silence(w, SR_AUDIO, thresh=0.004, pad_ms=65)
        w = AssistantSynth._closemic_hp_and_norm(w, target_rms=0.088)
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
            language=_detect_tts_language(clean_txt),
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

        if self.tts_backend == "rwkv":
            if self._is_pure_melflow_v6 or self.chunk_size <= 0:
                if self.chunk_size <= 0:
                    raw_24k = self._synth_rwkv_full_24k(clean_txt)
                    if len(raw_24k) == 0:
                        return
                    yield self._postprocess(raw_24k, add_tail_pause_s=add_tail_pause_s), True, raw_24k, clean_txt
                    return

                clauses = _split_melflow_clauses(clean_txt)
                if not clauses:
                    return
                chunk_n = max(1920 * 3, int(self.chunk_size) * 1920)
                inter_pause = np.zeros(int(0.140 * SR_AUDIO), dtype=np.float32)
                raw_parts_v6: List[np.ndarray] = []
                prev_last_v6: Optional[float] = None

                for c_idx, clause_txt in enumerate(clauses):
                    if cancel_ev is not None and cancel_ev.is_set():
                        return
                    c_raw = self._synth_rwkv_full_24k(clause_txt)
                    if len(c_raw) == 0:
                        continue
                    out = c_raw.copy()
                    idx = np.where(np.abs(out) >= 0.008)[0]
                    if len(idx) > 0:
                        lo = max(0, int(idx[0]) - int(0.025 * SR_AUDIO))
                        hi = min(len(out), int(idx[-1]) + int(0.045 * SR_AUDIO))
                        out = out[lo:hi]
                    if len(out) == 0:
                        continue
                    out = self._closemic_hp_and_norm(out, target_rms=0.088)
                    fn = min(len(out) // 4, int(0.008 * SR_AUDIO))
                    if fn > 4:
                        ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float32)))
                        out[:fn] *= ramp
                        out[-fn:] *= ramp[::-1]
                    if c_idx > 0 and len(inter_pause) > 0:
                        out = np.concatenate([inter_pause, out]).astype(np.float32)
                    if prev_last_v6 is not None:
                        out = smooth_chunk_boundary(prev_last_v6, out, CROSSFADE_SAMPLES)
                    raw_parts_v6.append(out)
                    for pos in range(0, len(out), chunk_n):
                        if cancel_ev is not None and cancel_ev.is_set():
                            return
                        sub = out[pos : pos + chunk_n]
                        prev_last_v6 = float(sub[-1])
                        yield sub, False, None, clean_txt

                if cancel_ev is not None and cancel_ev.is_set():
                    return
                if not raw_parts_v6 or prev_last_v6 is None:
                    return
                full_raw_v6 = np.concatenate(raw_parts_v6).astype(np.float32)
                fade_n = int(0.010 * SR_AUDIO)
                tail_ramp = (
                    prev_last_v6 * 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
                ).astype(np.float32)
                pause_n = max(int(0.004 * SR_AUDIO), int(round(add_tail_pause_s * SR_AUDIO)))
                tail_chunk = np.concatenate([tail_ramp, np.zeros(pause_n, dtype=np.float32)]).astype(np.float32)
                yield tail_chunk, True, full_raw_v6, clean_txt
                return

            from all_rwkv.talker.g2p_bilingual import text_to_phoneme_ids

            tids = self._rwkv_world_tok.encode(clean_txt)[:160]
            pids = text_to_phoneme_ids(clean_txt)
            spk = self.active_speaker if self.active_speaker in self._rwkv_ecapa_bank else "march7th"
            ec = self._rwkv_ecapa_bank[spk]
            aid = self._rwkv_speaker_ids.get(spk, 0) + 1
            stream_st = self._rwkv_talker.prefill_stream(
                ecapa_embed=ec,
                text_ids=tids,
                ph_ids=pids,
                anime_spk_id=aid,
                max_frames=240,
                min_frames=6,
                cfg_scale=1.55,
            )
            first_chunk = max(3, min(4, int(self.chunk_size)))
            steady_chunk = max(6, int(self.chunk_size))
            voc_stream = self._pure_vocoder.init_stream() if self._is_pure_rwkv_v5 else None
            ctx_overlap = 6  # Used only for legacy V4 non-stateful codec decode
            samples_per_frame = 1920  # Exact 12.5 Hz @ 24,000 Hz (1920 samples/frame)
            all_frames: List[List[int]] = []
            emitted_frames = 0
            raw_parts: List[np.ndarray] = []
            prev_last: Optional[float] = None

            while not stream_st.finished and stream_st.step < stream_st.hard_cap:
                if cancel_ev is not None and cancel_ev.is_set():
                    return
                cur_step_chunk = first_chunk if emitted_frames == 0 else steady_chunk
                for _ in range(cur_step_chunk):
                    step_res = self._rwkv_talker.step_one_frame(
                        stream_st,
                        temp_g0=0.62,
                        top_k_g0=40,
                        top_p_g0=0.92,
                        temp_rest=0.45,
                        top_k_rest=25,
                        top_p_rest=0.95,
                        rep_penalty=1.03,
                    )
                    fc = step_res[0] if isinstance(step_res, tuple) else step_res
                    if fc is None:
                        break
                    all_frames.append(fc)

                new_total = len(all_frames)
                if new_total <= emitted_frames:
                    break
                if voc_stream is not None:
                    new_codes = torch.tensor(all_frames[emitted_frames:new_total], dtype=torch.long)
                    c_24k = self._pure_vocoder.step_codes(voc_stream, new_codes).detach().cpu().numpy().astype(np.float32, copy=False)
                else:
                    win_start = max(0, emitted_frames - ctx_overlap)
                    ctx_n = emitted_frames - win_start
                    win_codes = torch.tensor(all_frames[win_start:new_total], dtype=torch.long)
                    win_24k = self._decode_rwkv_codes_24k(win_codes)
                    c_24k = win_24k[ctx_n * samples_per_frame :]
                emitted_frames = new_total
                if len(c_24k) == 0:
                    continue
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
                prev_last * 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_n, dtype=np.float32)))
            ).astype(np.float32)
            pause_n = max(int(0.004 * SR_AUDIO), int(round(add_tail_pause_s * SR_AUDIO)))
            tail_chunk = np.concatenate([tail_ramp, np.zeros(pause_n, dtype=np.float32)]).astype(np.float32)
            yield tail_chunk, True, full_raw, clean_txt
            return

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
                language=_detect_tts_language(clean_txt),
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
            if self.tts_backend == "rwkv":
                raw_24k = self._synth_rwkv_full_24k(clean_txt)
            elif self.tts_backend == "zipvoice":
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
                    language=_detect_tts_language(clean_txt),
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
