"""Expressive Multi-Emotion 24kHz Async Streaming TTS Engines (`Qwen3-TTS-1.7B` & `ZipVoice` fallback).

Primary Engine (`ExpressiveQwen3TTS`):
  - Uses CUDA-Graph accelerated `FasterQwen3TTS` (`Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`, `speaker="Vivian"`).
  - Rich natural-language Chinese emotion & prosody `instruct` prompts per sentence (`happy`, `curious`,
    `warm`, `serious`, `neutral`).
  - Thread-affine CUDA Graph capture & replay inside `_worker_loop` on the exact target `device`.
"""
from __future__ import annotations

import collections
import contextlib
import importlib.util
import math
import os
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if importlib.util.find_spec("sherpa_onnx") is None:
    _VENV_SP = (
        ROOT
        / ".venv"
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    if _VENV_SP.is_dir() and str(_VENV_SP) not in sys.path:
        sys.path.append(str(_VENV_SP))

import numpy as np
import torch

from py_duplex.audio_utils import load_wav_mono, resample_linear

OUT_SR = 24000
OUT_FRAME_SAMPLES = 1920  # 80ms @ 24kHz
FADE_OUT_SAMPLES = 480    # 20ms cosine fade-out

_EMOTION_KEYWORDS = r"开心|轻松|好奇|关切|温柔|认真|自然|惊喜|调侃|兴奋|心疼|happy|curious|warm|serious|neutral"
EMOTION_TAG_RE = re.compile(rf"[\[【]\s*({_EMOTION_KEYWORDS})\s*[\]】]", re.IGNORECASE)
_DANGLING_LEAD_EMO_RE = re.compile(rf"^\s*({_EMOTION_KEYWORDS})\s*[\]】]", re.IGNORECASE)
_DANGLING_TRAIL_EMO_RE = re.compile(rf"[\[【]\s*({_EMOTION_KEYWORDS})\s*$", re.IGNORECASE)

EMOTION_MAP = {
    "开心": "happy",
    "轻松": "happy",
    "惊喜": "happy",
    "兴奋": "happy",
    "happy": "happy",
    "好奇": "curious",
    "调侃": "curious",
    "curious": "curious",
    "关切": "warm",
    "温柔": "warm",
    "心疼": "warm",
    "warm": "warm",
    "认真": "serious",
    "serious": "serious",
    "自然": "neutral",
    "neutral": "neutral",
}

# Restrained, authentic everyday Mandarin conversational directs
QWEN3_EMOTION_INSTRUCTS: Dict[str, Optional[str]] = {
    "neutral": "语气轻松自然，像平时聊天一样。",
    "happy": "语气稍微轻松一点，像平时聊天那样自然。",
    "curious": "语气自然随和，像平时聊天发问一样。",
    "warm": "语气温和自然，像平时随口提醒朋友一样。",
    "serious": "语气清晰自然，像平时认真解释一件事一样。",
}

EMOJI_STRIP_RE = re.compile(
    r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0000FE0F*#`~～]+"
)
_CJK_PLUS_CJK_RE = re.compile(r"(?<=[\u4e00-\u9fff])\+(?=[\u4e00-\u9fff])")


@dataclass
class VoiceProfile:
    name: str
    samples: List[float]
    sample_rate: int
    prompt_text: str
    speed: float
    num_steps: int = 6


def _load_wav_resampled(wav_path: Path, target_sr: int = 24000) -> Tuple[List[float], int]:
    arr, sr = load_wav_mono(wav_path)
    if sr != target_sr and len(arr) > 0:
        arr = resample_linear(arr, sr, target_sr)
    return arr.tolist(), target_sr


def parse_emotion_and_clean(text: str, default_emotion: str = "neutral") -> Tuple[str, str]:
    """Extracts leading/embedded emotion tag (`[开心]` / `【关切】` / split brackets) and cleans non-spoken markup."""
    emo = default_emotion
    m = EMOTION_TAG_RE.search(text)
    if m:
        raw_tag = m.group(1).strip().lower()
        emo = EMOTION_MAP.get(raw_tag, default_emotion)
        text = EMOTION_TAG_RE.sub("", text)
    else:
        m_lead = _DANGLING_LEAD_EMO_RE.search(text)
        if m_lead:
            emo = EMOTION_MAP.get(m_lead.group(1).strip().lower(), default_emotion)
            text = _DANGLING_LEAD_EMO_RE.sub("", text)
        m_trail = _DANGLING_TRAIL_EMO_RE.search(text)
        if m_trail:
            if emo == default_emotion:
                emo = EMOTION_MAP.get(m_trail.group(1).strip().lower(), default_emotion)
            text = _DANGLING_TRAIL_EMO_RE.sub("", text)

    # Convert numeric Celsius temperatures, ISO dates, parentheticals, and CJK `+` to natural spoken Chinese
    text = re.sub(r"[（(]\d{4}-\d{2}-\d{2}[)）]", "", text)
    text = re.sub(r"[（(]([^（）()]{1,24})[)）]", r"，\1，", text)
    text = re.sub(r"(?<![0-9A-Za-z])-\s*(\d+(?:\.\d+)?)\s*(?:°C|℃|度)?(?=\s*(?:到|至))", r"零下\1", text)
    text = re.sub(r"(?<![0-9A-Za-z])-\s*(\d+(?:\.\d+)?)\s*(?:°C|℃|度)", r"零下\1度", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(?:°C|℃)", r"\1度", text)
    text = _CJK_PLUS_CJK_RE.sub("配", text)
    # Clean bracketed stage directions (ASCII & full-width) plus dangling split brackets at segment edges
    text = re.sub(r"[\[【][^\]】]{1,16}[\]】]", "", text)
    text = re.sub(r"^\s*[^\[【\s，。？！,?!]{0,12}[\]】]\s*", "", text)
    text = re.sub(r"\s*[\[【][^\]】，。？！,?!]{0,16}\s*$", "", text)
    text = re.sub(r"[\[\]【】]", "", text)
    text = re.sub(r"^\s*[\d]+[\.、\)]\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-•·]\s*", "", text, flags=re.MULTILINE)
    text = text.replace("\r", "").replace("\n", "，")
    text = re.sub(r"[—–]{1,}|--+", "，", text)
    text = EMOJI_STRIP_RE.sub("", text)
    text = re.sub(r"[！!]{2,}", "。", text)
    text = re.sub(r"[，,]{2,}", "，", text)
    text = re.sub(r"：\s*，", "，", text)
    text = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff0-9])", r"\1\2", text)
    text = re.sub(r"([0-9])\s+([\u4e00-\u9fff])", r"\1\2", text)
    text = re.sub(r"\s+", " ", text).strip(" ，,、；;")

    return emo, text


class PlaybackFIFO(collections.deque):
    """Sample offsets and segment ends share the TTS lock. A streaming gap has no end marker."""

    def __init__(self):
        super().__init__()
        self.written = 0
        self.ends = collections.deque()

    def extend(self, samples, segment=None):
        super().extend(samples)
        self.written += len(samples)
        if segment is not None:
            self.ends.append((self.written, segment))

    def clear(self):
        super().clear()
        self.ends.clear()
        self.written = 0

    def completed(self):
        played = self.written - len(self)
        result = []
        while self.ends and self.ends[0][0] <= played:
            result.append(self.ends.popleft()[1])
        return result


class _Playback:
    def completed_segments(self):
        with self._mtx:
            return self._pcm_fifo.completed()


class ExpressiveQwen3TTS(_Playback):
    """CUDA-Graph Streaming `Qwen3-TTS-12Hz-1.7B-CustomVoice` 24kHz TTS with thread-affine graph capture."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        speaker: str = "Serena",
        language: str = "Chinese",
        max_seq_len: int = 512,
        chunk_size: int = 10,
        gpu_lock: Optional[threading.Lock] = None,
        device: str = "cuda:0",
    ) -> None:
        self._model_id = model_id
        self._max_seq_len = max_seq_len
        self.device = device
        self.speaker = speaker
        self.language = language
        self.chunk_size = int(chunk_size)
        self._gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()
        self._model: Any = None

        self._mtx = threading.Lock()
        self._epoch = 0
        self._pcm_fifo = PlaybackFIFO()
        self._pending_barge_in = False
        self._was_playing = False
        self._worker_busy = False
        self._worker_epoch = -1
        self._jobs: queue.Queue[Optional[Tuple[int, str, str, Optional[str], Optional[dict]]]] = queue.Queue()
        self._stop_flag = False
        self._ready_ev = threading.Event()
        self._init_error: Optional[BaseException] = None
        self._worker = threading.Thread(target=self._worker_loop, name="expressive-qwen3tts", daemon=True)
        self._worker.start()
        self._ready_ev.wait()
        if self._init_error is not None:
            raise self._init_error

    def _sync_cuda(self) -> None:
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def _init_on_worker_thread(self) -> None:
        from faster_qwen3_tts import FasterQwen3TTS

        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.set_device(self.device)
        with self._gpu_lock:
            self._model = FasterQwen3TTS.from_pretrained(
                self._model_id,
                device=self.device,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                max_seq_len=self._max_seq_len,
            )
            # Capture predictor + talker CUDA graphs on the exact worker thread & CUDA device!
            warm_kw: Dict[str, Any] = dict(
                text="你好。",
                speaker=self.speaker,
                language=self.language,
                max_new_tokens=32,
            )
            if self.speaker.lower() != "dylan" and QWEN3_EMOTION_INSTRUCTS.get("neutral"):
                warm_kw["instruct"] = QWEN3_EMOTION_INSTRUCTS["neutral"]
            self._model.generate_custom_voice(**warm_kw)
            self._sync_cuda()

    def enqueue_sentence(self, text: str, emotion: str = "neutral", instruct_override: Optional[str] = None, *, segment=None) -> None:
        emo, clean = parse_emotion_and_clean(text, default_emotion=emotion)
        if not clean or len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", clean)) < 1:
            return
        if clean[-1] not in "。？！.?!":
            clean += "。"
        with self._mtx:
            ep = self._epoch
        self._jobs.put((ep, clean, emo, instruct_override, segment))

    def request_barge_in(self) -> None:
        with self._mtx:
            self._epoch += 1
            self._pending_barge_in = True
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break

    def reset(self) -> None:
        self.request_barge_in()
        with self._mtx:
            self._pcm_fifo.clear()
            self._pending_barge_in = False
            self._was_playing = False

    def is_active(self) -> bool:
        with self._mtx:
            active_worker = self._worker_busy and (self._worker_epoch == self._epoch)
            return bool(self._pcm_fifo) or active_worker or (not self._jobs.empty())

    def _postprocess_chunk(self, wav: np.ndarray, sr: int, is_first: bool) -> np.ndarray:
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        if wav.size == 0:
            return wav
        if sr != OUT_SR:
            wav = resample_linear(wav, sr, OUT_SR)
        if is_first:
            nz = np.where(np.abs(wav) > 0.005)[0]
            if len(nz) > 0:
                i0 = max(0, int(nz[0]) - int(0.020 * OUT_SR))
                wav = wav[i0:]
        wav = np.clip(wav * 0.88, -0.95, 0.95)
        if is_first and wav.size > 160:
            fade = min(wav.size // 4, int(0.006 * OUT_SR))
            wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        return wav

    def _worker_loop(self) -> None:
        try:
            self._init_on_worker_thread()
        except BaseException as exc:
            self._init_error = exc
            return
        finally:
            self._ready_ev.set()

        while not self._stop_flag:
            try:
                item = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            ep, text, emo, inst_override, segment = item
            with self._mtx:
                if ep != self._epoch:
                    continue
                self._worker_busy = True
                self._worker_epoch = ep
            try:
                if inst_override is not None:
                    instruct = inst_override
                elif self.speaker.lower() == "dylan":
                    instruct = None
                else:
                    instruct = QWEN3_EMOTION_INSTRUCTS.get(emo, QWEN3_EMOTION_INSTRUCTS["neutral"])
                n_chars = max(4, len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text)))
                max_toks = min(260, max(56, int(n_chars * 7.5) + 28))

                with self._gpu_lock:
                    with self._mtx:
                        if ep != self._epoch or self._stop_flag:
                            continue
                    gen_kw = dict(
                        text=text,
                        speaker=self.speaker,
                        language=self.language,
                        max_new_tokens=max_toks,
                        temperature=0.62,
                        top_k=40,
                        top_p=0.88,
                        repetition_penalty=1.05,
                    )
                    if instruct:
                        gen_kw["instruct"] = instruct
                    wavs, sr = self._model.generate_custom_voice(**gen_kw)
                    self._sync_cuda()

                wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
                if wav.size > 0:
                    if sr != OUT_SR:
                        wav = resample_linear(wav, int(sr), OUT_SR)
                    nz = np.where(np.abs(wav) > 0.005)[0]
                    if len(nz) > 0:
                        i0 = max(0, int(nz[0]) - int(0.025 * OUT_SR))
                        i1 = min(len(wav), int(nz[-1]) + int(0.055 * OUT_SR))
                        wav = wav[i0:i1]
                    rms = float(np.sqrt(np.mean(wav * wav))) if wav.size > 0 else 0.0
                    if rms > 1e-4:
                        gain = min(1.6, 0.125 / rms)
                        wav = np.clip(wav * gain, -0.95, 0.95)
                    fade = min(wav.size // 4, int(0.010 * OUT_SR))
                    if fade > 4:
                        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                        wav[:fade] *= ramp
                        wav[-fade:] *= ramp[::-1]
                    pad_gap = np.zeros(int(0.075 * OUT_SR), dtype=np.float32)
                    out_list = np.concatenate([wav, pad_gap]).tolist()
                    with self._mtx:
                        if ep == self._epoch:
                            self._pcm_fifo.extend(out_list, segment)
            except Exception as exc:
                print(f"[ExpressiveQwen3TTS] synth error ({text[:30]}): {exc}", file=sys.stderr, flush=True)
            finally:
                with self._mtx:
                    self._worker_busy = False

    def pull_frame_24k(self) -> Tuple[np.ndarray, bool, bool]:
        """Returns `(pcm_1920_f32, is_silent, fade_out)` for one 80ms 24kHz frame."""
        out = np.zeros(OUT_FRAME_SAMPLES, dtype=np.float32)
        with self._mtx:
            if self._pending_barge_in:
                self._pending_barge_in = False
                had = len(self._pcm_fifo) > 0
                take = min(FADE_OUT_SAMPLES, len(self._pcm_fifo))
                for i in range(take):
                    w = 0.5 * (1.0 + math.cos(math.pi * i / float(max(1, take))))
                    out[i] = self._pcm_fifo.popleft() * w
                self._pcm_fifo.clear()
                was = self._was_playing
                self._was_playing = False
                if had or was:
                    return out, False, True
                return out, True, False

            if not self._pcm_fifo:
                self._was_playing = False
                return out, True, False

            take = min(OUT_FRAME_SAMPLES, len(self._pcm_fifo))
            for i in range(take):
                out[i] = self._pcm_fifo.popleft()
            self._was_playing = True
            return out, False, False

    def close(self) -> None:
        self._stop_flag = True
        self._jobs.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)


MARCH7TH_REF_DIR = ROOT / "models/datasets/cn_ref_candidates/march7th"
_MARCH7TH_ANCHOR = (
    MARCH7TH_REF_DIR / "m7_09_442.wav",
    "我整理完今天的照片就休息啦，你也别熬夜打游戏哦！",
)
MARCH7TH_VOICE_BANK: Dict[str, Tuple[Path, str]] = {
    "neutral": _MARCH7TH_ANCHOR,
    "warm": _MARCH7TH_ANCHOR,
    "happy": _MARCH7TH_ANCHOR,
    "curious": _MARCH7TH_ANCHOR,
    "serious": _MARCH7TH_ANCHOR,
}


class ExpressiveQwen3VoiceCloneTTS(_Playback):
    """CUDA-Graph Zero-Shot ICL Voice-Cloning 24kHz TTS (`Qwen3-TTS-12Hz-1.7B-Base`) with thread-affine graphs."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        voice_bank: Optional[Dict[str, Tuple[Path, str]]] = None,
        language: str = "Chinese",
        max_seq_len: int = 512,
        gpu_lock: Optional[threading.Lock] = None,
        device: str = "cuda:0",
    ) -> None:
        self._model_id = model_id
        self._max_seq_len = max_seq_len
        self.language = language
        self.device = device
        self.voice_bank = dict(voice_bank or MARCH7TH_VOICE_BANK)
        self._gpu_lock = gpu_lock if gpu_lock is not None else threading.Lock()
        self._is_rocm = bool(getattr(torch.version, "hip", None))
        if self._is_rocm:
            os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
            os.environ.setdefault("MIOPEN_LOG_LEVEL", "3")
        self._backend_kind = "faster_qwen3_tts"
        self.chunk_size = 8
        self._model: Any = None
        self._voice_prompts: Dict[str, Any] = {}
        self._anchor_spk_emb: Optional[torch.Tensor] = None
        self._chain_epoch: int = -1
        self._chain_prev_wav: Optional[np.ndarray] = None
        self._chain_prev_text: str = ""
        self._chain_last_ts: float = 0.0
        self.last_synth_metrics: Dict[str, float] = {}

        self._mtx = threading.Lock()
        self._epoch = 0
        self._pcm_fifo = PlaybackFIFO()
        self._pending_barge_in = False
        self._was_playing = False
        self._worker_busy = False
        self._worker_epoch = -1
        self._jobs: queue.Queue[Optional[Tuple[int, str, str, Optional[dict]]]] = queue.Queue()
        self._stop_flag = False
        self._ready_ev = threading.Event()
        self._init_error: Optional[BaseException] = None
        self._worker = threading.Thread(target=self._worker_loop, name="expressive-qwen3-clone", daemon=True)
        self._worker.start()
        self._ready_ev.wait()
        if self._init_error is not None:
            raise self._init_error

    def _sync_cuda(self) -> None:
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.synchronize(self.device)

    def _init_on_worker_thread(self) -> None:
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            torch.cuda.set_device(self.device)
        default_wav, default_txt = self.voice_bank["neutral"]
        with self._gpu_lock:
            loaded_faster = False
            try:
                from faster_qwen3_tts import FasterQwen3TTS

                self._model = FasterQwen3TTS.from_pretrained(
                    self._model_id,
                    device=self.device,
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                    max_seq_len=self._max_seq_len,
                )
                pg = getattr(self._model, "predictor_graph", None)
                if pg is not None:
                    pg.temperature = 0.45
                    pg.top_k = 20
                    pg.top_p = 0.85
                anc_samples, anc_sr = _load_wav_resampled(Path(default_wav), OUT_SR)
                self._anchor_spk_emb = self._model.model.model.extract_speaker_embedding(
                    np.asarray(anc_samples, dtype=np.float32), anc_sr
                )
                if hasattr(self._model, "generate_voice_clone_streaming"):
                    with contextlib.closing(
                        self._model.generate_voice_clone_streaming(
                            text="嗨，我是三月七。",
                            language=self.language,
                            ref_audio=str(default_wav),
                            ref_text=default_txt,
                            chunk_size=self.chunk_size,
                            max_new_tokens=40,
                            temperature=0.45,
                            top_k=20,
                            top_p=0.85,
                            repetition_penalty=1.05,
                        )
                    ) as warm_stream:
                        for _ in warm_stream:
                            pass
                else:
                    self._model.generate_voice_clone(
                        text="嗨，我是三月七。",
                        language=self.language,
                        ref_audio=str(default_wav),
                        ref_text=default_txt,
                        max_new_tokens=40,
                        temperature=0.45,
                        top_k=20,
                        top_p=0.85,
                        repetition_penalty=1.05,
                    )
                self._sync_cuda()
                loaded_faster = True
            except Exception as exc:
                if not self._is_rocm:
                    raise
                print(
                    f"[ExpressiveQwen3VoiceCloneTTS] FasterQwen3TTS unavailable on ROCm ({exc}); "
                    "falling back to Qwen3TTSModel (BF16 + ROCm SDPA + HBM2e prompt cache).",
                    file=sys.stderr,
                    flush=True,
                )

            if not loaded_faster:
                from qwen_tts import Qwen3TTSModel

                self._backend_kind = "qwen_tts_sdpa"
                self._model = Qwen3TTSModel.from_pretrained(
                    self._model_id,
                    device_map=self.device,
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                )
                seen_refs: Dict[Tuple[str, str], Any] = {}
                for emo_key, (rw, rt) in self.voice_bank.items():
                    rk = (str(rw), rt)
                    if rk not in seen_refs:
                        seen_refs[rk] = self._model.create_voice_clone_prompt(
                            ref_audio=str(rw),
                            ref_text=rt,
                            x_vector_only_mode=False,
                        )
                    self._voice_prompts[emo_key] = seen_refs[rk]
                if "neutral" in self._voice_prompts and self._voice_prompts["neutral"]:
                    self._anchor_spk_emb = self._voice_prompts["neutral"][0].ref_spk_embedding

            if self._is_rocm:
                for warm_txt in (
                    "嗨，我是三月七。",
                    "今天天气挺舒服的，出门记得带件薄外套。",
                    "放心吧，我这就帮你看看最新的开放时间和门票预约规则，等会儿直接告诉你。",
                ):
                    self._synth_once_locked(warm_txt, "neutral", max_toks=120)
                self._sync_cuda()

    def enqueue_sentence(self, text: str, emotion: str = "neutral", instruct_override: Optional[str] = None, *, segment=None) -> None:
        emo, clean = parse_emotion_and_clean(text, default_emotion=emotion)
        if not clean or len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", clean)) < 1:
            return
        if clean[-1] not in "。？！.?!":
            clean += "。"
        with self._mtx:
            ep = self._epoch
        self._jobs.put((ep, clean, emo, segment))

    def request_barge_in(self) -> None:
        with self._mtx:
            self._epoch += 1
            self._pending_barge_in = True
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break

    def reset(self) -> None:
        self.request_barge_in()
        with self._mtx:
            self._pcm_fifo.clear()
            self._pending_barge_in = False
            self._was_playing = False

    def is_active(self) -> bool:
        with self._mtx:
            active_worker = self._worker_busy and (self._worker_epoch == self._epoch)
            return bool(self._pcm_fifo) or active_worker or (not self._jobs.empty())

    def _build_chained_prompt_locked(self, ep: int) -> Tuple[Optional[Any], str]:
        now = time.perf_counter()
        if (
            self._chain_epoch != ep
            or self._chain_prev_wav is None
            or not self._chain_prev_text
            or self._anchor_spk_emb is None
            or (now - self._chain_last_ts) > 4.0
        ):
            return None, ""
        base = self._model.model if self._backend_kind == "faster_qwen3_tts" else self._model
        tail_sil = np.zeros(int(0.35 * OUT_SR), dtype=np.float32)
        ref_arr = np.concatenate([self._chain_prev_wav, tail_sil]).astype(np.float32)
        p_items = base.create_voice_clone_prompt(
            ref_audio=(ref_arr, OUT_SR),
            ref_text=self._chain_prev_text,
            x_vector_only_mode=False,
        )
        p_items[0].ref_spk_embedding = self._anchor_spk_emb
        return p_items, self._chain_prev_text

    def _synth_once_locked(
        self,
        text: str,
        emo: str,
        max_toks: int,
        chained_prompt: Optional[Any] = None,
        chained_ref_text: str = "",
    ) -> Tuple[Any, int]:
        if self._backend_kind == "qwen_tts_sdpa":
            prompt_items = chained_prompt or self._voice_prompts.get(emo, self._voice_prompts["neutral"])
            return self._model.generate_voice_clone(
                text=text,
                language=self.language,
                voice_clone_prompt=prompt_items,
                max_new_tokens=max_toks,
                temperature=0.45,
                top_k=20,
                top_p=0.85,
                subtalker_temperature=0.45,
                subtalker_top_k=20,
                subtalker_top_p=0.85,
                repetition_penalty=1.05,
            )
        if chained_prompt is not None:
            return self._model.generate_voice_clone(
                text=text,
                language=self.language,
                voice_clone_prompt=chained_prompt,
                ref_text=chained_ref_text,
                max_new_tokens=max_toks,
                temperature=0.45,
                top_k=20,
                top_p=0.85,
                repetition_penalty=1.05,
            )
        ref_wav, ref_txt = self.voice_bank.get(emo, self.voice_bank["neutral"])
        return self._model.generate_voice_clone(
            text=text,
            language=self.language,
            ref_audio=str(ref_wav),
            ref_text=ref_txt,
            max_new_tokens=max_toks,
            temperature=0.45,
            top_k=20,
            top_p=0.85,
            repetition_penalty=1.05,
        )

    def _worker_loop(self) -> None:
        try:
            self._init_on_worker_thread()
        except BaseException as exc:
            self._init_error = exc
            return
        finally:
            self._ready_ev.set()

        while not self._stop_flag:
            try:
                item = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            ep, text, emo, segment = item
            with self._mtx:
                if ep != self._epoch:
                    continue
                self._worker_busy = True
                self._worker_epoch = ep
            try:
                n_chars = max(4, len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", text)))
                max_toks = min(260, max(56, int(n_chars * 7.5) + 28))

                t_syn0 = time.perf_counter()
                first_chunk_ms: Optional[float] = None
                total_audio_samples = 0
                raw_chunks: List[np.ndarray] = []
                if self._backend_kind == "faster_qwen3_tts" and hasattr(self._model, "generate_voice_clone_streaming"):
                    ref_wav, ref_txt = self.voice_bank.get(emo, self.voice_bank["neutral"])
                    with self._gpu_lock:
                        chained_prompt, chained_ref_text = self._build_chained_prompt_locked(ep)
                        stream_kw: Dict[str, Any] = dict(
                            text=text,
                            language=self.language,
                            chunk_size=self.chunk_size,
                            max_new_tokens=max_toks,
                            temperature=0.45,
                            top_k=20,
                            top_p=0.85,
                            repetition_penalty=1.05,
                        )
                        if chained_prompt is not None:
                            stream_kw["voice_clone_prompt"] = chained_prompt
                            stream_kw["ref_text"] = chained_ref_text
                        else:
                            stream_kw["ref_audio"] = str(ref_wav)
                            stream_kw["ref_text"] = ref_txt
                        is_first = True
                        with contextlib.closing(
                            self._model.generate_voice_clone_streaming(**stream_kw)
                        ) as stream:
                            for chunk, sr, _timing in stream:
                                self._sync_cuda()
                                with self._mtx:
                                    if ep != self._epoch or self._stop_flag:
                                        break
                                w_arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
                                if w_arr.size == 0:
                                    continue
                                if first_chunk_ms is None:
                                    first_chunk_ms = (time.perf_counter() - t_syn0) * 1000.0
                                if sr != OUT_SR:
                                    w_arr = resample_linear(w_arr, int(sr), OUT_SR)
                                raw_chunks.append(w_arr.copy())
                                w_out = np.clip(w_arr * 0.85, -0.94, 0.94)
                                if is_first and w_out.size > 48:
                                    fn = min(w_out.size // 2, int(0.012 * OUT_SR))
                                    ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float32)))
                                    w_out[:fn] *= ramp
                                    is_first = False
                                total_audio_samples += w_out.size
                                with self._mtx:
                                    if ep == self._epoch:
                                        self._pcm_fifo.extend(w_out.tolist())
                    synth_ms = (time.perf_counter() - t_syn0) * 1000.0
                    if total_audio_samples > 0:
                        with self._mtx:
                            same_ep = ep == self._epoch
                        if same_ep and raw_chunks:
                            self._chain_epoch = ep
                            self._chain_prev_wav = np.concatenate(raw_chunks)[-int(6.0 * OUT_SR):]
                            self._chain_prev_text = text
                            self._chain_last_ts = time.perf_counter()
                        audio_ms = (total_audio_samples / float(OUT_SR)) * 1000.0
                        self.last_synth_metrics = {
                            "backend": 1.0,
                            "first_chunk_ms": round(first_chunk_ms or synth_ms, 1),
                            "synth_ms": round(synth_ms, 1),
                            "audio_ms": round(audio_ms, 1),
                            "rtf": round(synth_ms / max(1.0, audio_ms), 3),
                            "chars": float(n_chars),
                        }
                        pad_gap = np.zeros(int(0.220 * OUT_SR), dtype=np.float32).tolist()
                        with self._mtx:
                            if ep == self._epoch:
                                self._pcm_fifo.extend(pad_gap, segment)
                else:
                    with self._gpu_lock:
                        with self._mtx:
                            if ep != self._epoch or self._stop_flag:
                                continue
                        chained_prompt, chained_ref_text = self._build_chained_prompt_locked(ep)
                        wavs, sr = self._synth_once_locked(
                            text,
                            emo,
                            max_toks=max_toks,
                            chained_prompt=chained_prompt,
                            chained_ref_text=chained_ref_text,
                        )
                        self._sync_cuda()
                    synth_ms = (time.perf_counter() - t_syn0) * 1000.0

                    wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
                    if wav.size > 0:
                        audio_ms = (wav.size / float(max(1, sr))) * 1000.0
                        self.last_synth_metrics = {
                            "backend": 1.0 if self._backend_kind == "faster_qwen3_tts" else 2.0,
                            "first_chunk_ms": round(synth_ms, 1),
                            "synth_ms": round(synth_ms, 1),
                            "audio_ms": round(audio_ms, 1),
                            "rtf": round(synth_ms / max(1.0, audio_ms), 3),
                            "chars": float(n_chars),
                        }
                        if sr != OUT_SR:
                            wav = resample_linear(wav, int(sr), OUT_SR)
                        raw_for_chain = wav.copy()
                        nz = np.where(np.abs(wav) > 0.004)[0]
                        if len(nz) > 0:
                            i0 = max(0, int(nz[0]) - int(0.060 * OUT_SR))
                            i1 = min(len(wav), int(nz[-1]) + int(0.065 * OUT_SR))
                            wav = wav[i0:i1]
                        wav = np.clip(wav * 0.85, -0.94, 0.94)
                        fade = min(wav.size // 4, int(0.012 * OUT_SR))
                        if fade > 4:
                            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade, dtype=np.float32)))
                            wav[:fade] *= ramp
                            wav[-fade:] *= ramp[::-1]
                        pad_gap = np.zeros(int(0.220 * OUT_SR), dtype=np.float32)
                        out_list = np.concatenate([wav, pad_gap]).tolist()
                        with self._mtx:
                            if ep == self._epoch:
                                self._pcm_fifo.extend(out_list, segment)
                                self._chain_epoch = ep
                                self._chain_prev_wav = raw_for_chain[-int(6.0 * OUT_SR):]
                                self._chain_prev_text = text
                                self._chain_last_ts = time.perf_counter()
            except Exception as exc:
                print(f"[ExpressiveQwen3VoiceCloneTTS] synth error ({text[:30]}): {exc}", file=sys.stderr, flush=True)
            finally:
                with self._mtx:
                    self._worker_busy = False

    def pull_frame_24k(self) -> Tuple[np.ndarray, bool, bool]:
        out = np.zeros(OUT_FRAME_SAMPLES, dtype=np.float32)
        with self._mtx:
            if self._pending_barge_in:
                self._pending_barge_in = False
                had = len(self._pcm_fifo) > 0
                take = min(FADE_OUT_SAMPLES, len(self._pcm_fifo))
                for i in range(take):
                    w = 0.5 * (1.0 + math.cos(math.pi * i / float(max(1, take))))
                    out[i] = self._pcm_fifo.popleft() * w
                self._pcm_fifo.clear()
                was = self._was_playing
                self._was_playing = False
                if had or was:
                    return out, False, True
                return out, True, False

            if not self._pcm_fifo:
                self._was_playing = False
                return out, True, False

            take = min(OUT_FRAME_SAMPLES, len(self._pcm_fifo))
            for i in range(take):
                out[i] = self._pcm_fifo.popleft()
            self._was_playing = True
            return out, False, False

    def close(self) -> None:
        self._stop_flag = True
        self._jobs.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)


class ExpressiveZipVoiceTTS(_Playback):
    """Async multi-emotion ZipVoice-Distill 24kHz TTS with zero-gap FIFO & instant barge-in."""

    def __init__(
        self,
        model_dir: str | Path = ROOT / "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia",
        nahida_dir: str | Path = ROOT / "models/datasets/cn_ref_candidates/nahida_full",
        num_threads: int = 8,
    ) -> None:
        import sherpa_onnx

        zdir = Path(model_dir)
        ndir = Path(nahida_dir)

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
                num_threads=num_threads,
                provider="cpu",
            )
        )
        self._tts = sherpa_onnx.OfflineTts(tts_cfg)
        self.profiles: Dict[str, VoiceProfile] = self._load_emotion_profiles(zdir, ndir)

        self._mtx = threading.Lock()
        self._epoch = 0
        self._pcm_fifo = PlaybackFIFO()
        self._pending_barge_in = False
        self._was_playing = False
        self._worker_busy = False
        self._worker_epoch = -1
        self._jobs: queue.Queue[Optional[Tuple[int, str, str, Optional[dict]]]] = queue.Queue()
        self._stop_flag = False
        self._worker = threading.Thread(target=self._worker_loop, name="expressive-zipvoice", daemon=True)
        self._worker.start()

    def _load_emotion_profiles(self, zdir: Path, ndir: Path) -> Dict[str, VoiceProfile]:
        specs = [
            (
                "neutral",
                ndir / "111943_audio.wav",
                "我和你们也没有那么大的不同了。好了，走吧，边走边说。",
                1.02,
                6,
            ),
            (
                "happy",
                ndir / "103100_audio.wav",
                "听说今天大巴扎有个了不起的庆功宴，我想看看就溜过来了。",
                1.07,
                6,
            ),
            (
                "curious",
                ndir / "125455_audio.wav",
                "居然拥有这样强大的感知力，难道长了看不见的触角吗？",
                1.04,
                6,
            ),
            (
                "warm",
                ndir / "101633_audio.wav",
                "飞得久了，累了，总还是要有一个地方栖身的。",
                0.94,
                6,
            ),
            (
                "serious",
                ndir / "125158_audio.wav",
                "不只是我须弥，甚至整个提瓦特都会蒙受更不幸的事。",
                0.98,
                6,
            ),
        ]
        fallback_wav = zdir / "ref_nahida_24k.wav"
        fallback_samples, fallback_sr = _load_wav_resampled(fallback_wav, OUT_SR)
        profiles: Dict[str, VoiceProfile] = {}
        for name, wav_p, ptxt, spd, steps in specs:
            if wav_p.is_file():
                s, sr = _load_wav_resampled(wav_p, OUT_SR)
                profiles[name] = VoiceProfile(name, s, sr, ptxt, spd, steps)
            else:
                profiles[name] = VoiceProfile(name, fallback_samples, fallback_sr, "在以前的研究里。", spd, steps)
        return profiles

    def enqueue_sentence(self, text: str, emotion: str = "neutral", *, segment=None) -> None:
        emo, clean = parse_emotion_and_clean(text, default_emotion=emotion)
        if not clean or len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", clean)) < 1:
            return
        if clean[-1] not in "。？！.?!":
            clean += "。"
        with self._mtx:
            ep = self._epoch
        self._jobs.put((ep, clean, emo, segment))

    def request_barge_in(self) -> None:
        with self._mtx:
            self._epoch += 1
            self._pending_barge_in = True
        while True:
            try:
                self._jobs.get_nowait()
            except queue.Empty:
                break

    def reset(self) -> None:
        self.request_barge_in()
        with self._mtx:
            self._pcm_fifo.clear()
            self._pending_barge_in = False
            self._was_playing = False

    def is_active(self) -> bool:
        with self._mtx:
            active_worker = self._worker_busy and (self._worker_epoch == self._epoch)
            return bool(self._pcm_fifo) or active_worker or (not self._jobs.empty())

    def _worker_loop(self) -> None:
        while not self._stop_flag:
            try:
                item = self._jobs.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            ep, text, emo, segment = item
            with self._mtx:
                if ep != self._epoch:
                    continue
                self._worker_busy = True
                self._worker_epoch = ep
            try:
                prof = self.profiles.get(emo, self.profiles["neutral"])
                aud = self._tts.generate(
                    text,
                    prompt_text=prof.prompt_text,
                    prompt_samples=prof.samples,
                    sample_rate=prof.sample_rate,
                    speed=prof.speed,
                    num_steps=prof.num_steps,
                )
                wav = np.asarray(aud.samples, dtype=np.float32)
                if aud.sample_rate != OUT_SR and len(wav) > 0:
                    wav = resample_linear(wav, int(aud.sample_rate), OUT_SR)

                nz = np.where(np.abs(wav) > 0.006)[0]
                if len(nz) > 0:
                    i0 = max(0, int(nz[0]) - int(0.025 * OUT_SR))
                    i1 = min(len(wav), int(nz[-1]) + int(0.055 * OUT_SR))
                    wav = wav[i0:i1]
                rms = float(np.sqrt(np.mean(wav * wav))) if len(wav) > 0 else 0.0
                if rms > 1e-4:
                    gain = min(1.8, 0.115 / rms)
                    wav = np.clip(wav * gain, -0.96, 0.96)
                fade = min(len(wav) // 4, int(0.010 * OUT_SR))
                if fade > 4:
                    ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                    wav[:fade] *= ramp
                    wav[-fade:] *= ramp[::-1]

                pad_gap = np.zeros(int(0.070 * OUT_SR), dtype=np.float32)
                out_list = np.concatenate([wav, pad_gap]).tolist()

                with self._mtx:
                    if ep == self._epoch:
                        self._pcm_fifo.extend(out_list, segment)
            except Exception as exc:
                print(f"[ExpressiveZipVoiceTTS] synth error ({text[:30]}): {exc}", file=sys.stderr, flush=True)
            finally:
                with self._mtx:
                    self._worker_busy = False

    def pull_frame_24k(self) -> Tuple[np.ndarray, bool, bool]:
        """Returns `(pcm_1920_f32, is_silent, fade_out)` for one 80ms 24kHz frame."""
        out = np.zeros(OUT_FRAME_SAMPLES, dtype=np.float32)
        with self._mtx:
            if self._pending_barge_in:
                self._pending_barge_in = False
                had = len(self._pcm_fifo) > 0
                take = min(FADE_OUT_SAMPLES, len(self._pcm_fifo))
                for i in range(take):
                    w = 0.5 * (1.0 + math.cos(math.pi * i / float(max(1, take))))
                    out[i] = self._pcm_fifo.popleft() * w
                self._pcm_fifo.clear()
                was = self._was_playing
                self._was_playing = False
                if had or was:
                    return out, False, True
                return out, True, False

            if not self._pcm_fifo:
                self._was_playing = False
                return out, True, False

            take = min(OUT_FRAME_SAMPLES, len(self._pcm_fifo))
            for i in range(take):
                out[i] = self._pcm_fifo.popleft()
            self._was_playing = True
            return out, False, False

    def close(self) -> None:
        self._stop_flag = True
        self._jobs.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=2.0)
