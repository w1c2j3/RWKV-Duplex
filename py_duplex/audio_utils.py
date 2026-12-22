"""Shared audio DSP and PCM framing helpers for RWKV-Duplex (16 kHz ctrl / 24 kHz TTS)."""
from __future__ import annotations

import array
import base64
import math
import wave
from pathlib import Path

import numpy as np

SR_CTRL = 16000
SR_AUDIO = 24000
CHUNK_SEC = 0.08  # 80 ms streaming control frame
CHUNK_16K = int(SR_CTRL * CHUNK_SEC)  # 1280 samples
FRAME_BYTES = CHUNK_16K * 2  # mono signed PCM16 = 2560 bytes


def resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(wav) <= 1:
        return wav.astype(np.float32, copy=False)
    n_dst = int(round(len(wav) * dst_sr / src_sr))
    x_old = np.linspace(0.0, 1.0, len(wav), dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, n_dst, dtype=np.float64)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def trim_silence(wav: np.ndarray, sr: int, thresh: float = 0.012, pad_ms: int = 40) -> np.ndarray:
    idx = np.where(np.abs(wav) >= thresh)[0]
    if len(idx) == 0:
        return wav
    pad = int(sr * pad_ms / 1000)
    lo = max(0, int(idx[0]) - pad)
    hi = min(len(wav), int(idx[-1]) + pad)
    return wav[lo:hi].astype(np.float32, copy=True)


def normalize_rms(wav: np.ndarray, target_rms: float = 0.09, peak_lim: float = 0.92) -> np.ndarray:
    rms = float(np.sqrt(np.mean(wav * wav) + 1e-12))
    if rms > 1e-5:
        wav = wav * (target_rms / rms)
    peak = float(np.max(np.abs(wav)) + 1e-12)
    if peak > peak_lim:
        wav = wav * (peak_lim / peak)
    return wav.astype(np.float32)


def pcm_f32_to_i16_b64(pcm: np.ndarray) -> str:
    clipped = np.clip(pcm, -1.0, 1.0)
    i16 = (clipped * 32767.0).astype(np.int16)
    return base64.b64encode(i16.tobytes()).decode("ascii")


def pcm16_rms(pcm: bytes) -> float:
    samples = array.array("h")
    samples.frombytes(pcm)
    if not samples:
        return 0.0
    acc = sum(s * s for s in samples)
    return math.sqrt(acc / len(samples)) / 32768.0


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    arr = np.clip(audio, -1.0, 1.0)
    if arr.ndim == 1:
        n_ch = 1
        i16 = (arr * 32767.0).astype(np.int16)
    else:
        assert arr.ndim == 2 and arr.shape[1] == 2
        n_ch = 2
        i16 = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(i16.tobytes())


def crossfade_chunks(prev_tail: np.ndarray, next_chunk: np.ndarray) -> np.ndarray:
    """Blends `prev_tail` (length N) smoothly into the head of `next_chunk` via equal-power cosine ramp."""
    n = min(len(prev_tail), len(next_chunk))
    if n <= 1:
        return next_chunk
    t = np.linspace(0.0, math.pi, n, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = 1.0 - fade_in
    out = next_chunk.copy()
    out[:n] = prev_tail[-n:] * fade_out + next_chunk[:n] * fade_in
    return out
