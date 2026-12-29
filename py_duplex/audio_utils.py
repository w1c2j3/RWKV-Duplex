"""Shared audio DSP and PCM framing helpers for RWKV-Duplex (16 kHz ctrl / 24 kHz TTS)."""
from __future__ import annotations

import array
import base64
import math
import wave
from pathlib import Path
from typing import Tuple

import numpy as np

SR_CTRL = 16000
SR_AUDIO = 24000
CHUNK_SEC = 0.08  # 80 ms streaming control frame
CHUNK_16K = int(SR_CTRL * CHUNK_SEC)  # 1280 samples
FRAME_BYTES = CHUNK_16K * 2  # mono signed PCM16 = 2560 bytes
CROSSFADE_SAMPLES = int(0.004 * SR_AUDIO)  # 4 ms @ 24 kHz = 96 samples


def resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"Invalid sample rates: {src_sr} -> {dst_sr}")
    if src_sr == dst_sr or len(arr) == 0:
        return arr.astype(np.float32, copy=False)
    n_dst = max(1, int(round(len(arr) * dst_sr / src_sr)))
    if len(arr) == 1:
        return np.full(n_dst, float(arr[0]), dtype=np.float32)
    if len(arr) >= 64 and n_dst >= 16:
        # Reflect-padded bandlimited FFT resampling for BOTH downsampling & upsampling (zero Nyquist folding or imaging!)
        pad_src = min(128, len(arr) - 1)
        arr_p = np.pad(arr, (pad_src, pad_src), mode="reflect")
        n_dst_p = max(4, int(round(len(arr_p) * dst_sr / src_sr)))
        pad_dst = int(round(pad_src * dst_sr / src_sr))
        mean_dc = float(np.mean(arr_p))
        spec = np.fft.rfft(arr_p - mean_dc)
        n_freq_dst = n_dst_p // 2 + 1
        if dst_sr < src_sr:
            spec_dst = spec[:n_freq_dst].copy()
            roll = max(4, int(0.08 * n_freq_dst))
            if roll < len(spec_dst):
                t = np.linspace(0.0, np.pi, roll, dtype=np.float32)
                spec_dst[-roll:] *= 0.5 * (1.0 + np.cos(t))
        else:
            spec_taper = spec.copy()
            roll = max(4, int(0.04 * len(spec_taper)))
            if roll < len(spec_taper):
                t = np.linspace(0.0, np.pi, roll, dtype=np.float32)
                spec_taper[-roll:] *= 0.5 * (1.0 + np.cos(t))
            spec_dst = np.zeros(n_freq_dst, dtype=spec.dtype)
            n_copy = min(len(spec_taper), n_freq_dst)
            spec_dst[:n_copy] = spec_taper[:n_copy]
        out_p = np.fft.irfft(spec_dst, n=n_dst_p) * (float(n_dst_p) / float(len(arr_p))) + mean_dc
        out = out_p[pad_dst : pad_dst + n_dst]
        if len(out) < n_dst:
            out = np.pad(out, (0, n_dst - len(out)), mode="edge")
        return out[:n_dst].astype(np.float32)
    x_old = np.arange(len(arr), dtype=np.float64)
    x_new = np.arange(n_dst, dtype=np.float64) * (float(src_sr) / float(dst_sr))
    return np.interp(x_new, x_old, arr).astype(np.float32)


def load_wav_mono(path: Path | str) -> Tuple[np.ndarray, int]:
    """Reads 8/16/24/32-bit PCM WAV files cleanly into mono float32 in [-1.0, 1.0]."""
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nf = wf.getnframes()
        raw = wf.readframes(nf)

    if sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        u8 = np.frombuffer(raw, dtype=np.uint8)
        n_samp = len(u8) // 3
        b = u8[: n_samp * 3].reshape(n_samp, 3)
        i32 = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        i32 = (i32 ^ 0x800000) - 0x800000
        arr = i32.astype(np.float32) / 8388608.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported PCM WAV sample width: {sw} bytes ({path})")

    if ch > 1 and len(arr) >= ch:
        n_frames = len(arr) // ch
        arr = arr[: n_frames * ch].reshape(n_frames, ch).mean(axis=1).astype(np.float32)

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.clip(arr, -1.0, 1.0).astype(np.float32, copy=False), int(sr)


def trim_silence(wav: np.ndarray, sr: int, thresh: float = 0.012, pad_ms: int = 40) -> np.ndarray:
    idx = np.where(np.abs(wav) >= thresh)[0]
    if len(idx) == 0:
        return wav
    pad = int(sr * pad_ms / 1000)
    lo = max(0, int(idx[0]) - pad)
    hi = min(len(wav), int(idx[-1]) + pad)
    return wav[lo:hi].astype(np.float32, copy=True)


def normalize_rms(wav: np.ndarray, target_rms: float = 0.09, peak_lim: float = 0.92) -> np.ndarray:
    clean = np.nan_to_num(np.asarray(wav, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    if len(clean) >= 960:
        win = 480
        n_f = len(clean) // win
        frames = clean[: n_f * win].reshape(n_f, win)
        f_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        voiced = f_rms[f_rms > 0.012]
        rms = float(np.sqrt(np.mean(voiced * voiced) + 1e-12)) if len(voiced) > 0 else float(np.sqrt(np.mean(clean * clean) + 1e-12))
    else:
        rms = float(np.sqrt(np.mean(clean * clean) + 1e-12))
    if rms > 1e-5:
        clean = clean * (target_rms / rms)
    peak = float(np.max(np.abs(clean)) + 1e-12)
    if peak > peak_lim:
        clean = clean * (peak_lim / peak)
    return clean.astype(np.float32)


def pcm_f32_to_i16_b64(pcm: np.ndarray) -> str:
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.size == 0:
        return ""
    clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    clipped = np.clip(clean, -1.0, 1.0)
    i16 = (clipped * 32767.0).astype(np.int16)
    return base64.b64encode(i16.tobytes()).decode("ascii")


def pcm16_rms(pcm: bytes) -> float:
    if len(pcm) < 2:
        return 0.0
    if len(pcm) % 2 != 0:
        pcm = pcm[:-1]
    samples = array.array("h")
    samples.frombytes(pcm)
    if not samples:
        return 0.0
    acc = sum(s * s for s in samples)
    return math.sqrt(acc / len(samples)) / 32768.0


def save_wav(path: Path, audio: np.ndarray, sr: int) -> None:
    clean = np.nan_to_num(np.asarray(audio, dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
    arr = np.clip(clean, -1.0, 1.0)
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
    """Blends `prev_tail` smoothly into the head of `next_chunk` (capped at `CROSSFADE_SAMPLES`)."""
    n = min(CROSSFADE_SAMPLES, len(prev_tail), len(next_chunk))
    if n <= 1:
        return next_chunk
    t = np.linspace(0.0, math.pi, n, dtype=np.float32)
    fade_in = 0.5 * (1.0 - np.cos(t))
    fade_out = 1.0 - fade_in
    out = next_chunk.copy()
    out[:n] = prev_tail[-n:] * fade_out + next_chunk[:n] * fade_in
    return out


def smooth_chunk_boundary(
    prev_last: float,
    next_chunk: np.ndarray,
    ramp_samples: int = CROSSFADE_SAMPLES,
) -> np.ndarray:
    """Zero-loss C0/C1 cosine DC-offset decay across streaming TTS chunk boundaries.

    Preserves 100% of `next_chunk` samples (zero dropped samples, zero phase shift / comb filtering)
    while eliminating inter-chunk step clicks by decaying `(prev_last - next_chunk[0])` smoothly to 0.
    """
    arr = np.asarray(next_chunk, dtype=np.float32)
    n = min(int(ramp_samples), len(arr))
    if n <= 0:
        return arr.copy()
    out = arr.copy()
    delta = float(prev_last) - float(out[0])
    if abs(delta) <= 1e-7:
        return out
    if n == 1:
        out[0] = float(np.clip(out[0] + 0.5 * delta, -0.98, 0.98))
        return out
    t = np.linspace(0.0, math.pi, n, dtype=np.float32)
    out[:n] += delta * 0.5 * (1.0 + np.cos(t))
    np.clip(out[:n], -0.98, 0.98, out=out[:n])
    return out
