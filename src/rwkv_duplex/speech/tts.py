"""Pluggable streaming TTS backends (Sherpa-Kokoro local / Edge-TTS neural / Offline Tone)."""

from __future__ import annotations

import asyncio
import io
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Protocol

import numpy as np
from scipy.signal import resample_poly

from rwkv_duplex.config import SpeechConfig, resolve_path


@dataclass(frozen=True)
class TTSAudioChunk:
    pcm_f32: np.ndarray  # mono float32 in [-1.0, 1.0]
    sample_rate: int
    text: str

    @property
    def duration_ms(self) -> float:
        return (self.pcm_f32.size / float(self.sample_rate)) * 1000.0


class TTSBackend(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def sample_rate(self) -> int: ...

    def synthesize_stream(self, text: str) -> AsyncIterator[TTSAudioChunk]: ...


def resample_mono_f32(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or pcm.size == 0:
        return pcm.astype(np.float32, copy=False)
    gcd = int(np.gcd(src_sr, dst_sr))
    up = dst_sr // gcd
    down = src_sr // gcd
    return resample_poly(pcm.astype(np.float32, copy=False), up, down).astype(np.float32)


class SherpaKokoroTTS:
    """Ultra-low-latency local Kokoro TTS via sherpa-onnx (CPU/ONNX, 0 VRAM)."""

    def __init__(self, model_dir: Path, target_sr: int = 24000, speaker_id: int = 0) -> None:
        import sherpa_onnx

        model_onnx = model_dir / "model.onnx"
        voices_bin = model_dir / "voices.bin"
        tokens_txt = model_dir / "tokens.txt"
        if not (model_onnx.exists() and voices_bin.exists() and tokens_txt.exists()):
            raise FileNotFoundError(
                f"Incomplete Kokoro model in {model_dir}. "
                "Expected model.onnx, voices.bin, tokens.txt."
            )

        lexicon_parts = [
            str(p)
            for p in (
                model_dir / "lexicon-zh.txt",
                model_dir / "lexicon-us-en.txt",
            )
            if p.exists()
        ]
        dict_dir = model_dir / "dict"
        data_dir = model_dir / "espeak-ng-data"

        tts_config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(model_onnx),
                    voices=str(voices_bin),
                    tokens=str(tokens_txt),
                    data_dir=str(data_dir) if data_dir.exists() else "",
                    dict_dir=str(dict_dir) if dict_dir.exists() else "",
                    lexicon=",".join(lexicon_parts),
                ),
                num_threads=4,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        self._tts = sherpa_onnx.OfflineTts(tts_config)
        self._target_sr = target_sr
        self._speaker_id = speaker_id

    @property
    def name(self) -> str:
        return "Kokoro-v1.1-zh (Local ONNX CPU)"

    @property
    def sample_rate(self) -> int:
        return self._target_sr

    async def synthesize_stream(self, text: str) -> AsyncIterator[TTSAudioChunk]:
        if not text.strip():
            return
        audio = await asyncio.to_thread(
            self._tts.generate, text, sid=self._speaker_id, speed=1.05
        )
        pcm = np.asarray(audio.samples, dtype=np.float32)
        pcm = resample_mono_f32(pcm, int(audio.sample_rate), self._target_sr)
        if pcm.size > 0:
            yield TTSAudioChunk(pcm_f32=pcm, sample_rate=self._target_sr, text=text)


def _detect_http_proxy() -> str | None:
    """Normalize Windows/env proxy URL so aiohttp accepts `http://` scheme (not `https://`)."""
    import os
    import urllib.request

    for key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
        val = os.environ.get(key)
        if val:
            return val.replace("https://", "http://", 1) if val.startswith("https://") else val

    proxies = urllib.request.getproxies()
    raw = proxies.get("https") or proxies.get("http")
    if not raw:
        return None
    if raw.startswith("https://"):
        return "http://" + raw[len("https://") :]
    if "://" not in raw:
        return "http://" + raw
    return raw


class EdgeStreamingTTS:
    """Zero-download neural Chinese TTS using edge-tts + PyAV MP3 decoding."""

    def __init__(self, voice: str = "zh-CN-XiaoxiaoNeural", target_sr: int = 24000) -> None:
        self._voice = voice
        self._target_sr = target_sr
        self._proxy = _detect_http_proxy()

    @property
    def name(self) -> str:
        return f"Edge-TTS ({self._voice})"

    @property
    def sample_rate(self) -> int:
        return self._target_sr

    async def synthesize_stream(self, text: str) -> AsyncIterator[TTSAudioChunk]:
        import av
        import edge_tts

        clean = text.strip()
        if not clean:
            return

        communicate = edge_tts.Communicate(
            clean, voice=self._voice, proxy=self._proxy
        )
        mp3_bytes = bytearray()
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                mp3_bytes.extend(chunk["data"])

        if not mp3_bytes:
            return

        def _decode_mp3(raw: bytes) -> np.ndarray:
            container = av.open(io.BytesIO(raw), format="mp3")
            resampler = av.AudioResampler(
                format="fltp", layout="mono", rate=self._target_sr
            )
            frames: list[np.ndarray] = []
            for frame in container.decode(audio=0):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    frames.append(arr.reshape(-1).astype(np.float32))
            container.close()
            return np.concatenate(frames) if frames else np.empty((0,), dtype=np.float32)

        pcm = await asyncio.to_thread(_decode_mp3, bytes(mp3_bytes))
        if pcm.size > 0:
            yield TTSAudioChunk(pcm_f32=pcm, sample_rate=self._target_sr, text=clean)


class ToneTestTTS:
    """Deterministic zero-network speech-cadence tone synthesizer for tests/offline runs."""

    def __init__(self, target_sr: int = 24000, ms_per_char: float = 140.0) -> None:
        self._target_sr = target_sr
        self._ms_per_char = ms_per_char

    @property
    def name(self) -> str:
        return "ToneTestTTS (Offline Deterministic)"

    @property
    def sample_rate(self) -> int:
        return self._target_sr

    async def synthesize_stream(self, text: str) -> AsyncIterator[TTSAudioChunk]:
        clean = text.strip()
        if not clean:
            return
        dur_sec = max(0.16, (len(clean) * self._ms_per_char) / 1000.0)
        n = int(round(self._target_sr * dur_sec))
        t = np.arange(n, dtype=np.float32) / float(self._target_sr)
        # Gentle syllable-modulated warm tone (320 Hz + 640 Hz)
        env = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.minimum(1.0, t / 0.02)))
        fade_out = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.minimum(1.0, (dur_sec - t) / 0.02)))
        syllable = 0.65 + 0.35 * np.sin(2.0 * np.pi * 5.0 * t)
        wave = 0.14 * env * fade_out * syllable * (
            np.sin(2.0 * np.pi * 320.0 * t) + 0.35 * np.sin(2.0 * np.pi * 640.0 * t)
        )
        yield TTSAudioChunk(
            pcm_f32=wave.astype(np.float32),
            sample_rate=self._target_sr,
            text=clean,
        )


def create_tts(speech_cfg: SpeechConfig) -> TTSBackend:
    kokoro_dir = resolve_path(speech_cfg.kokoro_model_dir)
    if speech_cfg.tts_backend == "kokoro":
        return SherpaKokoroTTS(kokoro_dir, target_sr=speech_cfg.sample_rate_out)
    if speech_cfg.tts_backend == "tone":
        return ToneTestTTS(target_sr=speech_cfg.sample_rate_out)
    if speech_cfg.tts_backend == "edge":
        return EdgeStreamingTTS(
            voice=speech_cfg.edge_tts_voice, target_sr=speech_cfg.sample_rate_out
        )
    # Auto: prefer local Kokoro if present, else Edge-TTS neural, else ToneTestTTS
    if kokoro_dir.exists():
        try:
            return SherpaKokoroTTS(kokoro_dir, target_sr=speech_cfg.sample_rate_out)
        except Exception:
            pass
    try:
        import av  # noqa: F401
        import edge_tts  # noqa: F401

        return EdgeStreamingTTS(
            voice=speech_cfg.edge_tts_voice, target_sr=speech_cfg.sample_rate_out
        )
    except Exception:
        return ToneTestTTS(target_sr=speech_cfg.sample_rate_out)
