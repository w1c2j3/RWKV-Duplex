"""Streaming ASR frontends for Phase 1 (Sherpa-ONNX CPU Zipformer + fallback mock)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from rwkv_duplex.config import SpeechConfig, resolve_path


class StreamingASR(Protocol):
    @property
    def name(self) -> str: ...
    def accept_waveform(self, sample_rate: int, pcm_f32: np.ndarray) -> str: ...
    def get_partial(self) -> str: ...
    def finalize_utterance(self) -> str: ...
    def reset(self) -> None: ...


def _find_first(model_dir: Path, patterns: tuple[str, ...]) -> Path | None:
    for pat in patterns:
        matches = sorted(model_dir.glob(pat))
        if matches:
            return matches[0]
    return None


class SherpaStreamingASR:
    """Zero-VRAM CPU streaming Zipformer bilingual ZH/EN recognizer via sherpa-onnx."""

    def __init__(self, model_dir: Path, num_threads: int = 4) -> None:
        import sherpa_onnx

        encoder = _find_first(model_dir, ("*encoder*.int8.onnx", "*encoder*.onnx"))
        decoder = _find_first(model_dir, ("*decoder*.int8.onnx", "*decoder*.onnx"))
        joiner = _find_first(model_dir, ("*joiner*.int8.onnx", "*joiner*.onnx"))
        tokens = _find_first(model_dir, ("tokens.txt", "*tokens*.txt"))
        if not (encoder and decoder and joiner and tokens):
            raise FileNotFoundError(
                f"Incomplete sherpa-onnx Zipformer model in {model_dir}. "
                "Expected encoder/decoder/joiner .onnx and tokens.txt."
            )

        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            num_threads=num_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            enable_endpoint_detection=False,
        )
        self._stream = self._recognizer.create_stream()
        self._last_text = ""

    @property
    def name(self) -> str:
        return "Sherpa-ONNX Streaming Zipformer (CPU)"

    def accept_waveform(self, sample_rate: int, pcm_f32: np.ndarray) -> str:
        if pcm_f32.size == 0:
            return self._last_text
        self._stream.accept_waveform(sample_rate, pcm_f32.astype(np.float32, copy=False))
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        self._last_text = self._recognizer.get_result(self._stream).strip()
        return self._last_text

    def get_partial(self) -> str:
        return self._last_text

    def finalize_utterance(self) -> str:
        tail_pad = np.zeros((int(16000 * 0.30),), dtype=np.float32)
        self._stream.accept_waveform(16000, tail_pad)
        self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        text = self._recognizer.get_result(self._stream).strip()
        self.reset()
        return text

    def reset(self) -> None:
        self._stream = self._recognizer.create_stream()
        self._last_text = ""


class NullOrInjectedASR:
    """Fallback ASR used when local Zipformer weights are not yet downloaded.

    Supports live browser WebSpeech / UI text injection and deterministic test scripts.
    """

    def __init__(self) -> None:
        self._injected = ""

    @property
    def name(self) -> str:
        return "Browser/Injected-ASR (no local Zipformer model found)"

    def inject_partial(self, text: str) -> None:
        self._injected = text

    def accept_waveform(self, sample_rate: int, pcm_f32: np.ndarray) -> str:
        return self._injected

    def get_partial(self) -> str:
        return self._injected

    def finalize_utterance(self) -> str:
        text = self._injected.strip()
        self._injected = ""
        return text

    def reset(self) -> None:
        self._injected = ""


def create_asr(speech_cfg: SpeechConfig) -> StreamingASR:
    model_dir = resolve_path(speech_cfg.sherpa_model_dir)
    if speech_cfg.asr_backend == "sherpa":
        return SherpaStreamingASR(model_dir)
    if speech_cfg.asr_backend == "auto" and model_dir.exists():
        try:
            return SherpaStreamingASR(model_dir)
        except Exception:
            pass
    return NullOrInjectedASR()
