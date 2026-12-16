"""Voice Activity Detection (Silero ONNX v5 + RMS adaptive fallback)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from rwkv_duplex.config import SpeechConfig, TurnTakingConfig, resolve_path


@dataclass(frozen=True)
class VADResult:
    is_speech: bool
    prob: float
    rms: float


class VADBackend(Protocol):
    @property
    def name(self) -> str: ...
    def reset(self) -> None: ...
    def process_frame(self, pcm_f32: np.ndarray, sample_rate: int = 16000) -> VADResult: ...


class RMSVad:
    """Zero-dependency adaptive RMS energy VAD (CPU, <0.05ms/frame)."""

    def __init__(self, rms_threshold: float = 0.012) -> None:
        self._base_threshold = rms_threshold
        self._noise_floor = rms_threshold * 0.4
        self._hangover_frames = 0

    @property
    def name(self) -> str:
        return "RMS-Adaptive-VAD"

    def reset(self) -> None:
        self._noise_floor = self._base_threshold * 0.4
        self._hangover_frames = 0

    def process_frame(self, pcm_f32: np.ndarray, sample_rate: int = 16000) -> VADResult:
        if pcm_f32.size == 0:
            return VADResult(is_speech=False, prob=0.0, rms=0.0)
        rms = float(np.sqrt(np.mean(np.square(pcm_f32, dtype=np.float32))))
        thresh = max(self._base_threshold, self._noise_floor * 2.5)
        prob = min(1.0, rms / max(thresh * 1.5, 1e-6))

        if rms >= thresh:
            self._hangover_frames = 4
            is_speech = True
        else:
            # Slowly adapt background noise floor during quiet periods
            self._noise_floor = 0.97 * self._noise_floor + 0.03 * rms
            if self._hangover_frames > 0:
                self._hangover_frames -= 1
                is_speech = True
            else:
                is_speech = False
        return VADResult(is_speech=is_speech, prob=prob, rms=rms)


class SileroONNXVad:
    """CPU Silero VAD v5 via onnxruntime (buffers 20ms frames into 512-sample windows)."""

    WINDOW_SAMPLES = 512  # 32ms at 16kHz

    def __init__(
        self,
        onnx_path: Path,
        threshold: float = 0.50,
    ) -> None:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        self._threshold = threshold
        self._buf = np.empty((0,), dtype=np.float32)
        self._context = np.zeros((1, 64), dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._h = np.zeros((2, 1, 64), dtype=np.float32)
        self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self._last_prob = 0.0

    @property
    def name(self) -> str:
        return "Silero-VAD-ONNX (CPU)"

    def reset(self) -> None:
        self._buf = np.empty((0,), dtype=np.float32)
        self._context.fill(0.0)
        self._state.fill(0.0)
        self._h.fill(0.0)
        self._c.fill(0.0)
        self._last_prob = 0.0

    def _run_window(self, window: np.ndarray, sample_rate: int) -> float:
        x = window.reshape(1, -1).astype(np.float32)
        sr = np.array([sample_rate], dtype=np.int64)
        if "state" in self._input_names:
            # Silero VAD v5 signature: input [1, 576] = [context(64), chunk(512)]
            x_ctx = np.concatenate([self._context, x], axis=1)
            out, new_state = self._session.run(
                None,
                {"input": x_ctx, "state": self._state, "sr": sr},
            )
            self._context = x_ctx[:, -64:]
            self._state = new_state
            return float(np.squeeze(out))
        # Silero VAD v4 signature: input, sr, h, c
        out, new_h, new_c = self._session.run(
            None,
            {"input": x, "sr": sr, "h": self._h, "c": self._c},
        )
        self._h = new_h
        self._c = new_c
        return float(np.squeeze(out))

    def process_frame(self, pcm_f32: np.ndarray, sample_rate: int = 16000) -> VADResult:
        if pcm_f32.size == 0:
            return VADResult(is_speech=False, prob=self._last_prob, rms=0.0)
        rms = float(np.sqrt(np.mean(np.square(pcm_f32, dtype=np.float32))))
        self._buf = np.concatenate([self._buf, pcm_f32.astype(np.float32, copy=False)])
        while self._buf.size >= self.WINDOW_SAMPLES:
            win = self._buf[: self.WINDOW_SAMPLES]
            self._buf = self._buf[self.WINDOW_SAMPLES :]
            self._last_prob = self._run_window(win, sample_rate)
        return VADResult(
            is_speech=self._last_prob >= self._threshold,
            prob=self._last_prob,
            rms=rms,
        )


def create_vad(speech_cfg: SpeechConfig, turn_cfg: TurnTakingConfig) -> VADBackend:
    onnx_path = resolve_path(speech_cfg.silero_onnx_path)
    if speech_cfg.vad_backend == "silero":
        if not onnx_path.exists():
            raise FileNotFoundError(f"Silero VAD ONNX model not found: {onnx_path}")
        return SileroONNXVad(onnx_path, threshold=turn_cfg.vad_speech_threshold)
    if speech_cfg.vad_backend == "auto" and onnx_path.exists():
        try:
            return SileroONNXVad(onnx_path, threshold=turn_cfg.vad_speech_threshold)
        except Exception:
            pass
    return RMSVad(rms_threshold=turn_cfg.rms_speech_threshold)
