"""Typed WebRTC DataChannel event protocol for browser telemetry & control."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field


def now_ms() -> float:
    return time.perf_counter() * 1000.0


class TelemetryEvent(BaseModel):
    type: str
    ts_ms: float = Field(default_factory=now_ms)

    def to_json(self) -> str:
        return self.model_dump_json()


class StateTransitionEvent(TelemetryEvent):
    type: Literal["state_transition"] = "state_transition"
    prev_state: str
    new_state: str
    reason: str
    pid_frozen: bool = False
    skipped_silence_frames: int = 0


class VadTelemetryEvent(TelemetryEvent):
    type: Literal["vad_telemetry"] = "vad_telemetry"
    is_speech: bool
    prob: float
    rms: float
    pid_frozen: bool
    silence_ms: float
    skipped_silence_frames: int


class TranscriptEvent(TelemetryEvent):
    type: Literal["transcript"] = "transcript"
    role: Literal["user", "assistant", "system"]
    turn_id: int
    is_final: bool
    committed_text: str
    speculative_text: str = ""
    discarded_text: str = ""


class RollbackEvent(TelemetryEvent):
    type: Literal["rollback"] = "rollback"
    turn_id: int
    reason: str
    played_ms: float
    target_snapshot_id: int
    restore_dma_ms: float
    kept_text: str
    discarded_text: str


class FlushAudioEvent(TelemetryEvent):
    type: Literal["flush_audio"] = "flush_audio"
    turn_id: int
    reason: str


class LatencyMetricsEvent(TelemetryEvent):
    type: Literal["latency_metrics"] = "latency_metrics"
    turn_id: int
    ttfa_ms: float | None = None
    barge_in_ms: float | None = None
    rwkv_decode_ms_per_tok: float | None = None
    ring_capture_ms: float | None = None
    ring_restore_ms: float | None = None
    ring_used_slots: int = 0
    ring_capacity: int = 64
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None


class SessionInfoEvent(TelemetryEvent):
    type: Literal["session_info"] = "session_info"
    backend: str
    model_name: str
    vocab_size: int
    hidden_size: int
    num_layers: int
    state_bytes_per_slot: int
    vad_backend: str
    asr_backend: str
    tts_backend: str
    pid_gate_enabled: bool
    timeslice_ms: int
    nearfield_rms_threshold: float = 0.018


def parse_client_message(raw: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    msg_type = str(raw.get("type", "unknown"))
    return msg_type, raw
