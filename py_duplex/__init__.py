"""RWKV-Duplex v4.2 unified runtime package (Zero-ASR C++/HIP/CUDA engine + streaming TTS + Web/Mobile server)."""

from py_duplex.audio_utils import (
    CHUNK_16K,
    CHUNK_SEC,
    FRAME_BYTES,
    SR_AUDIO,
    SR_CTRL,
)
from py_duplex.config import DuplexConfig, resolve_engine_command
from py_duplex.voices import ANIME8_VOICES, VOICE_PERSONAS, build_persona_system_prompt

__all__ = [
    "ANIME8_VOICES",
    "CHUNK_16K",
    "CHUNK_SEC",
    "DuplexConfig",
    "FRAME_BYTES",
    "SR_AUDIO",
    "SR_CTRL",
    "VOICE_PERSONAS",
    "build_persona_system_prompt",
    "resolve_engine_command",
]
