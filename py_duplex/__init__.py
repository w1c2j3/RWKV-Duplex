"""RWKV-Duplex v4.2 unified runtime package (Zero-ASR C++/HIP/CUDA engine + streaming TTS + Web/Mobile server)."""

from py_duplex.audio_utils import (
    CHUNK_16K,
    CHUNK_SEC,
    CROSSFADE_SAMPLES,
    FRAME_BYTES,
    SR_AUDIO,
    SR_CTRL,
    crossfade_chunks,
    load_wav_mono,
    smooth_chunk_boundary,
)
from py_duplex.config import DuplexConfig, resolve_engine_command
from py_duplex.voices import ANIME8_VOICES, VOICE_PERSONAS, build_persona_system_prompt

__all__ = [
    "ANIME8_VOICES",
    "CHUNK_16K",
    "CHUNK_SEC",
    "CROSSFADE_SAMPLES",
    "DuplexConfig",
    "FRAME_BYTES",
    "SR_AUDIO",
    "SR_CTRL",
    "VOICE_PERSONAS",
    "build_persona_system_prompt",
    "crossfade_chunks",
    "load_wav_mono",
    "resolve_engine_command",
    "smooth_chunk_boundary",
]
