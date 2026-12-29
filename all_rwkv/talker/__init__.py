"""100% Pure RWKV-7 Bilingual TTS & Vocoder Suite (`0` Attention, `0` Borrowed Weights)."""
from __future__ import annotations

from all_rwkv.talker.pure_rwkv_melflow import (
    PureMelFlowConfig,
    PureRwkvAdaFlowBlock,
    PureRwkvDurationPredictor,
    Rwkv7MelFlowTTS,
    expand_durations_to_frames,
    monotonic_align_durations,
    sanitize_tts_text,
)
from all_rwkv.talker.pure_rwkv_talker import (
    ID_TO_SPEAKER,
    PureRWKV7Backbone,
    PureRwkv7DepthPredictor,
    PureRwkvPhonemeEncoder,
    PureTalkerStreamState,
    PureTalkerV5Config,
    Rwkv7PureTalkerV5,
    SPEAKER_IDS,
)
from all_rwkv.talker.pure_rwkv_vocoder import (
    PureVocoderConfig,
    PureVocoderStreamState,
    Rwkv7CausalVocoder,
)
from all_rwkv.talker.pure_rwkv_vocos import (
    MelFrontend24k,
    PureBiRWKV7SpectralBlock,
    PureVocosConfig,
    Rwkv7VocosVocoder,
)

__all__ = [
    "SPEAKER_IDS",
    "ID_TO_SPEAKER",
    "PureMelFlowConfig",
    "PureRwkvDurationPredictor",
    "PureRwkvAdaFlowBlock",
    "Rwkv7MelFlowTTS",
    "sanitize_tts_text",
    "monotonic_align_durations",
    "expand_durations_to_frames",
    "MelFrontend24k",
    "PureBiRWKV7SpectralBlock",
    "PureVocosConfig",
    "Rwkv7VocosVocoder",
    "PureRWKV7Backbone",
    "PureRwkvPhonemeEncoder",
    "PureRwkv7DepthPredictor",
    "PureTalkerV5Config",
    "PureTalkerStreamState",
    "Rwkv7PureTalkerV5",
    "PureVocoderConfig",
    "PureVocoderStreamState",
    "Rwkv7CausalVocoder",
]
