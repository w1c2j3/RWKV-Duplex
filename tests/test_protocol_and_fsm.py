"""Unit tests for TimeSlice protocol, PID Gate, Arbitrator, TextChunker, and PID loss."""

from __future__ import annotations

import numpy as np
import pytest

from rwkv_duplex.config import PIDGateConfig, TurnTakingConfig
from rwkv_duplex.core.arbitrator import (
    ArbitrationVerdict,
    Phase1Arbitrator,
    Phase2ControlTokenArbitrator,
)
from rwkv_duplex.core.fsm import DuplexState, TurnTakingFSM
from rwkv_duplex.core.pid_gate import PIDSilenceGate
from rwkv_duplex.protocol.timeslice import (
    ControlToken,
    Phase1PromptFormatter,
    SENSEVOICE_TIMESLICE,
    WHISPER_TIMESLICE,
    TimeSliceSpec,
)
from rwkv_duplex.speech.text_chunker import StreamingTextChunker
from rwkv_duplex.training.pid_loss import compute_pid_regularization_numpy
from rwkv_duplex.training.synth_duplex_data import build_duplex_training_sample


def test_timeslice_integer_alignment() -> None:
    assert SENSEVOICE_TIMESLICE.webrtc_frames_per_slice == 18
    assert SENSEVOICE_TIMESLICE.audio_tokens_per_slice == 3
    assert SENSEVOICE_TIMESLICE.samples_per_slice(16000) == 5760

    assert WHISPER_TIMESLICE.webrtc_frames_per_slice == 20
    assert WHISPER_TIMESLICE.audio_tokens_per_slice == 4
    assert WHISPER_TIMESLICE.samples_per_slice(16000) == 6400

    bad = TimeSliceSpec("bad", raw_frame_ms=60.0, downsample_stride=2, timeslice_ms=350)
    with pytest.raises(ValueError):
        _ = bad.webrtc_frames_per_slice
    with pytest.raises(ValueError):
        _ = bad.audio_tokens_per_slice


def test_pid_gate_freezes_and_preserves_pre_roll() -> None:
    gate = PIDSilenceGate(
        PIDGateConfig(enabled=True, silence_freeze_ms=100, pre_roll_ms=60),
        frame_ms=20.0,
    )
    silence = np.zeros((320,), dtype=np.float32)

    # Starts frozen in IDLE silence
    for idx in range(10):
        frame = np.full((320,), float(idx + 1) * 0.001, dtype=np.float32)
        dec = gate.update(frame, is_speech=False, assistant_speaking=False)
        assert dec.frozen is True
        assert dec.should_step_rwkv is False

    assert gate.skipped_silence_frames == 10

    # Speech onset unfreezes and delivers exact 60ms (3 frames = 960 samples) pre-roll
    speech = np.full((320,), 0.2, dtype=np.float32)
    onset = gate.update(speech, is_speech=True, assistant_speaking=False)
    assert onset.frozen is False
    assert onset.just_unfroze is True
    assert onset.should_step_rwkv is True
    assert onset.pre_roll_pcm is not None
    assert onset.pre_roll_pcm.size == 960

    # Disabling PID gate lets every frame step
    gate.enabled = False
    dec_off = gate.update(silence, is_speech=False, assistant_speaking=False)
    assert dec_off.frozen is False
    assert dec_off.should_step_rwkv is True


def test_arbitrator_distinguishes_backchannel_barge_in_and_noise() -> None:
    arb = Phase1Arbitrator(TurnTakingConfig())

    bc = arb.evaluate_overlap(speech_duration_ms=220, trailing_silence_ms=180, partial_asr_text="嗯，对")
    assert bc.verdict == ArbitrationVerdict.BACKCHANNEL

    kw = arb.evaluate_overlap(speech_duration_ms=160, trailing_silence_ms=0, partial_asr_text="等一下")
    assert kw.verdict == ArbitrationVerdict.BARGE_IN

    sustained = arb.evaluate_overlap(
        speech_duration_ms=420, trailing_silence_ms=0, partial_asr_text="帮我查一下明天天气"
    )
    assert sustained.verdict == ArbitrationVerdict.BARGE_IN

    noise = arb.evaluate_overlap(speech_duration_ms=80, trailing_silence_ms=200, partial_asr_text="")
    assert noise.verdict == ArbitrationVerdict.NOISE


def test_phase2_control_token_arbitrator() -> None:
    arb = Phase2ControlTokenArbitrator(incomplete_id=10, ignore_id=11, response_id=12)
    tok, prob = arb.evaluate_logits(np.array([0.1, 0.2, 4.5], dtype=np.float32))
    assert tok == ControlToken.RESPONSE
    assert prob > 0.9

    tok2, _ = arb.evaluate_logits(np.array([0.1, 3.8, -1.0], dtype=np.float32))
    assert tok2 == ControlToken.IGNORE


def test_text_chunker_aggressive_first_chunk_and_think_strip() -> None:
    chunker = StreamingTextChunker()
    out: list[str] = []
    for delta in [">", "<think>", "内部思考", "</think>", "好的，", "这是实时语音测试。", "第二句。"]:
        out.extend(chunker.feed(delta))
    tail = chunker.flush()
    if tail:
        out.append(tail)
    assert out[0] == "好的，这是" or out[0].startswith("好的")
    assert all("think" not in s and "内部思考" not in s for s in out)
    assert "".join(out) == "好的，这是实时语音测试。第二句。"

    # Ensure trailing "\n\nUser:" role marker NEVER leaks "User" into TTS chunks
    c2 = StreamingTextChunker()
    leaked: list[str] = []
    for delta in ["你好，有什么可以帮你的？", "\n\n", "User", ":"]:
        leaked.extend(c2.feed(delta))
    tail2 = c2.flush()
    if tail2:
        leaked.append(tail2)
    joined = "".join(leaked)
    assert "User" not in joined
    assert joined == "你好，有什么可以帮你的？"


def test_phase2_sample_and_pid_loss() -> None:
    sample = build_duplex_training_sample(
        "barge_in",
        user_slices=2,
        assistant_reply="建议先部署大一点的模型版本",
        cut_char_index=6,
        followup_reply="好的，切换成轻量版本。",
    )
    assert ControlToken.INTERRUPTED.value in sample.sequence_text
    assert ControlToken.RESPONSE.value in sample.sequence_text
    assert sample.timeslice_ms == 360
    assert sample.tokens_per_slice == 3

    w = np.array([[[0.99, 0.99], [0.5, 0.5]]], dtype=np.float32)
    k = np.array([[[0.01, 0.01], [2.0, 2.0]]], dtype=np.float32)
    idle_mask = np.array([[1, 0]], dtype=np.int32)
    loss_good = compute_pid_regularization_numpy(w, k, idle_mask)
    assert loss_good < 0.001

    w_bad = np.array([[[0.5, 0.5], [0.5, 0.5]]], dtype=np.float32)
    loss_bad = compute_pid_regularization_numpy(w_bad, k, idle_mask)
    assert loss_bad > 0.2


def test_fsm_transitions_and_prompt_formatter() -> None:
    seen: list[tuple[DuplexState, DuplexState]] = []
    fsm = TurnTakingFSM(on_transition=lambda rec: seen.append((rec.prev_state, rec.new_state)))
    fsm.transition(DuplexState.LISTENING, "vad")
    fsm.transition(DuplexState.SPEAKING, "reply")
    fsm.transition(DuplexState.ARBITRATING, "overlap")
    fsm.transition(DuplexState.ROLLING_BACK, "barge_in")
    assert seen[-1] == (DuplexState.ARBITRATING, DuplexState.ROLLING_BACK)

    fmt = Phase1PromptFormatter()
    p = fmt.format_user_turn("你好", has_prior_context=True)
    assert p.startswith("\n\nUser: 你好\n\nAssistant: <think>\n</think>\n")
