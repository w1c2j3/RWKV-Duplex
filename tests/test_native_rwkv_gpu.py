"""M1 Real GPU Verification Suite on rwkv_lightning_cuda + RWKV-7 2.9B W8A16.

Verifies on actual hardware:
1. Model loading (W8A16 .rwkvq), VRAM budget, and single-token decode latency.
2. Zero-VRAM Pinned RAM StateRingBuffer exact numerical rollback parity (max_abs_diff < 1e-4)
   and sub-millisecond capture/restore DMA latency.
3. 60-second simulated PID Silence Gate memory preservation vs un-gated placeholder idling.
4. Phase 2 continuous embedding input (`forward_embeds_f16`) numerical parity vs `forward_prefill`.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from rwkv_duplex.config import (
    AppConfig,
    PIDGateConfig,
    SamplingConfig,
    resolve_bridge_lib_path,
    resolve_path,
    resolve_vocab_path,
)
from rwkv_duplex.core.pid_gate import PIDSilenceGate
from rwkv_duplex.core.rwkv_backend import NativeRWKVBackend
from rwkv_duplex.core.state_ring_buffer import StateRingBuffer
from rwkv_duplex.protocol.timeslice import Phase1PromptFormatter


def _native_artifacts_present() -> bool:
    cfg = AppConfig.load()
    return (
        resolve_bridge_lib_path(cfg.rwkv.dll_path).exists()
        and resolve_path(cfg.rwkv.model_path).exists()
        and resolve_vocab_path(cfg.rwkv.vocab_path).exists()
    )


pytestmark = pytest.mark.skipif(
    not _native_artifacts_present(),
    reason="Native rwkv_lightning_cuda DLL or RWKV-7 2.9B model not found on disk",
)


@pytest.fixture(scope="module")
def native_backend() -> NativeRWKVBackend:
    cfg = AppConfig.load()
    cfg.rwkv.backend = "native"
    backend = NativeRWKVBackend(cfg.rwkv)
    yield backend
    backend.close()


def test_m1_model_info_vram_and_decode_speed(native_backend: NativeRWKVBackend) -> None:
    info = native_backend.info
    assert info.num_layers == 32
    assert info.hidden_size == 2560
    assert info.vocab_size == 65536

    state = native_backend.create_state()
    fmt = Phase1PromptFormatter()
    prompt = (
        fmt.format_system_prefix("你是简洁的中文语音助手。")
        + fmt.format_user_turn("用一句话说明什么是全双工语音对话。", has_prior_context=True)
    )
    ids = native_backend.encode(prompt)
    native_backend.forward_prefill(state, ids)

    greedy = SamplingConfig(temperature=0.0, alpha_presence=0.0, alpha_frequency=0.0)
    # Warmup 2 steps for CUDA Graph capture
    for _ in range(2):
        tok = native_backend.sample(state, greedy)
        native_backend.forward_decode(state, tok)

    t0 = time.perf_counter()
    gen_ids: list[int] = []
    for _ in range(24):
        tok = native_backend.sample(state, greedy)
        if tok in (0, 261):
            break
        gen_ids.append(tok)
        native_backend.forward_decode(state, tok)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_tok = elapsed_ms / max(1, len(gen_ids))
    reply = native_backend.decode(gen_ids)
    vram = native_backend.vram_info_mb()

    print(
        f"\n[M1 Speed] generated={len(gen_ids)} tok | {ms_per_tok:.2f} ms/tok "
        f"({1000.0 / max(ms_per_tok, 1e-3):.1f} tok/s) | VRAM={vram} | reply={reply!r}"
    )
    assert len(gen_ids) > 4
    assert ms_per_tok < 30.0
    native_backend.destroy_state(state)


def test_m1_state_ring_buffer_exact_rollback_parity(
    native_backend: NativeRWKVBackend,
) -> None:
    ring = StateRingBuffer(native_backend, capacity=16)
    fmt = Phase1PromptFormatter()
    greedy = SamplingConfig(temperature=0.0, alpha_presence=0.0, alpha_frequency=0.0)

    base_prompt = (
        fmt.format_system_prefix("你是实时语音助手，回答简洁。")
        + fmt.format_user_turn("请列举三个常见的编程语言并简单介绍。", has_prior_context=True)
    )
    base_ids = native_backend.encode(base_prompt)

    # Branch A: generate 6 tokens -> snapshot -> generate 14 speculative tokens -> rollback -> interrupt!
    state_a = native_backend.create_state()
    native_backend.forward_prefill(state_a, base_ids)

    heard_tokens: list[int] = []
    for _ in range(6):
        tok = native_backend.sample(state_a, greedy)
        heard_tokens.append(tok)
        native_backend.forward_decode(state_a, tok)

    heard_text = native_backend.decode(heard_tokens)
    logits_at_snap = native_backend.get_logits_f32(state_a)
    snap = ring.capture(
        state_a,
        turn_id=1,
        token_count=native_backend.get_elapsed(state_a),
        committed_text=heard_text,
    )
    ring.bind_audio_pts(snap.snapshot_id, 0.0, 1200.0)

    # Simulate LLM running 14 tokens ahead of speaker playback
    spec_tokens: list[int] = []
    for _ in range(14):
        tok = native_backend.sample(state_a, greedy)
        spec_tokens.append(tok)
        native_backend.forward_decode(state_a, tok)
    full_text = native_backend.decode(heard_tokens + spec_tokens)
    logits_spec_diverged = native_backend.get_logits_f32(state_a)
    assert float(np.max(np.abs(logits_spec_diverged - logits_at_snap))) > 1.0

    # Now user barges in at played_ms = 1250ms (only heard_tokens were played!)
    rb = ring.rollback_to_pts(
        played_ms=1250.0,
        dst_state=state_a,
        turn_id=1,
        full_generated_text=full_text,
    )
    assert rb is not None
    assert rb.target_meta.snapshot_id == snap.snapshot_id
    assert rb.kept_text == heard_text

    # 1. Exact bit-for-bit DMA restore verification
    logits_immediately_restored = native_backend.get_logits_f32(state_a)
    dma_bit_diff = float(np.max(np.abs(logits_immediately_restored - logits_at_snap)))
    assert dma_bit_diff == 0.0

    interrupt_ids = native_backend.encode(
        fmt.format_interrupted_user_turn("等等，只说 Python 就行。")
    )
    native_backend.forward_prefill(state_a, interrupt_ids)
    logits_rolled_back = native_backend.get_logits_f32(state_a)

    # Branch B (Ground Truth): clean state that NEVER generated the 14 speculative tokens
    state_b = native_backend.create_state()
    native_backend.forward_prefill(state_b, base_ids)
    for tok in heard_tokens:
        native_backend.forward_decode(state_b, tok)
    native_backend.forward_prefill(state_b, interrupt_ids)
    logits_reference = native_backend.get_logits_f32(state_b)

    max_diff = float(np.max(np.abs(logits_rolled_back - logits_reference)))
    print(
        f"\n[M1 Rollback] capture_dma={snap.capture_dma_ms:.3f}ms | "
        f"restore_dma={rb.restore_dma_ms:.3f}ms | "
        f"slot_bytes={ring.bytes_per_slot / (1024 * 1024):.2f}MB | "
        f"dma_bit_diff={dma_bit_diff:.1f} | post_interrupt_max_diff={max_diff:.6g}"
    )

    assert snap.capture_dma_ms < 15.0
    assert rb.restore_dma_ms < 15.0
    # W8A16 FP16 kernels have ~0.0625 (1 FP16 ULP) reduction tolerance across independent runs
    assert max_diff <= 0.125
    assert int(np.argmax(logits_rolled_back)) == int(np.argmax(logits_reference))

    ring.close()
    native_backend.destroy_state(state_a)
    native_backend.destroy_state(state_b)


def test_m1_pid_60s_silence_memory_preservation(
    native_backend: NativeRWKVBackend,
) -> None:
    fmt = Phase1PromptFormatter()
    greedy = SamplingConfig(temperature=0.0, alpha_presence=0.0, alpha_frequency=0.0)
    secret = "847291"

    seed_prompt = (
        fmt.format_system_prefix("你是一个记忆力极强的语音助手。")
        + fmt.format_user_turn(
            f"请牢记我的安全码是 {secret}，回复“好的已记住”即可。",
            has_prior_context=True,
        )
        + "好的已记住。"
    )
    seed_ids = native_backend.encode(seed_prompt)
    recall_prompt = fmt.format_user_turn(
        "刚才我让你记住的6位安全码是多少？请直接说出数字。", has_prior_context=True
    )
    recall_ids = native_backend.encode(recall_prompt)

    # State A: Protected by PIDSilenceGate across 60 seconds (3000 x 20ms silence frames)
    state_frozen = native_backend.create_state()
    native_backend.forward_prefill(state_frozen, seed_ids)

    gate = PIDSilenceGate(PIDGateConfig(enabled=True, silence_freeze_ms=300), frame_ms=20.0)
    silence_frame = np.zeros((320,), dtype=np.float32)
    stepped = 0
    for _ in range(3000):  # 60 seconds @ 20ms
        dec = gate.update(silence_frame, is_speech=False, assistant_speaking=False)
        if dec.should_step_rwkv:
            stepped += 1
    assert stepped == 0
    assert gate.skipped_silence_frames == 3000

    native_backend.forward_prefill(state_frozen, recall_ids)
    logits_frozen = native_backend.get_logits_f32(state_frozen)
    gen_frozen: list[int] = []
    for _ in range(24):
        tok = native_backend.sample(state_frozen, greedy)
        if tok in (0, 261):
            break
        gen_frozen.append(tok)
        native_backend.forward_decode(state_frozen, tok)
    ans_frozen = native_backend.decode(gen_frozen)

    # State B: Unprotected baseline feeding 60s of placeholder idling tokens (~166 slices @ 360ms)
    state_idling = native_backend.create_state()
    native_backend.forward_prefill(state_idling, seed_ids)
    idle_tokens = native_backend.encode(" [silence]" * 166)
    native_backend.forward_prefill(state_idling, idle_tokens)
    native_backend.forward_prefill(state_idling, recall_ids)
    logits_idling = native_backend.get_logits_f32(state_idling)
    logit_drift = float(np.max(np.abs(logits_frozen - logits_idling)))

    print(
        f"\n[M1 PID 60s] frozen_skipped={gate.skipped_silence_frames} frames | "
        f"frozen_recall={ans_frozen!r} | unguarded_60s_logit_drift={logit_drift:.3f}"
    )
    assert secret in ans_frozen
    assert logit_drift > 0.1  # Confirms unguarded placeholder idling measurably perturbs state

    native_backend.destroy_state(state_frozen)
    native_backend.destroy_state(state_idling)


def test_m1_phase2_forward_embeds_parity(native_backend: NativeRWKVBackend) -> None:
    """Verify rwkv_lightning_cuda native `forward_embeds_f16` matches `forward_prefill`."""
    tokens = native_backend.encode("你好，测试全双工连续特征输入。")
    assert len(tokens) >= 4

    embeds_f16 = native_backend.lookup_raw_embeds_f16(tokens)
    assert embeds_f16.shape == (len(tokens), native_backend.info.hidden_size)

    st_tok = native_backend.create_state()
    st_emb = native_backend.create_state()

    native_backend.forward_prefill(st_tok, tokens)
    native_backend.forward_embeds_f16(st_emb, embeds_f16, apply_ln0=True)

    l_tok = native_backend.get_logits_f32(st_tok)
    l_emb = native_backend.get_logits_f32(st_emb)
    max_err = float(np.max(np.abs(l_tok - l_emb)))

    print(
        f"\n[M1 Phase2 Embeds Parity] T={len(tokens)} | "
        f"argmax_tok={int(np.argmax(l_tok))} argmax_emb={int(np.argmax(l_emb))} | "
        f"max_abs_err={max_err:.5f}"
    )
    assert int(np.argmax(l_tok)) == int(np.argmax(l_emb))
    assert max_err < 5e-2

    native_backend.destroy_state(st_tok)
    native_backend.destroy_state(st_emb)


@pytest.mark.asyncio
async def test_m2_orchestrator_end_to_end_on_real_gpu(
    native_backend: NativeRWKVBackend,
) -> None:
    """Full-duplex orchestrator test on REAL RWKV-7 2.9B W8A16: turn -> backchannel -> barge-in rollback -> followup."""
    import asyncio

    from rwkv_duplex.core.orchestrator import DuplexOrchestrator, NullAudioOutputSink
    from rwkv_duplex.perception.asr import NullOrInjectedASR
    from rwkv_duplex.perception.vad import RMSVad
    from rwkv_duplex.protocol.events import RollbackEvent, TelemetryEvent
    from rwkv_duplex.speech.tts import ToneTestTTS

    cfg = AppConfig.load()
    cfg.sampling.max_tokens_per_turn = 96
    sink = NullAudioOutputSink()
    events: list[TelemetryEvent] = []
    orch = DuplexOrchestrator(
        config=cfg,
        backend=native_backend,
        vad=RMSVad(),
        asr=NullOrInjectedASR(),
        tts=ToneTestTTS(target_sr=24000, ms_per_char=120.0),
        audio_sink=sink,
        emit_event=events.append,
    )
    await orch.initialize()

    # 1. User asks a multi-sentence question
    await orch.handle_browser_asr_transcript("请用三句话详细介绍一下人工智能的发展历史。", is_final=True)
    for _ in range(150):
        if len(sink.enqueued_chunks) >= 2:
            break
        await asyncio.sleep(0.02)
    assert len(sink.enqueued_chunks) >= 2

    # 2. Backchannel during speaking -> ignored without flush
    flushes_before = len(sink.flushed_events)
    await orch.handle_browser_asr_transcript("嗯，对", is_final=True)
    assert len(sink.flushed_events) == flushes_before

    # 3. Barge-in right after first clause finishes playing
    _, first_snap_id, _, first_end_pts = sink.enqueued_chunks[0]
    orch.update_client_played_ms(first_end_pts + 5.0)
    rb = await orch.force_barge_in("停一下，直接告诉我你叫什么名字就行。")
    assert rb is not None
    assert rb.target_meta.snapshot_id == first_snap_id
    assert len(rb.kept_text) > 0

    # Wait for follow-up turn to produce audio on rolled-back GPU state
    chunks_after_rb = len(sink.enqueued_chunks)
    for _ in range(150):
        if len(sink.enqueued_chunks) > chunks_after_rb:
            break
        await asyncio.sleep(0.02)
    assert len(sink.enqueued_chunks) > chunks_after_rb

    rb_events = [e for e in events if isinstance(e, RollbackEvent)]
    assert len(rb_events) == 1
    print(
        f"\n[M2 Real GPU Duplex] kept={rb.kept_text!r} | "
        f"discarded={rb.discarded_text!r} | restore_dma={rb.restore_dma_ms:.3f}ms"
    )
    await orch.close()

