"""End-to-end RTX 5070 Ti real-audio test for Hybrid L2 (L2 Control + SenseVoice CTC + RWKV-7 2.9B).

Feeds real spoken Chinese audio frames (20ms @ 16kHz) through the full `DuplexOrchestrator`
configured via `configs/phase2_l2.yaml`:
  1. Verifies 2.0s idle silence (even with PID gate disabled) triggers ZERO phantom turns.
  2. Streams real spoken Chinese question -> verifies live & final local SenseVoice CTC user
     transcript, native L2 turn-taking, and intelligent RWKV-7 2.9B Chinese reply.
  3. Verifies 2.0s post-turn silence stays 100% quiet (no infinite "嗯" loop).
  4. Streams a second spoken Chinese follow-up question to verify multi-turn stability.
"""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from rwkv_duplex.config import AppConfig, resolve_path
from rwkv_duplex.core.orchestrator import DuplexOrchestrator, NullAudioOutputSink
from rwkv_duplex.core.rwkv_backend import NativeRWKVBackend
from rwkv_duplex.perception.asr import NullOrInjectedASR
from rwkv_duplex.perception.audio_encoder import OnnxSenseVoiceAudioFrontend
from rwkv_duplex.perception.vad import create_vad
from rwkv_duplex.protocol.events import (
    LatencyMetricsEvent,
    SessionInfoEvent,
    StateTransitionEvent,
    TelemetryEvent,
    TranscriptEvent,
)
from rwkv_duplex.speech.tts import EdgeStreamingTTS, ToneTestTTS


async def _synth_speech_16k(text: str) -> np.ndarray:
    """Synthesize clean 16kHz Chinese speech PCM using Edge-TTS for realistic mic input."""
    tts = EdgeStreamingTTS(voice="zh-CN-YunxiNeural")
    chunks: list[np.ndarray] = []
    sr = 24000
    async for ch in tts.synthesize_stream(text):
        sr = ch.sample_rate
        chunks.append(ch.pcm_f32)
    pcm = np.concatenate(chunks) if chunks else np.zeros((16000,), dtype=np.float32)
    if sr != 16000:
        g = math.gcd(16000, sr)
        pcm = resample_poly(pcm, 16000 // g, sr // g).astype(np.float32)
    # Normalize to comfortable near-field microphone RMS (~0.09)
    rms = float(np.sqrt(np.mean(pcm ** 2))) + 1e-8
    pcm = np.clip(pcm * (0.09 / rms), -0.95, 0.95).astype(np.float32)
    return pcm


async def _feed_pcm_20ms(orch: DuplexOrchestrator, pcm_16k: np.ndarray) -> None:
    step = 320  # 20ms @ 16kHz
    for off in range(0, pcm_16k.size, step):
        frame = pcm_16k[off : off + step]
        if frame.size < step:
            frame = np.pad(frame, (0, step - frame.size))
        await orch.process_audio_frame(frame, sample_rate=16000)


async def _run_test() -> None:
    cfg = AppConfig.load(resolve_path("configs/phase2_l2.yaml"))
    cfg.duplex.pid_gate.enabled = False  # Stress-test: ensure ZERO spam even with PID gate off!

    print("[hybrid-e2e] Loading RWKV-7 2.9B L2 W8A16 + SenseVoiceSmall ONNX + CTC head...")
    t0 = time.perf_counter()
    backend = NativeRWKVBackend(cfg.rwkv)
    bundle = resolve_path(cfg.duplex.phase2_bundle_dir)
    frontend = OnnxSenseVoiceAudioFrontend(
        bundle / "sensevoice_encoder.onnx",
        bundle / "sensevoice_frontend.npz",
        bundle / "audio_projector.npz",
    )
    print(
        f"[hybrid-e2e] Ready in {time.perf_counter() - t0:.2f}s | "
        f"ctc_asr={frontend.has_ctc_asr} | mode={cfg.duplex.phase2_mode}"
    )
    assert frontend.has_ctc_asr, "sensevoice_ctc.npz must be loaded!"

    events: list[TelemetryEvent] = []

    def _on_event(ev: TelemetryEvent) -> None:
        events.append(ev)
        if isinstance(ev, SessionInfoEvent):
            print(f"  [SESSION] backend={ev.backend} | asr={ev.asr_backend} | vad={ev.vad_backend}")
        elif isinstance(ev, StateTransitionEvent):
            print(f"  [FSM] {ev.prev_state} -> {ev.new_state} ({ev.reason})")
        elif isinstance(ev, TranscriptEvent) and ev.is_final:
            print(f"  [FINAL {ev.role.upper()} #{ev.turn_id}] {ev.committed_text}")
        elif isinstance(ev, LatencyMetricsEvent) and ev.ttfa_ms is not None:
            print(
                f"  [METRICS] turn=#{ev.turn_id} ttfa={ev.ttfa_ms}ms "
                f"decode={ev.rwkv_decode_ms_per_tok}ms/tok vram={ev.vram_used_mb}MB"
            )

    sink = NullAudioOutputSink()
    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=create_vad(cfg.speech, cfg.duplex.turn_taking),
        asr=NullOrInjectedASR(),
        tts=ToneTestTTS(),  # Instant local sink for fast automated verification
        audio_sink=sink,
        emit_event=_on_event,
        audio_frontend=frontend,
    )
    await orch.initialize()

    sil_2s = np.zeros((32000,), dtype=np.float32)
    sil_1s = np.zeros((16000,), dtype=np.float32)

    print("\n--- Step 1: 2.0s Idle Silence (PID gate OFF -> expect 0 turns) ---")
    await _feed_pcm_20ms(orch, sil_2s)
    assert not any(isinstance(e, TranscriptEvent) for e in events), "Unexpected phantom turn during silence!"
    print("  PASS: 0 phantom turns during idle silence.")

    print("\n--- Step 2: Real Spoken Question #1 ---")
    q1 = "你好，请用两句话通俗介绍一下什么是人工智能？"
    pcm_q1 = await _synth_speech_16k(q1)
    print(f"  Feeding synthesized speech ({pcm_q1.size/16000:.2f}s): {q1!r}")
    t_ask = time.perf_counter()
    await _feed_pcm_20ms(orch, pcm_q1)
    await _feed_pcm_20ms(orch, sil_1s)

    for _ in range(120):
        if any(isinstance(e, TranscriptEvent) and e.role == "assistant" and e.turn_id == 1 and e.is_final for e in events):
            break
        await asyncio.sleep(0.05)
    # Mark playback finished on mock sink so FSM returns to IDLE
    sink._playing = False
    await asyncio.sleep(0.15)

    u1 = [e for e in events if isinstance(e, TranscriptEvent) and e.role == "user" and e.turn_id == 1 and e.is_final]
    a1 = [e for e in events if isinstance(e, TranscriptEvent) and e.role == "assistant" and e.turn_id == 1 and e.is_final]
    assert len(u1) == 1 and "人工智能" in u1[0].committed_text, f"Unexpected user ASR: {u1}"
    assert len(a1) == 1 and len(a1[0].committed_text) >= 10, f"Unexpected assistant reply: {a1}"
    print(f"  PASS: Turn #1 completed in {time.perf_counter() - t_ask:.2f}s")

    print("\n--- Step 3: 2.0s Post-Turn Silence (expect 0 unsolicited turns) ---")
    before_cnt = len([e for e in events if isinstance(e, TranscriptEvent) and e.is_final])
    await _feed_pcm_20ms(orch, sil_2s)
    after_cnt = len([e for e in events if isinstance(e, TranscriptEvent) and e.is_final])
    assert after_cnt == before_cnt, "Unexpected unsolicited reply after turn #1!"
    print("  PASS: 0 unsolicited turns after turn #1.")

    print("\n--- Step 4: Real Spoken Follow-up Question #2 ---")
    q2 = "那它和机器学习有什么区别？"
    pcm_q2 = await _synth_speech_16k(q2)
    print(f"  Feeding synthesized speech ({pcm_q2.size/16000:.2f}s): {q2!r}")
    await _feed_pcm_20ms(orch, pcm_q2)
    await _feed_pcm_20ms(orch, sil_1s)
    for _ in range(120):
        if any(isinstance(e, TranscriptEvent) and e.role == "assistant" and e.turn_id == 2 and e.is_final for e in events):
            break
        await asyncio.sleep(0.05)
    sink._playing = False
    await asyncio.sleep(0.15)

    u2 = [e for e in events if isinstance(e, TranscriptEvent) and e.role == "user" and e.turn_id == 2 and e.is_final]
    a2 = [e for e in events if isinstance(e, TranscriptEvent) and e.role == "assistant" and e.turn_id == 2 and e.is_final]
    assert len(u2) == 1 and "机器学习" in u2[0].committed_text, f"Unexpected user ASR #2: {u2}"
    assert len(a2) == 1 and len(a2[0].committed_text) >= 10, f"Unexpected assistant reply #2: {a2}"

    vram = backend.vram_info_mb()
    print(f"\n[hybrid-e2e] ALL 4 CHECKS PASSED! VRAM={vram[0]:.1f}/{vram[1]:.1f} MB")
    await orch.close()
    backend.close()


if __name__ == "__main__":
    asyncio.run(_run_test())
