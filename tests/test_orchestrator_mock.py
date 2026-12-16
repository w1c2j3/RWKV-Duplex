"""End-to-end async orchestrator & FastAPI WebRTC signaling tests (CPU mock backend)."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import httpx
import pytest
from aiortc import RTCPeerConnection

from rwkv_duplex.config import AppConfig
from rwkv_duplex.core.fsm import DuplexState
from rwkv_duplex.core.orchestrator import DuplexOrchestrator, NullAudioOutputSink
from rwkv_duplex.core.rwkv_backend import MockRWKVBackend
from rwkv_duplex.perception.asr import NullOrInjectedASR
from rwkv_duplex.perception.vad import RMSVad
from rwkv_duplex.protocol.events import RollbackEvent, TelemetryEvent
from rwkv_duplex.server.app import create_app, main
from rwkv_duplex.speech.tts import ToneTestTTS


@pytest.mark.parametrize("use_tls", [False, True])
def test_server_tls_options(monkeypatch: pytest.MonkeyPatch, use_tls: bool) -> None:
    argv = ["rwkv-duplex-server", "--mock"]
    if use_tls:
        argv.extend(["--ssl-certfile", "cert.pem", "--ssl-keyfile", "key.pem"])
    monkeypatch.setattr("sys.argv", argv)
    with patch("rwkv_duplex.server.app.uvicorn.run") as run:
        main()
    assert run.call_args.kwargs["ssl_certfile"] == ("cert.pem" if use_tls else None)
    assert run.call_args.kwargs["ssl_keyfile"] == ("key.pem" if use_tls else None)


@pytest.mark.parametrize("flag", ["--ssl-certfile", "--ssl-keyfile"])
def test_server_rejects_incomplete_tls(monkeypatch: pytest.MonkeyPatch, flag: str) -> None:
    monkeypatch.setattr("sys.argv", ["rwkv-duplex-server", flag, "only.pem"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2


@pytest.mark.asyncio
async def test_orchestrator_turn_backchannel_and_barge_in_rollback() -> None:
    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    backend = MockRWKVBackend()
    backend.set_scripted_reply(
        "第一句内容已经播出了，第二句内容正在缓冲中，第三句内容完全还没来得及说出来。"
    )
    vad = RMSVad()
    asr = NullOrInjectedASR()
    tts = ToneTestTTS(target_sr=24000, ms_per_char=120.0)
    sink = NullAudioOutputSink()
    events: list[TelemetryEvent] = []

    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=vad,
        asr=asr,
        tts=tts,
        audio_sink=sink,
        emit_event=events.append,
    )
    await orch.initialize()

    # 1. Start an assistant turn
    await orch.handle_browser_asr_transcript("请详细解释一下方案", is_final=True)
    # Wait until at least 2 TTS clauses have been synthesized and PTS-bound
    for _ in range(50):
        if len(sink.enqueued_chunks) >= 2:
            break
        await asyncio.sleep(0.02)
    assert len(sink.enqueued_chunks) >= 2
    assert orch.fsm_state == DuplexState.SPEAKING

    # 2. Send a backchannel ("嗯，对") while speaking -> must NOT interrupt or rollback!
    flushes_before = len(sink.flushed_events)
    await orch.handle_browser_asr_transcript("嗯，对", is_final=True)
    assert len(sink.flushed_events) == flushes_before
    assert not any(isinstance(e, RollbackEvent) for e in events)

    # 3. Simulate browser has only played up to the END of chunk #1 (first sentence only)
    _, first_snap_id, _, first_end_pts = sink.enqueued_chunks[0]
    orch.update_client_played_ms(first_end_pts + 5.0)

    # 4. Trigger Barge-in! Should cancel playback and roll back to chunk #1's snapshot
    rb = await orch.force_barge_in("等等，换个简短的")
    assert rb is not None
    assert rb.target_meta.snapshot_id == first_snap_id
    assert len(rb.kept_text) > 0
    assert len(rb.discarded_text) > 0
    assert len(sink.flushed_events) > flushes_before

    rb_events = [e for e in events if isinstance(e, RollbackEvent)]
    assert len(rb_events) == 1
    assert rb_events[0].target_snapshot_id == first_snap_id

    await orch.close()


@pytest.mark.asyncio
async def test_fastapi_health_and_webrtc_offer_handshake() -> None:
    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    cfg.speech.tts_backend = "tone"
    cfg.speech.vad_backend = "rms"
    cfg.speech.asr_backend = "mock"
    app = create_app(cfg)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            h = await client.get("/api/health")
            assert h.status_code == 200
            body = h.json()
            assert body["status"] == "ok"
            assert "MockRWKVBackend" in body["backend"]

            # Real aiortc SDP Offer -> Answer -> DTLS -> SCTP DataChannel end-to-end test
            from aiortc import RTCConfiguration, RTCSessionDescription

            pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
            dc = pc.createDataChannel("duplex-control")
            dc_open = asyncio.Event()
            got_session_info = asyncio.Event()
            got_reply = asyncio.Event()

            @dc.on("open")
            def on_open() -> None:
                dc_open.set()

            @dc.on("message")
            def on_msg(raw: str) -> None:
                if '"session_info"' in raw:
                    got_session_info.set()
                if '"role":"assistant"' in raw or '"role": "assistant"' in raw:
                    got_reply.set()

            pc.addTransceiver("audio", direction="recvonly")
            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)

            resp = await client.post(
                "/api/offer",
                json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
            )
            assert resp.status_code == 200
            ans = resp.json()
            assert ans["type"] == "answer"
            assert "v=0" in ans["sdp"]
            sid = ans["session_id"]

            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=ans["sdp"], type=ans["type"])
            )
            await asyncio.wait_for(dc_open.wait(), timeout=4.0)
            await asyncio.wait_for(got_session_info.wait(), timeout=3.0)

            dc.send('{"type":"text_turn","text":"你好，测试实时通路"}')
            await asyncio.wait_for(got_reply.wait(), timeout=4.0)

            del_resp = await client.delete(f"/api/sessions/{sid}")
            assert del_resp.status_code == 200
            assert del_resp.json()["closed"] is True
            await pc.close()


@pytest.mark.asyncio
async def test_bystander_chatter_does_not_trap_listening() -> None:
    import numpy as np

    cfg = AppConfig()
    cfg.rwkv.backend = "mock"
    cfg.duplex.turn_taking.nearfield_rms_threshold = 0.02
    cfg.duplex.turn_taking.browser_endpoint_silence_ms = 200
    cfg.duplex.turn_taking.browser_partial_timeout_ms = 500
    backend = MockRWKVBackend()
    sink = NullAudioOutputSink()
    orch = DuplexOrchestrator(
        config=cfg,
        backend=backend,
        vad=RMSVad(rms_threshold=0.005),  # Even if VAD fires on quiet bystander
        asr=NullOrInjectedASR(),
        tts=ToneTestTTS(target_sr=24000, ms_per_char=40.0),
        audio_sink=sink,
    )
    await orch.initialize()

    t = np.linspace(0, 0.02, 320, endpoint=False, dtype=np.float32)
    bystander_frame = (0.010 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)  # rms ~0.007 < 0.02
    user_frame = (0.080 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)       # rms ~0.056 >= 0.02

    # 1. Bystander muttering alone -> Browser ASR partial must be ignored, FSM stays IDLE
    for _ in range(5):
        await orch.process_audio_frame(bystander_frame, 16000)
    await orch.handle_browser_asr_transcript("旁边有人在嘀咕什么", is_final=False, from_mic_asr=True)
    assert orch.fsm_state == DuplexState.IDLE

    # 2. Near-field user speaks -> enters LISTENING, then stops while bystander keeps muttering
    for _ in range(5):
        await orch.process_audio_frame(user_frame, 16000)
    await orch.handle_browser_asr_transcript("介绍一下全双工", is_final=False, from_mic_asr=True)
    assert orch.fsm_state == DuplexState.LISTENING

    # Wait 360ms wall time + pump bystander frames (240ms > 200ms endpoint silence)
    await asyncio.sleep(0.38)
    for _ in range(15):
        await orch.process_audio_frame(bystander_frame, 16000)

    # Server auto-endpoints and transitions to SPEAKING instead of getting stuck in LISTENING!
    assert orch.fsm_state == DuplexState.SPEAKING
    turn_id_before_dup = orch._turn_counter

    # 3. Delayed duplicate Chrome `isFinal=True` must be deduplicated cleanly
    await orch.handle_browser_asr_transcript("介绍一下全双工", is_final=True, from_mic_asr=True)
    assert orch._turn_counter == turn_id_before_dup

    await orch.close()
