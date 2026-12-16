"""aiortc WebRTC PeerConnection session with interruptible PTS-tracked outbound audio."""

from __future__ import annotations

import asyncio
import fractions
import ipaddress
import json
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import aioice.ice as _aioice_ice
import av
import numpy as np
from aiortc import (
    MediaStreamTrack,
    RTCConfiguration,
    RTCPeerConnection,
    RTCSessionDescription,
)
from aiortc.rtcdtlstransport import RTCCertificate, RTCDtlsTransport
from OpenSSL import SSL
from OpenSSL._util import lib as _openssl_lib

from rwkv_duplex.config import AppConfig, resolve_bundle_dir
from rwkv_duplex.core.orchestrator import DuplexOrchestrator
from rwkv_duplex.core.rwkv_backend import RWKVBackend
from rwkv_duplex.perception.asr import create_asr
from rwkv_duplex.perception.audio_encoder import OnnxSenseVoiceAudioFrontend
from rwkv_duplex.perception.vad import create_vad
from rwkv_duplex.protocol.events import TelemetryEvent, parse_client_message
from rwkv_duplex.speech.tts import create_tts, resample_mono_f32

logger = logging.getLogger("rwkv_duplex.webrtc")

_WEBRTC_PATCHED = False


def install_aiortc_compat_patches() -> None:
    """Fix OpenSSL 3.5 (>1500B ML-KEM DTLS truncation) & VPN TUN ICE pollution on Windows."""
    global _WEBRTC_PATCHED
    if _WEBRTC_PATCHED:
        return
    _WEBRTC_PATCHED = True

    # 1. Exclude Clash/VPN fake-IP TUN ranges (198.18.0.0/15) and link-local (169.254.0.0/16)
    orig_get_host_addresses = _aioice_ice.get_host_addresses
    clash_net = ipaddress.ip_network("198.18.0.0/15")

    def _filtered_host_addresses(use_ipv4: bool, use_ipv6: bool) -> list[str]:
        addrs = orig_get_host_addresses(use_ipv4, False)
        clean: list[str] = []
        for addr in addrs:
            try:
                ip = ipaddress.ip_address(addr)
                if ip.version == 4 and (ip in clash_net or ip.is_link_local):
                    continue
                if ip.version == 6:
                    continue
            except ValueError:
                continue
            clean.append(addr)
        if "127.0.0.1" not in clean:
            clean.insert(0, "127.0.0.1")
        return clean

    _aioice_ice.get_host_addresses = _filtered_host_addresses

    # 2. Restrict DTLS curves to standard WebRTC ECDHE so flights stay <1200B MTU
    orig_create_ctx = RTCCertificate._create_ssl_context

    def _patched_create_ssl_context(self: RTCCertificate, *args: Any, **kwargs: Any) -> Any:
        ctx = orig_create_ctx(self, *args, **kwargs)
        try:
            if hasattr(_openssl_lib, "SSL_CTX_set1_curves_list"):
                _openssl_lib.SSL_CTX_set1_curves_list(
                    ctx._context, b"X25519:P-256:P-384"
                )
        except Exception as exc:
            logger.debug("SSL_CTX_set1_curves_list skipped: %s", exc)
        return ctx

    RTCCertificate._create_ssl_context = _patched_create_ssl_context  # type: ignore[method-assign]

    # 3. Drain DTLS BIO completely (4096B chunks) instead of single truncated bio_read(1500)
    async def _patched_write_ssl(self: RTCDtlsTransport) -> None:
        while True:
            try:
                data = self._ssl.bio_read(4096)
            except SSL.Error:
                break
            if not data:
                break
            await self.transport._send(data)
            self._RTCDtlsTransport__tx_bytes += len(data)  # type: ignore[attr-defined]
            self._RTCDtlsTransport__tx_packets += 1  # type: ignore[attr-defined]

    RTCDtlsTransport._write_ssl = _patched_write_ssl  # type: ignore[method-assign]
    logger.info("Installed aiortc OpenSSL 3.5 DTLS & ICE TUN compatibility patches")


install_aiortc_compat_patches()


@dataclass(frozen=True)
class _QueuedAudioFrame:
    pcm_i16: np.ndarray  # shape [960], int16 mono 48kHz (20ms)
    turn_id: int
    snapshot_id: int
    end_pts_ms: float


class DuplexAudioOutputTrack(MediaStreamTrack):
    """Interruptible 48kHz 20ms WebRTC AudioTrack with exact monotonic PTS accounting."""

    kind = "audio"
    SAMPLE_RATE = 48000
    FRAME_MS = 20
    SAMPLES_PER_FRAME = SAMPLE_RATE * FRAME_MS // 1000  # 960

    def __init__(self) -> None:
        super().__init__()
        self._queue: deque[_QueuedAudioFrame] = deque()
        self._pts_samples = 0
        self._queued_audio_pts_ms = 0.0
        self._sent_audio_pts_ms = 0.0
        self._start_time: float | None = None
        self._silence_frame = np.zeros((1, self.SAMPLES_PER_FRAME), dtype=np.int16)

    def enqueue_audio(
        self,
        pcm_f32: np.ndarray,
        sample_rate: int,
        turn_id: int,
        snapshot_id: int,
    ) -> tuple[float, float]:
        if pcm_f32.size == 0:
            return self._queued_audio_pts_ms, self._queued_audio_pts_ms

        pcm_48k = resample_mono_f32(pcm_f32, sample_rate, self.SAMPLE_RATE)
        clipped = np.clip(pcm_48k, -1.0, 1.0)
        pcm_i16 = (clipped * 32767.0).astype(np.int16)

        start_pts_ms = self._queued_audio_pts_ms
        n = pcm_i16.size
        pos = 0
        while pos < n:
            chunk = pcm_i16[pos : pos + self.SAMPLES_PER_FRAME]
            if chunk.size < self.SAMPLES_PER_FRAME:
                padded = np.zeros((self.SAMPLES_PER_FRAME,), dtype=np.int16)
                padded[: chunk.size] = chunk
                chunk = padded
            self._queued_audio_pts_ms += float(self.FRAME_MS)
            self._queue.append(
                _QueuedAudioFrame(
                    pcm_i16=chunk,
                    turn_id=turn_id,
                    snapshot_id=snapshot_id,
                    end_pts_ms=self._queued_audio_pts_ms,
                )
            )
            pos += self.SAMPLES_PER_FRAME

        end_pts_ms = self._queued_audio_pts_ms
        return start_pts_ms, end_pts_ms

    def flush(self, turn_id: int, reason: str) -> None:
        self._queue.clear()
        # Reset queued cursor back to what was actually transmitted on the wire
        self._queued_audio_pts_ms = self._sent_audio_pts_ms

    def get_sent_pts_ms(self) -> float:
        return self._sent_audio_pts_ms

    def is_playing(self) -> bool:
        return len(self._queue) > 0

    async def recv(self) -> av.AudioFrame:
        if self._start_time is None:
            self._start_time = time.perf_counter()
        else:
            target = self._start_time + (self._pts_samples / float(self.SAMPLE_RATE))
            delay = target - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)

        if self._queue:
            item = self._queue.popleft()
            samples = item.pcm_i16.reshape(1, self.SAMPLES_PER_FRAME)
            self._sent_audio_pts_ms = item.end_pts_ms
        else:
            samples = self._silence_frame

        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = self.SAMPLE_RATE
        frame.pts = self._pts_samples
        frame.time_base = fractions.Fraction(1, self.SAMPLE_RATE)
        self._pts_samples += self.SAMPLES_PER_FRAME
        return frame


class WebRTCSession:
    """Owns one browser PeerConnection + DuplexOrchestrator lifecycle."""

    def __init__(self, session_id: str, config: AppConfig, backend: RWKVBackend) -> None:
        install_aiortc_compat_patches()
        self.session_id = session_id
        self._cfg = config
        self._pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=[]))
        self._out_track = DuplexAudioOutputTrack()
        self._dc: Any = None
        self._inbound_task: asyncio.Task[None] | None = None
        self._closed = False

        vad = create_vad(config.speech, config.duplex.turn_taking)
        asr = create_asr(config.speech)
        tts = create_tts(config.speech)
        audio_frontend = None
        if config.duplex.phase == 2:
            bundle_dir = resolve_bundle_dir(config.duplex.phase2_bundle_dir)
            enc_onnx = bundle_dir / "sensevoice_encoder.onnx"
            fe_npz = bundle_dir / "sensevoice_frontend.npz"
            proj_npz = bundle_dir / "audio_projector.npz"
            if enc_onnx.exists() and fe_npz.exists() and proj_npz.exists():
                audio_frontend = OnnxSenseVoiceAudioFrontend(enc_onnx, fe_npz, proj_npz)
                logger.info(
                    "[%s] Loaded Phase 2 L2 audio frontend from %s (mode=%s, ctc_asr=%s)",
                    self.session_id,
                    bundle_dir,
                    config.duplex.phase2_mode,
                    audio_frontend.has_ctc_asr,
                )
            else:
                logger.warning(
                    "[%s] duplex.phase=2 requested but bundle missing in %s; falling back to Phase 1",
                    self.session_id,
                    bundle_dir,
                )
        self.orchestrator = DuplexOrchestrator(
            config=config,
            backend=backend,
            vad=vad,
            asr=asr,
            tts=tts,
            audio_sink=self._out_track,
            emit_event=self._send_telemetry,
            audio_frontend=audio_frontend,
        )

        self._pc.addTrack(self._out_track)
        self._setup_handlers()

    def _setup_handlers(self) -> None:
        @self._pc.on("datachannel")
        def on_datachannel(channel: Any) -> None:
            self._dc = channel
            logger.info("[%s] DataChannel connected: %s", self.session_id, channel.label)
            self.orchestrator.emit_session_info()

            @channel.on("message")
            def on_message(message: str) -> None:
                asyncio.create_task(self._handle_dc_message(message))

        @self._pc.on("track")
        def on_track(track: MediaStreamTrack) -> None:
            if track.kind == "audio":
                logger.info("[%s] Inbound audio track connected", self.session_id)
                self._inbound_task = asyncio.create_task(self._consume_inbound_audio(track))

        @self._pc.on("connectionstatechange")
        async def on_state_change() -> None:
            logger.info("[%s] WebRTC state: %s", self.session_id, self._pc.connectionState)
            if self._pc.connectionState in ("failed", "closed", "disconnected"):
                await self.close()

    def _send_telemetry(self, event: TelemetryEvent) -> None:
        if self._dc is not None and getattr(self._dc, "readyState", "") == "open":
            try:
                self._dc.send(event.to_json())
            except Exception as exc:
                logger.debug("[%s] DataChannel send error: %s", self.session_id, exc)

    async def _handle_dc_message(self, raw_message: str) -> None:
        try:
            payload = json.loads(raw_message)
            msg_type, data = parse_client_message(payload)
            if msg_type == "playback_ack":
                self.orchestrator.update_client_played_ms(float(data.get("played_ms", 0.0)))
            elif msg_type == "browser_asr":
                await self.orchestrator.handle_browser_asr_transcript(
                    str(data.get("text", "")),
                    bool(data.get("is_final", False)),
                    from_mic_asr=bool(data.get("from_mic", True)),
                )
            elif msg_type == "text_turn":
                await self.orchestrator.handle_browser_asr_transcript(
                    str(data.get("text", "")),
                    is_final=True,
                    from_mic_asr=False,
                )
            elif msg_type == "force_barge_in":
                await self.orchestrator.force_barge_in(data.get("text"))
            elif msg_type == "toggle_pid_gate":
                self.orchestrator.set_pid_gate_enabled(bool(data.get("enabled", True)))
            elif msg_type == "set_nearfield_rms":
                self.orchestrator.set_nearfield_rms_threshold(float(data.get("threshold", 0.018)))
            elif msg_type == "reset_session":
                await self.orchestrator.reset_session()
        except Exception as exc:
            logger.warning("[%s] Error handling DataChannel msg: %s", self.session_id, exc)

    async def _consume_inbound_audio(self, track: MediaStreamTrack) -> None:
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        buf = np.empty((0,), dtype=np.float32)
        chunk_samples = 320  # 20ms @ 16kHz
        try:
            while not self._closed:
                frame = await track.recv()
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
                    buf = np.concatenate([buf, arr])
                while buf.size >= chunk_samples:
                    pcm = buf[:chunk_samples]
                    buf = buf[chunk_samples:]
                    await self.orchestrator.process_audio_frame(pcm, sample_rate=16000)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.info("[%s] Inbound audio track ended: %s", self.session_id, exc)

    async def accept_offer(self, sdp: str, sdp_type: str) -> dict[str, str]:
        await self.orchestrator.initialize()
        offer = RTCSessionDescription(sdp=sdp, type=sdp_type)
        await self._pc.setRemoteDescription(offer)
        answer = await self._pc.createAnswer()
        await self._pc.setLocalDescription(answer)
        return {
            "session_id": self.session_id,
            "sdp": self._pc.localDescription.sdp,
            "type": self._pc.localDescription.type,
        }

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._inbound_task is not None and not self._inbound_task.done():
            self._inbound_task.cancel()
            await asyncio.gather(self._inbound_task, return_exceptions=True)
        await self.orchestrator.close()
        await self._pc.close()
