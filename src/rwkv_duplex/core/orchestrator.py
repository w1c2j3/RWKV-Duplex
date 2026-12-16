"""Full-Duplex Orchestrator uniting RWKV-7, StateRingBuffer, PIDGate, VAD/ASR, and Streaming TTS."""

from __future__ import annotations

import asyncio
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import numpy as np

from rwkv_duplex.config import AppConfig
from rwkv_duplex.core.arbitrator import ArbitrationVerdict, Phase1Arbitrator
from rwkv_duplex.core.fsm import DuplexState, TransitionRecord, TurnTakingFSM
from rwkv_duplex.core.l2_runtime import L2TimeSliceEngine
from rwkv_duplex.core.pid_gate import PIDSilenceGate
from rwkv_duplex.core.rwkv_backend import RWKVBackend
from rwkv_duplex.core.state_ring_buffer import RollbackResult, StateRingBuffer
from rwkv_duplex.perception.asr import NullOrInjectedASR, StreamingASR
from rwkv_duplex.perception.audio_encoder import ContinuousAudioFrontend
from rwkv_duplex.perception.vad import VADBackend
from rwkv_duplex.protocol.events import (
    FlushAudioEvent,
    LatencyMetricsEvent,
    RollbackEvent,
    SessionInfoEvent,
    StateTransitionEvent,
    TelemetryEvent,
    TranscriptEvent,
    VadTelemetryEvent,
)
from rwkv_duplex.protocol.timeslice import ControlToken, Phase1PromptFormatter
from rwkv_duplex.speech.text_chunker import StreamingTextChunker
from rwkv_duplex.speech.tts import TTSBackend


_PUNCT_ONLY_RE = re.compile(r"[\s，。！？、,.!?;；:：…~～·《》“”\"'‘’()（）\[\]【】\-—_]+")


class AudioOutputSink(Protocol):
    def enqueue_audio(
        self, pcm_f32: np.ndarray, sample_rate: int, turn_id: int, snapshot_id: int
    ) -> tuple[float, float]: ...

    def flush(self, turn_id: int, reason: str) -> None: ...

    def get_sent_pts_ms(self) -> float: ...

    def is_playing(self) -> bool: ...


class NullAudioOutputSink:
    """In-memory audio sink for automated tests and headless benchmarks."""

    def __init__(self) -> None:
        self._pts_ms = 0.0
        self._playing = False
        self.enqueued_chunks: list[tuple[int, int, float, float]] = []
        self.flushed_events: list[tuple[int, str]] = []

    def enqueue_audio(
        self, pcm_f32: np.ndarray, sample_rate: int, turn_id: int, snapshot_id: int
    ) -> tuple[float, float]:
        dur_ms = (pcm_f32.size / float(sample_rate)) * 1000.0
        start = self._pts_ms
        end = start + dur_ms
        self._pts_ms = end
        self._playing = True
        self.enqueued_chunks.append((turn_id, snapshot_id, start, end))
        return start, end

    def flush(self, turn_id: int, reason: str) -> None:
        self._playing = False
        self.flushed_events.append((turn_id, reason))

    def get_sent_pts_ms(self) -> float:
        return self._pts_ms

    def is_playing(self) -> bool:
        return self._playing


@dataclass
class _TurnContext:
    turn_id: int
    cancel_event: asyncio.Event
    full_generated_text: str = ""
    committed_spoken_text: str = ""
    started_at_ms: float = 0.0
    first_audio_sent: bool = False
    was_interrupted: bool = False
    tts_queue: asyncio.Queue[tuple[str, int, str] | None] | None = None
    gen_task: asyncio.Task[None] | None = None
    tts_task: asyncio.Task[None] | None = None


class DuplexOrchestrator:
    """Coordinates real-time bidirectional full-duplex interaction over a single RWKV-7 stream."""

    def __init__(
        self,
        config: AppConfig,
        backend: RWKVBackend,
        vad: VADBackend,
        asr: StreamingASR,
        tts: TTSBackend,
        audio_sink: AudioOutputSink,
        emit_event: Callable[[TelemetryEvent], None] | None = None,
        audio_frontend: ContinuousAudioFrontend | None = None,
    ) -> None:
        self._cfg = config
        self._backend = backend
        self._vad = vad
        self._asr = asr
        self._tts = tts
        self._sink = audio_sink
        self._emit = emit_event or (lambda _ev: None)

        # Dedicated 1-thread executor ensures deterministic CUDA context & stream affinity
        self._gpu_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rwkv-gpu")

        self._state = (
            backend.load_state_pth(config.rwkv.initial_state_pth)
            if config.rwkv.initial_state_pth
            else backend.create_state()
        )
        self._shadow_state = backend.create_state()
        self._ring = StateRingBuffer(backend, capacity=config.duplex.ring_buffer_capacity)
        self._pid_gate = PIDSilenceGate(config.duplex.pid_gate, frame_ms=20.0)
        self._arbitrator = Phase1Arbitrator(config.duplex.turn_taking)
        self._formatter = Phase1PromptFormatter()
        self._fsm = TurnTakingFSM(on_transition=self._handle_fsm_transition)

        self._has_system_prefilled = False
        self._pending_interrupted_prefix = False
        self._pending_pre_assistant_continuation = False
        self._turn_counter = 0
        self._active_turn: _TurnContext | None = None

        # Audio / VAD / Arbitration timing state
        self._listening_speech_ms = 0.0
        self._listening_silence_ms = 0.0
        self._arbitrate_speech_ms = 0.0
        self._arbitrate_silence_ms = 0.0
        self._arbitrate_start_wall_ms = 0.0
        self._last_vad_emit_ms = 0.0
        self._listening_total_ms = 0.0

        # Near-field speaker tracking & Browser ASR auto-endpointing (anti-bystander guard)
        self._audio_frames_received = 0
        self._last_nearfield_speech_ms = -1e9
        self._nearfield_silence_ms = 0.0
        self._browser_partial_text = ""
        self._browser_partial_updated_ms = 0.0
        self._browser_listening_started_ms = 0.0
        self._last_auto_committed_text = ""
        self._last_auto_committed_ms = 0.0
        self._last_local_partial_text = ""
        self._last_local_partial_changed_ms = 0.0

        # Client playback clock tracking
        self._client_played_ms: float | None = None
        self._client_played_updated_ms: float = 0.0
        self._has_local_asr = not isinstance(self._asr, NullOrInjectedASR)

        # Phase 2 L2 native full-duplex engine (hybrid or pure_l2 when duplex.phase == 2)
        self._audio_frontend = audio_frontend
        self._l2_engine: L2TimeSliceEngine | None = None
        self._l2_hybrid = False
        self._l2_ctrl_state: Any = None
        self._l2_pcm_buf = np.empty((0,), dtype=np.float32)
        self._l2_utt_pcm = np.empty((0,), dtype=np.float32)
        self._l2_overlap_pcm = np.empty((0,), dtype=np.float32)
        self._l2_overlap_silence_ms = 0.0
        self._l2_overlap_inc_slices = 0
        self._l2_speech_slices = 0
        self._l2_post_silence_slices = 0
        self._l2_partial_counter = 0
        self._l2_chunker = StreamingTextChunker()
        self._l2_turn_text = ""
        self._l2_idle_ignore_streak = 0
        self._l2_user_spoke_in_turn = False
        self._l2_user_speech_ms = 0.0
        self._l2_user_bubble_turn_id: int | None = None
        self._l2_browser_caption = ""
        self._l2_tts_queue: asyncio.Queue[tuple[str, int] | None] | None = None
        self._l2_tts_task: asyncio.Task[None] | None = None
        if config.duplex.phase == 2 and audio_frontend is not None:
            self._l2_engine = L2TimeSliceEngine(
                backend=backend,
                frontend=audio_frontend,
                sampling=config.sampling,
                response_threshold=config.duplex.phase2_response_threshold,
                max_tokens_per_slice=config.duplex.phase2_max_tokens_per_slice,
            )
            self._l2_hybrid = config.duplex.phase2_mode == "hybrid"
            if self._l2_hybrid:
                self._l2_ctrl_state = backend.create_state()

        self._closed = False

    @property
    def fsm_state(self) -> DuplexState:
        return self._fsm.state

    @property
    def ring_buffer(self) -> StateRingBuffer:
        return self._ring

    @property
    def pid_gate(self) -> PIDSilenceGate:
        return self._pid_gate

    @property
    def rwkv_state(self) -> Any:
        return self._state

    async def initialize(self) -> None:
        """Prefill system prompt once into GPU recurrent state and capture initial snapshot."""
        await self._run_gpu(self._prefill_system_sync)
        self.emit_session_info()

    def emit_session_info(self) -> None:
        info = self._backend.info
        has_sv_ctc = bool(getattr(self._audio_frontend, "has_ctc_asr", False))
        asr_label = (
            "SenseVoiceSmall-CTC-ONNX (Local)"
            if (self._l2_hybrid and has_sv_ctc)
            else self._asr.name
        )
        backend_label = (
            f"{self._backend.name} [L2-Hybrid]"
            if self._l2_hybrid
            else (f"{self._backend.name} [L2-Pure]" if self._l2_engine is not None else self._backend.name)
        )
        self._emit(
            SessionInfoEvent(
                backend=backend_label,
                model_name=backend_label,
                vocab_size=info.vocab_size,
                hidden_size=info.hidden_size,
                num_layers=info.num_layers,
                state_bytes_per_slot=self._ring.bytes_per_slot,
                vad_backend=self._vad.name,
                asr_backend=asr_label,
                tts_backend=self._tts.name,
                pid_gate_enabled=self._pid_gate.enabled,
                timeslice_ms=self._cfg.duplex.timeslice_ms,
                nearfield_rms_threshold=self._cfg.duplex.turn_taking.nearfield_rms_threshold,
            )
        )

    def _prefill_system_sync(self) -> None:
        self._backend.reset_state(self._state)
        self._ring.clear()
        sys_text = self._formatter.format_system_prefix(self._cfg.duplex.system_prompt)
        if sys_text:
            ids = self._backend.encode(sys_text)
            self._backend.forward_prefill(
                self._state, ids, chunk_size=self._cfg.rwkv.prefill_chunk_size
            )
            self._has_system_prefilled = True
        else:
            self._has_system_prefilled = False
        self._ring.capture(
            self._state,
            turn_id=0,
            token_count=self._backend.get_elapsed(self._state),
            committed_text="",
            is_turn_start=True,
        )

    async def _run_gpu(self, fn: Callable[..., Any], *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._gpu_executor, fn, *args)

    def _handle_fsm_transition(self, rec: TransitionRecord) -> None:
        self._emit(
            StateTransitionEvent(
                prev_state=rec.prev_state.value,
                new_state=rec.new_state.value,
                reason=rec.reason,
                pid_frozen=self._pid_gate.frozen,
                skipped_silence_frames=self._pid_gate.skipped_silence_frames,
            )
        )

    def update_client_played_ms(self, played_ms: float) -> None:
        self._client_played_ms = float(played_ms)
        self._client_played_updated_ms = time.perf_counter() * 1000.0

    def get_effective_played_ms(self) -> float:
        sent_pts = self._sink.get_sent_pts_ms()
        jitter = float(self._cfg.duplex.turn_taking.playback_jitter_compensation_ms)
        server_est = max(0.0, sent_pts - jitter)
        now = time.perf_counter() * 1000.0
        if (
            self._client_played_ms is not None
            and (now - self._client_played_updated_ms) < 500.0
        ):
            return min(sent_pts, max(0.0, self._client_played_ms))
        return server_est

    def set_pid_gate_enabled(self, enabled: bool) -> None:
        self._pid_gate.enabled = enabled
        self.emit_session_info()

    def set_nearfield_rms_threshold(self, threshold: float) -> None:
        clamped = max(0.0, min(0.25, float(threshold)))
        self._cfg.duplex.turn_taking.nearfield_rms_threshold = clamped
        self.emit_session_info()

    def _clear_browser_partial_state(self) -> None:
        self._browser_partial_text = ""
        self._browser_partial_updated_ms = 0.0
        self._browser_listening_started_ms = 0.0

    def _has_recent_nearfield_speech(self, now_ms: float, window_ms: float = 1500.0) -> bool:
        if self._audio_frames_received == 0:
            return True
        return (now_ms - self._last_nearfield_speech_ms) <= window_ms

    async def reset_session(self) -> None:
        await self._cancel_active_turn("session_reset")
        self._vad.reset()
        self._asr.reset()
        self._pid_gate.reset()
        self._pending_interrupted_prefix = False
        self._pending_pre_assistant_continuation = False
        self._turn_counter = 0
        self._client_played_ms = None
        self._clear_browser_partial_state()
        self._listening_speech_ms = 0.0
        self._listening_silence_ms = 0.0
        self._listening_total_ms = 0.0
        await self._run_gpu(self._prefill_system_sync)
        if self._l2_engine is not None:
            self._l2_pcm_buf = np.empty((0,), dtype=np.float32)
            self._l2_utt_pcm = np.empty((0,), dtype=np.float32)
            self._l2_overlap_pcm = np.empty((0,), dtype=np.float32)
            self._l2_overlap_silence_ms = 0.0
            self._l2_overlap_inc_slices = 0
            self._l2_speech_slices = 0
            self._l2_post_silence_slices = 0
            self._l2_partial_counter = 0
            self._l2_chunker = StreamingTextChunker()
            self._l2_turn_text = ""
            self._l2_idle_ignore_streak = 0
            self._l2_user_spoke_in_turn = False
            self._l2_user_speech_ms = 0.0
            self._l2_user_bubble_turn_id = None
            self._l2_browser_caption = ""
            ctrl_st = self._l2_ctrl_state if self._l2_hybrid else self._state
            await self._run_gpu(lambda: self._l2_engine.reset(ctrl_st))  # type: ignore[union-attr]
        self._fsm.reset()

    # ------------------------------------------------------------------
    # Inbound Real-Time 20ms Audio Frame Processing
    # ------------------------------------------------------------------

    async def process_audio_frame(
        self, pcm_16k_f32: np.ndarray, sample_rate: int = 16000
    ) -> None:
        """Process one incoming 20ms mono float32 frame from WebRTC inbound track."""
        if self._closed or pcm_16k_f32.size == 0:
            return

        frame_ms = (pcm_16k_f32.size / float(sample_rate)) * 1000.0
        self._audio_frames_received += 1
        now = time.perf_counter() * 1000.0
        vad_res = self._vad.process_frame(pcm_16k_f32, sample_rate=sample_rate)

        # Near-field voice gate: reject distant bystander chatter / quiet muttering
        nf_thresh = self._cfg.duplex.turn_taking.nearfield_rms_threshold
        is_nearfield_speech = bool(vad_res.is_speech and vad_res.rms >= nf_thresh)
        if is_nearfield_speech:
            self._last_nearfield_speech_ms = now
            self._nearfield_silence_ms = 0.0
        else:
            self._nearfield_silence_ms += frame_ms

        assistant_speaking = self._fsm.state in (
            DuplexState.SPEAKING,
            DuplexState.ARBITRATING,
        )
        gate_res = self._pid_gate.update(
            pcm_16k_f32, is_nearfield_speech, assistant_speaking=assistant_speaking
        )

        # Throttled VAD/PID telemetry (~5 Hz)
        if now - self._last_vad_emit_ms >= 200.0:
            self._last_vad_emit_ms = now
            self._emit(
                VadTelemetryEvent(
                    is_speech=is_nearfield_speech,
                    prob=round(vad_res.prob, 3),
                    rms=round(vad_res.rms, 4),
                    pid_frozen=gate_res.frozen,
                    silence_ms=round(gate_res.silence_ms, 1),
                    skipped_silence_frames=gate_res.skipped_silence_frames,
                )
            )

        # PID Silence Freeze: do NOT touch RWKV-7 state (S_t = S_{t-1})
        if not gate_res.should_step_rwkv and self._fsm.state == DuplexState.IDLE:
            return

        # Phase 2 Native L2 Time-Slice Loop
        if self._l2_engine is not None:
            if self._l2_hybrid:
                await self._process_phase2_hybrid_audio_frame(
                    pcm_16k_f32=pcm_16k_f32,
                    frame_ms=frame_ms,
                    now_ms=now,
                    vad_prob=vad_res.prob,
                    vad_rms=vad_res.rms,
                    is_nearfield_speech=is_nearfield_speech,
                    pre_roll_pcm=gate_res.pre_roll_pcm if gate_res.just_unfroze else None,
                )
                return

            if is_nearfield_speech:
                self._l2_user_spoke_in_turn = True
            # Never feed empty silence slices while IDLE before user actually speaks
            if (
                self._fsm.state == DuplexState.IDLE
                and not self._l2_user_spoke_in_turn
                and not is_nearfield_speech
            ):
                return
            if gate_res.just_unfroze and gate_res.pre_roll_pcm is not None and gate_res.pre_roll_pcm.size > 0:
                await self._process_phase2_audio_frame(gate_res.pre_roll_pcm)
            await self._process_phase2_audio_frame(pcm_16k_f32)
            return

        # Always detect natural playback completion even without local ASR
        if self._fsm.state == DuplexState.SPEAKING:
            if (
                self._active_turn is not None
                and self._active_turn.gen_task is not None
                and self._active_turn.gen_task.done()
                and self._active_turn.tts_task is not None
                and self._active_turn.tts_task.done()
                and not self._sink.is_playing()
            ):
                self._active_turn = None
                self._fsm.transition(DuplexState.IDLE, "playback_completed")
                return

        # Browser ASR mode (no local streaming Zipformer): run auto-endpointing & stall watchdog
        # so nearby bystander chatter can NEVER trap FSM in LISTENING forever.
        if not self._has_local_asr:
            if self._fsm.state == DuplexState.LISTENING:
                await self._check_browser_listening_endpoint(now)
            return

        # State-dependent audio handling (active when local streaming ASR is loaded)
        if self._fsm.state == DuplexState.IDLE:
            if is_nearfield_speech:
                self._fsm.transition(DuplexState.LISTENING, "vad_speech_onset")
                self._listening_speech_ms = frame_ms
                self._listening_silence_ms = 0.0
                self._listening_total_ms = frame_ms
                self._last_local_partial_text = ""
                self._last_local_partial_changed_ms = now
                self._asr.reset()
                if gate_res.pre_roll_pcm is not None and gate_res.pre_roll_pcm.size > 0:
                    self._asr.accept_waveform(sample_rate, gate_res.pre_roll_pcm)
                self._feed_asr_and_emit(sample_rate, pcm_16k_f32)
            return

        if self._fsm.state == DuplexState.LISTENING:
            partial = self._feed_asr_and_emit(sample_rate, pcm_16k_f32)
            if partial != self._last_local_partial_text:
                self._last_local_partial_text = partial
                self._last_local_partial_changed_ms = now

            self._listening_total_ms += frame_ms
            if is_nearfield_speech:
                self._listening_speech_ms += frame_ms
                self._listening_silence_ms = 0.0
            else:
                self._listening_silence_ms += frame_ms

            tt = self._cfg.duplex.turn_taking
            partial_stalled = (
                now - self._last_local_partial_changed_ms
            ) >= tt.browser_partial_timeout_ms
            hit_max_cap = self._listening_total_ms >= tt.max_listening_ms
            if (
                self._listening_silence_ms >= tt.end_of_turn_silence_ms
                or (partial_stalled and not is_nearfield_speech)
                or hit_max_cap
            ):
                final_text = self._asr.finalize_utterance()
                self._listening_speech_ms = 0.0
                self._listening_silence_ms = 0.0
                self._listening_total_ms = 0.0
                if final_text.strip():
                    await self._trigger_assistant_turn(final_text.strip())
                else:
                    self._fsm.transition(DuplexState.IDLE, "empty_utterance_timeout")
            return

        if self._fsm.state == DuplexState.SPEAKING:
            # Require higher speech probability + near-field volume during playback to reject echo/bystanders
            strong_speech = (
                is_nearfield_speech
                and vad_res.prob >= self._cfg.duplex.turn_taking.barge_in_vad_threshold
            )
            if strong_speech:
                self._arbitrate_speech_ms += frame_ms
                self._arbitrate_silence_ms = 0.0
                if (
                    self._arbitrate_speech_ms
                    >= self._cfg.duplex.turn_taking.barge_in_min_speech_ms
                ):
                    self._arbitrate_start_wall_ms = time.perf_counter() * 1000.0
                    self._fsm.transition(DuplexState.ARBITRATING, "overlap_vad_detected")
                    self._asr.reset()
                    if gate_res.pre_roll_pcm is not None and gate_res.pre_roll_pcm.size > 0:
                        self._asr.accept_waveform(sample_rate, gate_res.pre_roll_pcm)
                    self._asr.accept_waveform(sample_rate, pcm_16k_f32)
            else:
                self._arbitrate_speech_ms = 0.0
            return

        if self._fsm.state == DuplexState.ARBITRATING:
            partial = self._asr.accept_waveform(sample_rate, pcm_16k_f32)
            if is_nearfield_speech:
                self._arbitrate_speech_ms += frame_ms
                self._arbitrate_silence_ms = 0.0
            else:
                self._arbitrate_silence_ms += frame_ms

            res = self._arbitrator.evaluate_overlap(
                speech_duration_ms=self._arbitrate_speech_ms,
                trailing_silence_ms=self._arbitrate_silence_ms,
                partial_asr_text=partial,
            )
            if res.verdict == ArbitrationVerdict.BACKCHANNEL:
                # Ignore backchannel without interrupting TTS or perturbing active RWKV state
                self._emit(
                    TranscriptEvent(
                        role="user",
                        turn_id=self._turn_counter,
                        is_final=True,
                        committed_text=f"[附和已忽略] {partial or '嗯'}",
                    )
                )
                self._reset_arbitration_counters()
                self._asr.reset()
                self._fsm.transition(DuplexState.SPEAKING, f"backchannel:{res.reason}")
            elif res.verdict == ArbitrationVerdict.NOISE:
                self._reset_arbitration_counters()
                self._asr.reset()
                self._fsm.transition(DuplexState.SPEAKING, f"noise_ignored:{res.reason}")
            elif res.verdict == ArbitrationVerdict.BARGE_IN:
                await self._execute_barge_in_rollback(reason=res.reason)
                # Transition into LISTENING carrying the already-captured interrupting speech
                self._listening_speech_ms = self._arbitrate_speech_ms
                self._listening_silence_ms = self._arbitrate_silence_ms
                self._reset_arbitration_counters()
                self._fsm.transition(DuplexState.LISTENING, "barge_in_listening")

    def _feed_asr_and_emit(self, sample_rate: int, pcm_f32: np.ndarray) -> str:
        partial = self._asr.accept_waveform(sample_rate, pcm_f32)
        if partial:
            self._emit(
                TranscriptEvent(
                    role="user",
                    turn_id=self._turn_counter + 1,
                    is_final=False,
                    committed_text=partial,
                )
            )
        return partial

    def _reset_arbitration_counters(self) -> None:
        self._arbitrate_speech_ms = 0.0
        self._arbitrate_silence_ms = 0.0

    # ------------------------------------------------------------------
    # Browser Speech / Direct Text / Simulated Overlap Injection APIs
    # ------------------------------------------------------------------

    async def _check_browser_listening_endpoint(self, now_ms: float) -> None:
        """Auto-commit or exit LISTENING in Browser ASR mode when near-field user stops speaking."""
        tt = self._cfg.duplex.turn_taking
        since_partial_ms = (
            now_ms - self._browser_partial_updated_ms
            if self._browser_partial_updated_ms > 0
            else 0.0
        )
        since_start_ms = (
            now_ms - self._browser_listening_started_ms
            if self._browser_listening_started_ms > 0
            else 0.0
        )

        nearfield_ended = (
            self._nearfield_silence_ms >= tt.browser_endpoint_silence_ms
            and since_partial_ms >= 350.0
        )
        partial_stalled = since_partial_ms >= tt.browser_partial_timeout_ms
        hit_max_cap = since_start_ms >= tt.max_listening_ms

        if not (nearfield_ended or partial_stalled or hit_max_cap):
            return

        pending = self._browser_partial_text.strip()
        self._clear_browser_partial_state()

        if pending and self._has_recent_nearfield_speech(now_ms, window_ms=4000.0):
            self._last_auto_committed_text = pending
            self._last_auto_committed_ms = now_ms
            await self._trigger_assistant_turn(pending)
        else:
            self._fsm.transition(DuplexState.IDLE, "browser_listening_timeout_bystander")

    async def handle_browser_asr_transcript(
        self, text: str, is_final: bool, *, from_mic_asr: bool = False
    ) -> None:
        """Accept live Web Speech API / UI text transcript with near-field bystander filtering."""
        clean = text.strip()
        if not clean:
            return
        # In Phase 2 native/hybrid audio mode, Browser mic ASR is only used as caption/fallback
        # (local SenseVoice CTC takes priority when loaded to avoid duplicate bubbles).
        if self._l2_engine is not None and from_mic_asr:
            if self._l2_hybrid and getattr(self._audio_frontend, "has_ctc_asr", False):
                return
            self._l2_browser_caption = clean
            if self._l2_user_bubble_turn_id is None:
                self._l2_user_bubble_turn_id = self._turn_counter + 1
            self._emit(
                TranscriptEvent(
                    role="user",
                    turn_id=self._l2_user_bubble_turn_id,
                    is_final=is_final,
                    committed_text=clean,
                )
            )
            return
        now = time.perf_counter() * 1000.0

        # Deduplicate delayed Chrome `isFinal=True` that matches a partial we already auto-committed
        if (
            from_mic_asr
            and is_final
            and self._last_auto_committed_text
            and (now - self._last_auto_committed_ms) < 4000.0
            and (
                clean == self._last_auto_committed_text
                or clean.startswith(self._last_auto_committed_text)
                or self._last_auto_committed_text.startswith(clean)
            )
        ):
            self._last_auto_committed_text = ""
            return

        # Near-field gate for microphone-sourced Browser ASR: ignore distant bystander muttering!
        if from_mic_asr and not self._has_recent_nearfield_speech(now, window_ms=1200.0):
            if self._fsm.state == DuplexState.LISTENING and not self._browser_partial_text:
                self._fsm.transition(DuplexState.IDLE, "bystander_murmur_ignored")
            return

        # Once near-field user has paused >= 450ms in LISTENING, freeze partial against bystander words
        if (
            from_mic_asr
            and not is_final
            and self._fsm.state == DuplexState.LISTENING
            and self._audio_frames_received > 0
            and self._nearfield_silence_ms >= 450.0
            and self._browser_partial_text
        ):
            return

        if isinstance(self._asr, NullOrInjectedASR):
            self._asr.inject_partial(clean)

        if self._fsm.state in (DuplexState.SPEAKING, DuplexState.ARBITRATING):
            res = self._arbitrator.evaluate_overlap(
                speech_duration_ms=420.0 if is_final else 220.0,
                trailing_silence_ms=200.0 if is_final else 0.0,
                partial_asr_text=clean,
            )
            if res.verdict == ArbitrationVerdict.BACKCHANNEL:
                self._emit(
                    TranscriptEvent(
                        role="user",
                        turn_id=self._turn_counter,
                        is_final=True,
                        committed_text=f"[附和已忽略] {clean}",
                    )
                )
                return
            if res.verdict == ArbitrationVerdict.BARGE_IN or is_final:
                self._arbitrate_start_wall_ms = now
                self._clear_browser_partial_state()
                await self._execute_barge_in_rollback(reason=f"browser_barge_in:{res.reason}")
                if is_final:
                    await self._trigger_assistant_turn(clean)
                else:
                    self._browser_partial_text = clean
                    self._browser_partial_updated_ms = now
                    self._browser_listening_started_ms = now
                    self._fsm.transition(DuplexState.LISTENING, "browser_barge_in_partial")
                return

        if is_final:
            self._clear_browser_partial_state()
            await self._trigger_assistant_turn(clean)
        else:
            if self._fsm.state == DuplexState.IDLE:
                self._browser_listening_started_ms = now
                self._fsm.transition(DuplexState.LISTENING, "browser_partial")
            if clean != self._browser_partial_text:
                self._browser_partial_text = clean
                self._browser_partial_updated_ms = now
            self._emit(
                TranscriptEvent(
                    role="user",
                    turn_id=self._turn_counter + 1,
                    is_final=False,
                    committed_text=clean,
                )
            )

    async def force_barge_in(self, new_user_text: str | None = None) -> RollbackResult | None:
        """Explicitly trigger Barge-in + State Rollback (used by UI button & tests)."""
        self._arbitrate_start_wall_ms = time.perf_counter() * 1000.0
        rb = await self._execute_barge_in_rollback(reason="manual_barge_in")
        if new_user_text and new_user_text.strip():
            await self._trigger_assistant_turn(new_user_text.strip())
        else:
            self._fsm.transition(DuplexState.IDLE, "manual_barge_in_stopped")
        return rb

    # ------------------------------------------------------------------
    # Cascade Cancel + Playback-PTS State Rollback
    # ------------------------------------------------------------------

    async def _cancel_active_turn(self, reason: str) -> _TurnContext | None:
        turn = self._active_turn
        if turn is None:
            return None
        turn.was_interrupted = True
        turn.cancel_event.set()
        self._sink.flush(turn.turn_id, reason)
        self._emit(FlushAudioEvent(turn_id=turn.turn_id, reason=reason))

        tasks = [t for t in (turn.gen_task, turn.tts_task) if t is not None and not t.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._active_turn = None
        return turn

    async def _execute_barge_in_rollback(self, reason: str) -> RollbackResult | None:
        self._fsm.transition(DuplexState.ROLLING_BACK, reason)
        played_ms = self.get_effective_played_ms()
        turn = await self._cancel_active_turn(reason)

        turn_id = turn.turn_id if turn is not None else self._turn_counter
        full_gen = turn.full_generated_text if turn is not None else ""

        rb: RollbackResult | None = await self._run_gpu(
            lambda: self._ring.rollback_to_pts(
                played_ms=played_ms,
                dst_state=self._state,
                turn_id=turn_id,
                full_generated_text=full_gen,
                restore_sampler_penalties=False,
            )
        )
        if rb is not None:
            self._pending_pre_assistant_continuation = bool(rb.target_meta.is_pre_assistant)
            self._pending_interrupted_prefix = not self._pending_pre_assistant_continuation
            barge_in_ms = (
                (time.perf_counter() * 1000.0 - self._arbitrate_start_wall_ms)
                if self._arbitrate_start_wall_ms > 0
                else rb.restore_dma_ms
            )
            self._emit(
                RollbackEvent(
                    turn_id=turn_id,
                    reason=reason,
                    played_ms=round(played_ms, 1),
                    target_snapshot_id=rb.target_meta.snapshot_id,
                    restore_dma_ms=round(rb.restore_dma_ms, 3),
                    kept_text=rb.kept_text,
                    discarded_text=rb.discarded_text,
                )
            )
            self._emit(
                TranscriptEvent(
                    role="assistant",
                    turn_id=turn_id,
                    is_final=True,
                    committed_text=rb.kept_text,
                    speculative_text="",
                    discarded_text=rb.discarded_text,
                )
            )
            self._emit_latency_metrics(
                turn_id=turn_id,
                barge_in_ms=barge_in_ms,
                ring_restore_ms=rb.restore_dma_ms,
            )
        return rb

    # ------------------------------------------------------------------
    # Assistant Generation & Streaming TTS Pipeline
    # ------------------------------------------------------------------

    async def _trigger_assistant_turn(self, user_text: str) -> None:
        if self._active_turn is not None:
            await self._cancel_active_turn("superseded_by_new_turn")

        self._turn_counter += 1
        turn_id = self._turn_counter
        self._emit(
            TranscriptEvent(
                role="user",
                turn_id=turn_id,
                is_final=True,
                committed_text=user_text,
            )
        )

        interrupted_prev = self._pending_interrupted_prefix
        pre_assistant_cont = self._pending_pre_assistant_continuation
        self._pending_interrupted_prefix = False
        self._pending_pre_assistant_continuation = False

        turn = _TurnContext(
            turn_id=turn_id,
            cancel_event=asyncio.Event(),
            started_at_ms=time.perf_counter() * 1000.0,
            tts_queue=asyncio.Queue(),
        )
        self._active_turn = turn
        self._fsm.transition(DuplexState.SPEAKING, f"assistant_turn_{turn_id}")

        turn.tts_task = asyncio.create_task(self._tts_worker(turn))
        turn.gen_task = asyncio.create_task(
            self._generate_turn(turn, user_text, interrupted_prev, pre_assistant_cont)
        )

    async def _generate_turn(
        self,
        turn: _TurnContext,
        user_text: str,
        interrupted_prev: bool,
        pre_assistant_cont: bool = False,
    ) -> None:
        assert turn.tts_queue is not None
        chunker = StreamingTextChunker()
        sampling = self._cfg.sampling
        stop_set = set(sampling.stop_tokens)

        if pre_assistant_cont:
            user_part = self._formatter.format_user_continuation(user_text)
        elif interrupted_prev:
            user_part = self._formatter.format_user_only(user_text, has_prior_context=True)
        else:
            user_part = self._formatter.format_user_only(
                user_text,
                has_prior_context=(self._has_system_prefilled or turn.turn_id > 1),
            )
        assistant_open = self._formatter.format_assistant_open()

        def _prefill_and_mark_start() -> int:
            self._backend.reset_sampler(self._state)
            # 1. Prefill User text and snapshot BEFORE opening Assistant turn.
            # If interrupted before speaking a single word, rollback lands here so
            # no orphan empty "Assistant: ..." turn pollutes RWKV state!
            user_ids = self._backend.encode(user_part)
            self._backend.forward_prefill(
                self._state, user_ids, chunk_size=self._cfg.rwkv.prefill_chunk_size
            )
            snap = self._ring.capture(
                self._state,
                turn_id=turn.turn_id,
                token_count=self._backend.get_elapsed(self._state),
                committed_text="",
                is_turn_start=True,
                is_pre_assistant=True,
            )
            # 2. Open Assistant turn for generation
            open_ids = self._backend.encode(assistant_open)
            self._backend.forward_prefill(
                self._state, open_ids, chunk_size=self._cfg.rwkv.prefill_chunk_size
            )
            return snap.snapshot_id

        try:
            await self._run_gpu(_prefill_and_mark_start)
            decode_ms_total = 0.0
            gen_tokens = 0
            pending_decode_ids: list[int] = []

            for _ in range(sampling.max_tokens_per_turn):
                if turn.cancel_event.is_set():
                    break

                prev_ends_nl = turn.full_generated_text.endswith("\n")

                def _step_one(after_nl: bool = prev_ends_nl) -> tuple[int, bool, float]:
                    t0 = time.perf_counter()
                    tok = self._backend.sample(self._state, sampling)
                    if tok in stop_set:
                        return tok, True, (time.perf_counter() - t0) * 1000.0
                    # Stop BEFORE mutating GPU state if model starts a new role header after '\n'
                    if after_nl and tok == 24281:  # RWKV World vocab 'User'
                        return tok, True, (time.perf_counter() - t0) * 1000.0
                    self._backend.forward_decode(self._state, tok)
                    return tok, False, (time.perf_counter() - t0) * 1000.0

                tok, should_stop_now, step_ms = await self._run_gpu(_step_one)
                if turn.cancel_event.is_set():
                    break
                if should_stop_now:
                    turn.full_generated_text = turn.full_generated_text.rstrip("\n")
                    chunker.strip_role_markers()
                    break

                gen_tokens += 1
                decode_ms_total += step_ms
                pending_decode_ids.append(tok)
                decoded = self._backend.decode(pending_decode_ids)
                if "\ufffd" in decoded and len(pending_decode_ids) < 6:
                    # Wait for remaining bytes of multi-byte UTF-8 sequence
                    continue
                pending_decode_ids.clear()
                piece = decoded
                turn.full_generated_text += piece

                # Stop only on explicit role-turn markers (never on normal paragraph breaks '\n\n')
                role_stop_hit = False
                for marker in ("\nUser:", "\nAssistant:", "\nSystem:", "\nUser", "\nAssistant"):
                    if marker in turn.full_generated_text:
                        turn.full_generated_text = turn.full_generated_text.split(marker)[0].rstrip("\n")
                        chunker.strip_role_markers()
                        role_stop_hit = True
                        break
                if role_stop_hit:
                    break

                self._emit(
                    TranscriptEvent(
                        role="assistant",
                        turn_id=turn.turn_id,
                        is_final=False,
                        committed_text=turn.committed_spoken_text,
                        speculative_text=turn.full_generated_text[
                            len(turn.committed_spoken_text) :
                        ],
                    )
                )

                clauses = chunker.feed(piece)
                for clause in clauses:
                    if turn.cancel_event.is_set():
                        break
                    committed_snapshot_text = turn.full_generated_text
                    snap = await self._run_gpu(
                        lambda txt=committed_snapshot_text: self._ring.capture(
                            self._state,
                            turn_id=turn.turn_id,
                            token_count=self._backend.get_elapsed(self._state),
                            committed_text=txt,
                        )
                    )
                    await turn.tts_queue.put((clause, snap.snapshot_id, committed_snapshot_text))

            # Flush trailing spoken text
            if not turn.cancel_event.is_set():
                tail = chunker.flush()
                if tail:
                    committed_snapshot_text = turn.full_generated_text
                    snap = await self._run_gpu(
                        lambda txt=committed_snapshot_text: self._ring.capture(
                            self._state,
                            turn_id=turn.turn_id,
                            token_count=self._backend.get_elapsed(self._state),
                            committed_text=txt,
                        )
                    )
                    await turn.tts_queue.put((tail, snap.snapshot_id, committed_snapshot_text))

                if gen_tokens > 0:
                    self._emit_latency_metrics(
                        turn_id=turn.turn_id,
                        rwkv_decode_ms_per_tok=decode_ms_total / gen_tokens,
                    )
        except asyncio.CancelledError:
            raise
        finally:
            await turn.tts_queue.put(None)

    async def _tts_worker(self, turn: _TurnContext) -> None:
        assert turn.tts_queue is not None
        try:
            while True:
                item = await turn.tts_queue.get()
                if item is None or turn.cancel_event.is_set():
                    break
                clause_text, snapshot_id, committed_up_to = item
                first_start_pts: float | None = None
                last_end_pts: float | None = None

                async def _run_synth() -> None:
                    nonlocal first_start_pts, last_end_pts
                    async for chunk in self._tts.synthesize_stream(clause_text):
                        if turn.cancel_event.is_set():
                            break
                        start_pts, end_pts = self._sink.enqueue_audio(
                            chunk.pcm_f32, chunk.sample_rate, turn.turn_id, snapshot_id
                        )
                        if first_start_pts is None:
                            first_start_pts = start_pts
                        last_end_pts = end_pts

                        if not turn.first_audio_sent:
                            turn.first_audio_sent = True
                            ttfa_ms = time.perf_counter() * 1000.0 - turn.started_at_ms
                            self._emit_latency_metrics(turn_id=turn.turn_id, ttfa_ms=ttfa_ms)

                try:
                    await asyncio.wait_for(_run_synth(), timeout=6.0)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    import logging

                    logging.getLogger("rwkv_duplex.tts").warning(
                        "TTS synthesis error/timeout for %r: %s", clause_text, exc
                    )

                if first_start_pts is not None and last_end_pts is not None:
                    self._ring.bind_audio_pts(snapshot_id, first_start_pts, last_end_pts)
                turn.committed_spoken_text = committed_up_to
                self._emit(
                    TranscriptEvent(
                        role="assistant",
                        turn_id=turn.turn_id,
                        is_final=False,
                        committed_text=turn.committed_spoken_text,
                        speculative_text=turn.full_generated_text[
                            len(turn.committed_spoken_text) :
                        ],
                    )
                )

            if not turn.cancel_event.is_set():
                self._emit(
                    TranscriptEvent(
                        role="assistant",
                        turn_id=turn.turn_id,
                        is_final=True,
                        committed_text=turn.full_generated_text,
                    )
                )
                # Wait until outbound track drains so FSM returns to IDLE even when mic is muted
                while not turn.cancel_event.is_set() and self._sink.is_playing():
                    await asyncio.sleep(0.05)
                if not turn.cancel_event.is_set() and self._active_turn is turn:
                    self._active_turn = None
                    self._fsm.transition(DuplexState.IDLE, "playback_completed")
        except asyncio.CancelledError:
            raise

    def _emit_latency_metrics(
        self,
        *,
        turn_id: int,
        ttfa_ms: float | None = None,
        barge_in_ms: float | None = None,
        rwkv_decode_ms_per_tok: float | None = None,
        ring_restore_ms: float | None = None,
    ) -> None:
        st = self._ring.stats()
        vram = self._backend.vram_info_mb()
        self._emit(
            LatencyMetricsEvent(
                turn_id=turn_id,
                ttfa_ms=round(ttfa_ms, 1) if ttfa_ms is not None else None,
                barge_in_ms=round(barge_in_ms, 1) if barge_in_ms is not None else None,
                rwkv_decode_ms_per_tok=(
                    round(rwkv_decode_ms_per_tok, 2)
                    if rwkv_decode_ms_per_tok is not None
                    else None
                ),
                ring_capture_ms=st["last_capture_ms"],
                ring_restore_ms=(
                    round(ring_restore_ms, 3)
                    if ring_restore_ms is not None
                    else st["last_restore_ms"]
                ),
                ring_used_slots=st["used_slots"],
                ring_capacity=st["capacity"],
                vram_used_mb=round(vram[0], 1) if vram else None,
                vram_total_mb=round(vram[1], 1) if vram else None,
            )
        )

    # ------------------------------------------------------------------
    # Phase 2 Native L2 360ms Time-Slice Streaming Path
    # ------------------------------------------------------------------

    async def _ensure_l2_tts_worker(self) -> asyncio.Queue[tuple[str, int] | None]:
        if self._l2_tts_queue is None or (self._l2_tts_task is not None and self._l2_tts_task.done()):
            self._l2_tts_queue = asyncio.Queue()
            self._l2_tts_task = asyncio.create_task(self._l2_tts_worker(self._l2_tts_queue))
        return self._l2_tts_queue

    async def _l2_tts_worker(self, queue: asyncio.Queue[tuple[str, int] | None]) -> None:
        try:
            while not self._closed:
                item = await queue.get()
                if item is None:
                    break
                clause, turn_id = item
                if turn_id != self._turn_counter:
                    continue
                try:
                    async for chunk in self._tts.synthesize_stream(clause):
                        if turn_id != self._turn_counter or self._closed:
                            break
                        self._sink.enqueue_audio(chunk.pcm_f32, chunk.sample_rate, turn_id, 0)
                except Exception:
                    continue
        except asyncio.CancelledError:
            raise

    async def _transcribe_l2_pcm(self, pcm_16k_f32: np.ndarray) -> str:
        """Run local zero-PyTorch SenseVoiceSmall CTC ASR (or browser caption fallback)."""
        fe = self._audio_frontend
        if fe is not None and getattr(fe, "has_ctc_asr", False):
            lang = self._cfg.duplex.phase2_asr_language
            pcm_copy = pcm_16k_f32.copy()
            return await asyncio.to_thread(
                lambda: fe.transcribe_pcm(pcm_copy, language=lang, use_itn=True)  # type: ignore[attr-defined]
            )
        return self._l2_browser_caption.strip()

    async def _process_phase2_hybrid_audio_frame(
        self,
        *,
        pcm_16k_f32: np.ndarray,
        frame_ms: float,
        now_ms: float,
        vad_prob: float,
        vad_rms: float,
        is_nearfield_speech: bool,
        pre_roll_pcm: np.ndarray | None,
    ) -> None:
        """Hybrid L2 loop: native L2 360ms control brain + local SenseVoice CTC + 2.9B dialogue."""
        assert self._l2_engine is not None and self._l2_ctrl_state is not None
        tt = self._cfg.duplex.turn_taking
        slice_samples = int(round(16000 * self._cfg.duplex.timeslice_ms / 1000.0))  # 5760
        max_utt_samples = int(round(16000 * max(12.0, tt.max_listening_ms / 1000.0)))

        # 1. IDLE: remain silent until near-field user speech actually begins
        if self._fsm.state == DuplexState.IDLE:
            if not is_nearfield_speech:
                return
            self._l2_user_spoke_in_turn = True
            self._l2_speech_slices = 0
            self._l2_post_silence_slices = 0
            self._l2_partial_counter = 0
            self._l2_browser_caption = ""
            self._l2_pcm_buf = (
                np.concatenate([pre_roll_pcm, pcm_16k_f32])
                if (pre_roll_pcm is not None and pre_roll_pcm.size > 0)
                else pcm_16k_f32.copy()
            )
            self._l2_utt_pcm = self._l2_pcm_buf.copy()
            self._fsm.transition(DuplexState.LISTENING, "l2_user_speech")
            return

        # 2. LISTENING: stream 360ms slices through native L2 control brain + live SenseVoice CTC
        if self._fsm.state == DuplexState.LISTENING:
            self._l2_pcm_buf = np.concatenate([self._l2_pcm_buf, pcm_16k_f32])
            if self._l2_utt_pcm.size < max_utt_samples:
                self._l2_utt_pcm = np.concatenate([self._l2_utt_pcm, pcm_16k_f32])

            while self._l2_pcm_buf.size >= slice_samples:
                chunk = self._l2_pcm_buf[:slice_samples]
                self._l2_pcm_buf = self._l2_pcm_buf[slice_samples:]
                dec = await self._run_gpu(
                    lambda c=chunk: self._l2_engine.step_control_only(  # type: ignore[union-attr]
                        self._l2_ctrl_state,
                        c,
                        assistant_speaking=False,
                        allow_new_response=self._l2_user_spoke_in_turn,
                    )
                )

                if dec.control_token == ControlToken.INCOMPLETE or is_nearfield_speech:
                    self._l2_speech_slices += 1
                    self._l2_post_silence_slices = 0
                    self._l2_partial_counter += 1
                    if self._l2_partial_counter % 2 == 0 and self._l2_utt_pcm.size >= 4800:
                        partial = await self._transcribe_l2_pcm(self._l2_utt_pcm)
                        if partial and _PUNCT_ONLY_RE.sub("", partial):
                            self._emit(
                                TranscriptEvent(
                                    role="user",
                                    turn_id=self._turn_counter + 1,
                                    is_final=False,
                                    committed_text=partial,
                                )
                            )
                    continue

                self._l2_post_silence_slices += 1
                l2_eot = (
                    dec.control_token == ControlToken.RESPONSE
                    and self._nearfield_silence_ms >= 220.0
                )
                silence_eot = (
                    self._l2_post_silence_slices >= 2
                    and self._nearfield_silence_ms >= tt.end_of_turn_silence_ms
                )
                hit_cap = self._l2_utt_pcm.size >= max_utt_samples

                if l2_eot or silence_eot or hit_cap:
                    utt_pcm = self._l2_utt_pcm
                    self._l2_utt_pcm = np.empty((0,), dtype=np.float32)
                    self._l2_pcm_buf = np.empty((0,), dtype=np.float32)
                    self._l2_user_spoke_in_turn = False
                    self._l2_speech_slices = 0
                    self._l2_post_silence_slices = 0
                    self._l2_partial_counter = 0

                    transcript = await self._transcribe_l2_pcm(utt_pcm)
                    self._l2_browser_caption = ""
                    await self._run_gpu(lambda: self._l2_engine.reset(self._l2_ctrl_state))  # type: ignore[union-attr]

                    if not transcript or not _PUNCT_ONLY_RE.sub("", transcript):
                        self._fsm.transition(DuplexState.IDLE, "l2_empty_utterance")
                    else:
                        await self._trigger_assistant_turn(transcript)
                    break
            return

        # 3. SPEAKING: native L2 barge-in & backchannel monitoring while 2.9B speaks
        if self._fsm.state == DuplexState.SPEAKING:
            is_barge_voice = bool(
                vad_prob >= tt.barge_in_vad_threshold and vad_rms >= tt.nearfield_rms_threshold
            )
            if not is_barge_voice and self._l2_overlap_pcm.size == 0:
                return

            if self._l2_overlap_pcm.size == 0:
                self._arbitrate_start_wall_ms = now_ms
                self._l2_overlap_silence_ms = 0.0
                self._l2_overlap_inc_slices = 0
                seed = (
                    np.concatenate([pre_roll_pcm, pcm_16k_f32])
                    if (pre_roll_pcm is not None and pre_roll_pcm.size > 0)
                    else pcm_16k_f32.copy()
                )
                self._l2_overlap_pcm = seed
                self._l2_pcm_buf = seed.copy()
            else:
                self._l2_overlap_pcm = np.concatenate([self._l2_overlap_pcm, pcm_16k_f32])
                self._l2_pcm_buf = np.concatenate([self._l2_pcm_buf, pcm_16k_f32])
                if is_barge_voice:
                    self._l2_overlap_silence_ms = 0.0
                else:
                    self._l2_overlap_silence_ms += frame_ms
                    if self._l2_overlap_silence_ms >= 480.0 and self._l2_overlap_inc_slices == 0:
                        self._l2_overlap_pcm = np.empty((0,), dtype=np.float32)
                        self._l2_pcm_buf = np.empty((0,), dtype=np.float32)
                        return

            while self._l2_pcm_buf.size >= slice_samples:
                chunk = self._l2_pcm_buf[:slice_samples]
                self._l2_pcm_buf = self._l2_pcm_buf[slice_samples:]
                dec = await self._run_gpu(
                    lambda c=chunk: self._l2_engine.step_control_only(  # type: ignore[union-attr]
                        self._l2_ctrl_state,
                        c,
                        assistant_speaking=True,
                    )
                )

                if dec.control_token == ControlToken.INCOMPLETE:
                    self._l2_overlap_inc_slices += 1
                    overlap_text = await self._transcribe_l2_pcm(self._l2_overlap_pcm)
                    clean_overlap = _PUNCT_ONLY_RE.sub("", overlap_text)
                    res = self._arbitrator.evaluate_overlap(
                        speech_duration_ms=self._l2_overlap_pcm.size / 16.0,
                        trailing_silence_ms=self._l2_overlap_silence_ms,
                        partial_asr_text=overlap_text,
                    )
                    if res.verdict == ArbitrationVerdict.BACKCHANNEL and self._l2_overlap_inc_slices < 2:
                        if clean_overlap:
                            self._emit(
                                TranscriptEvent(
                                    role="user",
                                    turn_id=self._turn_counter,
                                    is_final=True,
                                    committed_text=f"[附和已忽略] {overlap_text}",
                                )
                            )
                        self._l2_overlap_pcm = np.empty((0,), dtype=np.float32)
                        self._l2_pcm_buf = np.empty((0,), dtype=np.float32)
                        self._l2_overlap_inc_slices = 0
                        break

                    if res.verdict == ArbitrationVerdict.BARGE_IN or (
                        self._l2_overlap_inc_slices >= 2 and len(clean_overlap) >= 2
                    ):
                        carried_pcm = self._l2_overlap_pcm
                        self._l2_overlap_pcm = np.empty((0,), dtype=np.float32)
                        self._l2_pcm_buf = np.empty((0,), dtype=np.float32)
                        self._l2_overlap_inc_slices = 0
                        await self._execute_barge_in_rollback(reason=f"l2_barge_in:{res.reason}")
                        self._l2_utt_pcm = carried_pcm
                        self._l2_user_spoke_in_turn = True
                        self._l2_speech_slices = 1
                        self._l2_post_silence_slices = 0
                        self._l2_partial_counter = 0
                        if clean_overlap:
                            self._emit(
                                TranscriptEvent(
                                    role="user",
                                    turn_id=self._turn_counter + 1,
                                    is_final=False,
                                    committed_text=overlap_text,
                                )
                            )
                        self._fsm.transition(DuplexState.LISTENING, "l2_barge_in_listening")
                        break
                elif self._l2_overlap_silence_ms >= 360.0:
                    # Brief noise or ignored backchannel finished without interrupting
                    self._l2_overlap_pcm = np.empty((0,), dtype=np.float32)
                    self._l2_pcm_buf = np.empty((0,), dtype=np.float32)
                    self._l2_overlap_inc_slices = 0
                    break

    async def _process_phase2_audio_frame(self, pcm_16k_f32: np.ndarray) -> None:
        assert self._l2_engine is not None
        self._l2_pcm_buf = np.concatenate([self._l2_pcm_buf, pcm_16k_f32])
        slice_samples = int(round(16000 * self._cfg.duplex.timeslice_ms / 1000.0))  # 5760
        while self._l2_pcm_buf.size >= slice_samples:
            chunk = self._l2_pcm_buf[:slice_samples]
            self._l2_pcm_buf = self._l2_pcm_buf[slice_samples:]
            allow_resp = self._l2_user_spoke_in_turn
            dec = await self._run_gpu(
                lambda c=chunk, ar=allow_resp: self._l2_engine.step_timeslice(  # type: ignore[union-attr]
                    self._state, c, allow_new_response=ar
                )
            )

            if dec.interrupted:
                self._sink.flush(self._turn_counter, "l2_native_interrupted")
                self._emit(FlushAudioEvent(turn_id=self._turn_counter, reason="l2_native_interrupted"))
                self._l2_chunker = StreamingTextChunker()
                self._l2_turn_text = ""
                self._l2_idle_ignore_streak = 0
                self._l2_user_spoke_in_turn = True
                self._l2_user_speech_ms = float(self._cfg.duplex.timeslice_ms)
                self._l2_user_bubble_turn_id = self._turn_counter + 1
                self._l2_browser_caption = ""
                self._emit(
                    TranscriptEvent(
                        role="user",
                        turn_id=self._l2_user_bubble_turn_id,
                        is_final=False,
                        committed_text="[L2 语音打断中...]",
                    )
                )
                if self._fsm.state != DuplexState.LISTENING:
                    self._fsm.transition(DuplexState.LISTENING, "l2_interrupted")
                continue

            if dec.control_token == ControlToken.INCOMPLETE:
                self._l2_idle_ignore_streak = 0
                self._l2_user_spoke_in_turn = True
                self._l2_user_speech_ms += float(self._cfg.duplex.timeslice_ms)
                if self._l2_user_bubble_turn_id is None:
                    self._l2_user_bubble_turn_id = self._turn_counter + 1
                    self._l2_browser_caption = ""
                caption = (
                    self._l2_browser_caption
                    if self._l2_browser_caption
                    else f"[L2 语音直通输入 · {self._l2_user_speech_ms / 1000.0:.1f}s]"
                )
                self._emit(
                    TranscriptEvent(
                        role="user",
                        turn_id=self._l2_user_bubble_turn_id,
                        is_final=False,
                        committed_text=caption,
                    )
                )
                if self._fsm.state == DuplexState.IDLE:
                    self._fsm.transition(DuplexState.LISTENING, "l2_user_speech")
            elif dec.control_token == ControlToken.IGNORE and not self._l2_engine.assistant_speaking:
                self._l2_idle_ignore_streak += 1
                if self._fsm.state == DuplexState.LISTENING and self._l2_idle_ignore_streak >= 3:
                    self._l2_idle_ignore_streak = 0
                    self._l2_user_spoke_in_turn = False
                    if self._l2_user_bubble_turn_id is not None:
                        final_cap = (
                            self._l2_browser_caption
                            if self._l2_browser_caption
                            else f"[L2 语音输入 · {self._l2_user_speech_ms / 1000.0:.1f}s]"
                        )
                        self._emit(
                            TranscriptEvent(
                                role="user",
                                turn_id=self._l2_user_bubble_turn_id,
                                is_final=True,
                                committed_text=final_cap,
                            )
                        )
                    self._l2_user_speech_ms = 0.0
                    self._l2_user_bubble_turn_id = None
                    self._l2_browser_caption = ""
                    self._fsm.transition(DuplexState.IDLE, "l2_silence_idle")
            else:
                self._l2_idle_ignore_streak = 0

            if dec.emitted_text:
                if not self._l2_turn_text:
                    self._turn_counter += 1
                    if self._l2_user_bubble_turn_id is not None:
                        final_cap = (
                            self._l2_browser_caption
                            if self._l2_browser_caption
                            else f"[L2 语音输入 · {self._l2_user_speech_ms / 1000.0:.1f}s]"
                        )
                        self._emit(
                            TranscriptEvent(
                                role="user",
                                turn_id=self._l2_user_bubble_turn_id,
                                is_final=True,
                                committed_text=final_cap,
                            )
                        )
                        self._l2_user_bubble_turn_id = None
                        self._l2_user_speech_ms = 0.0
                        self._l2_browser_caption = ""
                    self._l2_chunker = StreamingTextChunker()
                    if self._fsm.state != DuplexState.SPEAKING:
                        self._fsm.transition(DuplexState.SPEAKING, f"l2_response_{self._turn_counter}")
                self._l2_turn_text += dec.emitted_text
                self._emit(
                    TranscriptEvent(
                        role="assistant",
                        turn_id=self._turn_counter,
                        is_final=dec.turn_ended,
                        committed_text=self._l2_turn_text,
                    )
                )
                self._emit_latency_metrics(
                    turn_id=self._turn_counter,
                    rwkv_decode_ms_per_tok=dec.rwkv_step_ms / max(1, len(dec.emitted_token_ids)),
                )
                q = await self._ensure_l2_tts_worker()
                for clause in self._l2_chunker.feed(dec.emitted_text):
                    await q.put((clause, self._turn_counter))

            if dec.turn_ended:
                tail = self._l2_chunker.flush()
                if tail:
                    q = await self._ensure_l2_tts_worker()
                    await q.put((tail, self._turn_counter))
                self._l2_turn_text = ""
                self._l2_idle_ignore_streak = 0
                self._l2_user_spoke_in_turn = False
                self._l2_pcm_buf = np.empty((0,), dtype=np.float32)
                if self._fsm.state != DuplexState.IDLE:
                    self._fsm.transition(DuplexState.IDLE, "l2_eot")
                break

    async def close(self) -> None:
        self._closed = True
        if self._l2_tts_queue is not None:
            await self._l2_tts_queue.put(None)
        if self._l2_tts_task is not None and not self._l2_tts_task.done():
            self._l2_tts_task.cancel()
            await asyncio.gather(self._l2_tts_task, return_exceptions=True)
        await self._cancel_active_turn("session_closed")
        await self._run_gpu(self._cleanup_gpu_sync)
        self._gpu_executor.shutdown(wait=True)

    def _cleanup_gpu_sync(self) -> None:
        self._ring.close()
        self._backend.destroy_state(self._state)
        self._backend.destroy_state(self._shadow_state)
        if self._l2_ctrl_state is not None:
            self._backend.destroy_state(self._l2_ctrl_state)
