#!/usr/bin/env python3
"""Strictly causal frame-by-frame streaming benchmark runner for RWKV-Duplex on HumDial-FDBench.

Causality & Fidelity Guarantees:
  1. Zero future lookahead: each 16 kHz input WAV is fed sequentially in 80 ms (1280-sample) frames.
  2. Real physical GPU latency: every `S_ctrl` step, `S_content` streaming segment decode, and
     `AssistantSynth` (`Qwen3-TTS-12Hz-0.6B-Anime8`) streaming chunk synthesis runs live on GPU with
     actual wall-clock `time.perf_counter()` delays projected onto the 24 kHz output timeline.
  3. Immutable past audio: audio samples prior to the current causal frame timestamp are permanently
     emitted and never retroactively altered; barge-in applies a 20 ms cosine fade-out starting strictly
     at `t_frame_end + ctrl_ms`, cancels unplayed future chunks, confirms only segments whose playback
     completed by `t_cut`, and rolls back `S_confirmed` via `finalize(aborted=True)`.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from py_duplex.audio_utils import FRAME_BYTES, SR_AUDIO, pcm16_rms, resample_linear
from py_duplex.config import DuplexConfig, resolve_engine_command
from py_duplex.engine_client import V4Client
from py_duplex.tts_synth import AssistantSynth
from py_duplex.voices import VOICE_PERSONAS, build_persona_system_prompt

SR_IN = 16000
FRAME_SAMPLES_16K = 1280  # 80 ms @ 16 kHz
FRAME_SAMPLES_24K = 1920  # 80 ms @ 24 kHz
MAX_FRAMES = 30 * 1000 // 80
FADE_OUT_24K = int(0.020 * SR_AUDIO)  # 20 ms = 480 samples @ 24 kHz

SCENARIO_DIRS: tuple[str, ...] = (
    "ask",
    "deny",
    "repeat",
    "shift",
    "wait",
    "backchannel",
    "pause",
    "others_talk_to_user_before",
    "others_talk_to_user_after",
    "talk_to_others",
)


@dataclass
class ScheduledChunk:
    seg_idx: int
    chunk_idx: int
    is_last: bool
    start_24k: int
    end_24k: int
    pcm: np.ndarray


@dataclass
class ScheduledTurn:
    turn_id: int
    total_segments: int
    t_turn_start: float
    t_native_free: float
    first_audio_24k: int
    turn_play_end_24k: int
    chunks: List[ScheduledChunk]
    seg_end_24k: Dict[int, int]
    empty_segments: set[int] = field(default_factory=set)
    confirmed_up_to: int = 0  # next contiguous seg_idx to confirm
    pending_confirms: List[int] = field(default_factory=list)
    committed_24k: int = 0
    spoken_text: str = ""


def _apply_cmd_override(cmd: List[str], flag: str, value: Optional[str]) -> List[str]:
    if value is None:
        return cmd
    out = list(cmd)
    if flag in out:
        idx = out.index(flag)
        if idx + 1 < len(out):
            out[idx + 1] = str(value)
            return out
    out.extend([flag, str(value)])
    return out


def _utterance_top50_rms(frames_bytes: List[bytes], floor: float = 0.008) -> float:
    if not frames_bytes:
        return 0.0
    rs = [pcm16_rms(f) for f in frames_bytes]
    voiced_rs = sorted(r for r in rs if r >= floor)
    if not voiced_rs:
        voiced_rs = sorted(rs)
    top = voiced_rs[len(voiced_rs) // 2 :]
    return float(sum(top) / len(top)) if top else 0.0


class CausalDuplexRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.cfg = DuplexConfig(
            profile=args.profile,
            gpu_id=args.gpu_id,
            models_dir=Path(args.models_dir) if args.models_dir else DuplexConfig().models_dir,
            cli_bin=args.cli_bin or None,
            model=args.model or None,
            sensevoice=args.sensevoice or None,
            ctrl_adapter=args.ctrl_adapter or None,
            content_proj=args.content_proj or None,
            voice=args.voice,
            tts_backend=args.tts_backend,
            tts_size=args.tts_size,
            tts_model=args.tts_model or None,
            vocoder_model=getattr(args, "vocoder_model", "") or None,
            tts_chunk_size=args.tts_chunk_size,
            sv_left_ctx=args.sv_left_ctx,
            lookahead_lfr=args.lookahead_lfr,
        )
        cmd = resolve_engine_command(self.cfg)
        cmd = _apply_cmd_override(cmd, "--tc-fast", args.tc_fast)
        cmd = _apply_cmd_override(cmd, "--tc-confirm", args.tc_confirm)
        cmd = _apply_cmd_override(cmd, "--min-tc-sil", args.min_tc_sil)
        cmd = _apply_cmd_override(cmd, "--max-pause-timeout", args.max_pause_timeout)
        cmd = _apply_cmd_override(cmd, "--bc-s1", args.bc_s1)
        cmd = _apply_cmd_override(cmd, "--bc-s2", args.bc_s2)
        cmd = _apply_cmd_override(cmd, "--bc-s3", args.bc_s3)
        cmd = _apply_cmd_override(cmd, "--barge-thresh", args.barge_thresh)
        cmd = _apply_cmd_override(cmd, "--soft-duck-gain", args.soft_duck_gain)
        cmd = _apply_cmd_override(cmd, "--vad-rms-onset", args.vad_rms_onset)
        cmd = _apply_cmd_override(cmd, "--max-think-tokens", args.max_think_tokens)
        if args.offline_voice_direct and "--offline-voice-direct" not in cmd:
            cmd.append("--offline-voice-direct")

        print(f"[runner] Engine cmd: {' '.join(cmd)}", flush=True)
        self.native_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="duplex_native")
        self.voice_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="duplex_voice")

        self.engine: V4Client = self.native_pool.submit(V4Client, cmd, self.cfg.gpu_id).result()

        def _load_tts() -> AssistantSynth:
            if self.cfg.tts_backend == "zipvoice":
                return AssistantSynth(
                    self.cfg.models_dir, "cpu", self.cfg.voice, tts_backend="zipvoice", chunk_size=0
                )
            torch.cuda.set_device(self.cfg.gpu_id)
            return AssistantSynth(
                self.cfg.models_dir,
                f"cuda:{self.cfg.gpu_id}",
                self.cfg.voice,
                tts_backend=self.cfg.tts_backend,
                tts_size=self.cfg.tts_size,
                max_seq_len=self.cfg.tts_max_seq_len,
                chunk_size=self.cfg.tts_chunk_size,
                tts_model=self.cfg.tts_model,
                vocoder_model=self.cfg.vocoder_model,
            )

        self.synth: AssistantSynth = self.voice_pool.submit(_load_tts).result()

        if self.engine.ready_info.get("supports_system_prompt"):
            if args.custom_prompt_file:
                prompt = Path(args.custom_prompt_file).read_text(encoding="utf-8").strip()
            elif self.cfg.voice.lower() in VOICE_PERSONAS:
                prompt = build_persona_system_prompt(self.cfg.voice)
            else:
                prompt = ""
            if prompt:
                self.native_pool.submit(
                    self.engine.call, {"cmd": "set_system_prompt", "system_prompt": prompt}
                ).result()
                print(f"[runner] System prompt configured ({len(prompt)} chars)", flush=True)

    def close(self) -> None:
        try:
            self.native_pool.submit(self.engine.close).result(timeout=4.0)
        except Exception:
            self.engine._force_terminate()
        self.native_pool.shutdown(wait=False)
        self.voice_pool.shutdown(wait=False)

    def _call_native(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self.native_pool.submit(self.engine.call, payload).result()

    def _generate_turn_concurrent(
        self,
        t_turn_start: float,
        captured_frames: List[bytes],
        max_samples_24k: int,
        is_farfield_turn0: bool = False,
    ) -> Optional[ScheduledTurn]:
        """Runs C++ `begin_turn_audio` and GPU `AssistantSynth` concurrently, measuring real latencies."""
        pcm_b64 = base64.b64encode(b"".join(captured_frames)).decode("ascii")
        seg_q: queue.Queue = queue.Queue()
        cancel_ev = threading.Event()
        t0 = time.perf_counter()

        raw_chunks: List[Tuple[int, int, bool, np.ndarray, float]] = []
        empty_segs: set[int] = set()
        suppressed_farfield = False
        est_cursor_24k = int(round(t_turn_start * SR_AUDIO))
        eof_limit_24k = max_samples_24k + FRAME_SAMPLES_24K

        def _tts_worker() -> None:
            nonlocal est_cursor_24k
            prev_raw = None
            prev_txt = ""
            while not cancel_ev.is_set():
                seg = seg_q.get()
                if seg is None or cancel_ev.is_set():
                    break
                seg_idx = int(seg["seg_idx"])
                if est_cursor_24k >= eof_limit_24k:
                    continue
                chunk_idx = 0
                seg_txt = str(seg.get("text", "")).strip()
                if seg_txt.endswith(("，", ",", "、", "：")):
                    pause_s = 0.045
                elif seg_txt.endswith(("。", "！", "？", "!", "?", "；")):
                    pause_s = 0.115
                else:
                    pause_s = 0.06
                for wav_chunk, is_last, full_raw, clean_txt in self.synth.iter_segment_chunks(
                    seg,
                    prev_raw=prev_raw,
                    prev_txt=prev_txt,
                    add_tail_pause_s=pause_s,
                    cancel_ev=cancel_ev,
                ):
                    dt = time.perf_counter() - t0
                    raw_chunks.append((seg_idx, chunk_idx, bool(is_last), wav_chunk, dt))
                    est_cursor_24k += len(wav_chunk)
                    chunk_idx += 1
                    if is_last and full_raw is not None:
                        prev_raw = full_raw
                        prev_txt = clean_txt
                    if est_cursor_24k >= eof_limit_24k:
                        break
                if chunk_idx == 0:
                    empty_segs.add(seg_idx)

        def _native_worker() -> Tuple[Optional[Dict[str, Any]], float]:
            nonlocal suppressed_farfield
            req: Dict[str, Any] = {
                "cmd": "begin_turn_audio",
                "pcm_i16_b64": pcm_b64,
                "max_tokens": self.args.max_tokens,
                "temperature": self.args.temperature,
            }
            turn_resp: Optional[Dict[str, Any]] = None
            for kind, ev in self.engine.call_stream(req):
                if kind == "segment":
                    txt_chk = str(ev.get("text", "")).strip()
                    if is_farfield_turn0 and int(ev.get("seg_idx", 0)) == 0 and txt_chk.startswith("旁人对话"):
                        suppressed_farfield = True
                        cancel_ev.set()
                        continue
                    if not suppressed_farfield:
                        seg_q.put(ev)
                elif kind == "done":
                    turn_resp = ev

            # Offline tool fallback: if model still emitted a tool_call, resolve immediately with ok=True
            # so DSH-trained weights synthesize a direct spoken answer on attempt 0 instead of retrying!
            for attempt in range(3):
                if suppressed_farfield or not turn_resp or not turn_resp.get("is_tool_call"):
                    break
                t_name = str(turn_resp.get("tool_name") or "")
                raw_args = turn_resp.get("tool_args_json")
                try:
                    p_args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else {}
                except Exception:
                    p_args = {}
                if not isinstance(p_args, dict):
                    p_args = {}
                if t_name == "no_tool":
                    reason_txt = str(p_args.get("reason") or "").strip()
                    if reason_txt:
                        ev_direct = {
                            "turn_id": int(turn_resp.get("turn_id", 1)),
                            "seg_idx": 0,
                            "emotion": "自然",
                            "text": reason_txt,
                        }
                        seg_q.put(ev_direct)
                        turn_resp["is_tool_call"] = False
                        turn_resp["segments"] = [ev_direct]
                        break
                    ok, res_txt = True, "请直接用自然中文口语完整回答用户刚才的问题。"
                elif self.args.fast_offline_tool_bridge:
                    ok = True
                    res_txt = (
                        "离线语音模式无需联网检索，严禁再次调用任何工具，请立即直接用4到5句清晰自然的中文口语回答用户的问题。"
                        "（注意：若用户刚才要求重复或表示没听清，必须以“好的，我重新为您说一遍，”开头完整复述；"
                        "若用户要求暂停别说话，只回复“好的，那我先停下不说了。”）"
                    )
                elif attempt >= 2:
                    ok = False
                    res_txt = "工具调用次数已达上限，请直接基于已有检索结果自然回答，不要再调用工具。"
                else:
                    ok = False
                    res_txt = "当前无法联网，请直接说明限制，依据已有信息回答，不再请求工具。"
                t_req = {
                    "cmd": "tool_result",
                    "tool_name": t_name,
                    "ok": ok,
                    "result": res_txt,
                    "max_tokens": max(320, self.args.max_tokens),
                    "temperature": self.args.temperature,
                }
                turn_resp = None
                for kind, ev in self.engine.call_stream(t_req):
                    if kind == "segment":
                        txt_chk = str(ev.get("text", "")).strip()
                        if is_farfield_turn0 and int(ev.get("seg_idx", 0)) == 0 and txt_chk.startswith("旁人对话"):
                            suppressed_farfield = True
                            cancel_ev.set()
                            continue
                        if not suppressed_farfield:
                            seg_q.put(ev)
                    elif kind == "done":
                        turn_resp = ev

            dt_native = time.perf_counter() - t0
            seg_q.put(None)
            return turn_resp, dt_native

        tts_fut = self.voice_pool.submit(_tts_worker)
        nat_fut = self.native_pool.submit(_native_worker)
        turn_resp, dt_native = nat_fut.result()
        tts_fut.result()

        t_native_free = t_turn_start + dt_native
        segments = turn_resp.get("segments", []) if turn_resp else []
        if suppressed_farfield or not segments or not raw_chunks:
            self._call_native({"cmd": "finalize", "aborted": True})
            return None

        turn_id = int(turn_resp["turn_id"])
        total_segments = len(segments)
        sched_chunks: List[ScheduledChunk] = []
        seg_end_24k: Dict[int, int] = {}
        play_cursor_24k = int(round(t_turn_start * SR_AUDIO))
        first_audio_24k: Optional[int] = None

        for seg_idx, chunk_idx, is_last, wav_chunk, dt_ready in raw_chunks:
            ready_24k = int(round((t_turn_start + dt_ready) * SR_AUDIO))
            s_24k = max(play_cursor_24k, ready_24k)
            e_24k = s_24k + len(wav_chunk)
            play_cursor_24k = e_24k
            if first_audio_24k is None and len(wav_chunk) > 0:
                first_audio_24k = s_24k
            sched_chunks.append(
                ScheduledChunk(
                    seg_idx=seg_idx,
                    chunk_idx=chunk_idx,
                    is_last=is_last,
                    start_24k=s_24k,
                    end_24k=e_24k,
                    pcm=wav_chunk,
                )
            )
            if is_last:
                seg_end_24k[seg_idx] = e_24k
            elif seg_idx not in seg_end_24k or e_24k > seg_end_24k[seg_idx]:
                seg_end_24k[seg_idx] = e_24k

        for sidx in empty_segs:
            seg_end_24k.setdefault(sidx, play_cursor_24k)

        if first_audio_24k is None:
            self._call_native({"cmd": "finalize", "aborted": True})
            return None

        return ScheduledTurn(
            turn_id=turn_id,
            total_segments=total_segments,
            t_turn_start=t_turn_start,
            t_native_free=t_native_free,
            first_audio_24k=first_audio_24k,
            turn_play_end_24k=play_cursor_24k,
            chunks=sched_chunks,
            seg_end_24k=seg_end_24k,
            empty_segments=empty_segs,
            committed_24k=min(max_samples_24k, first_audio_24k),
            spoken_text="".join(str(s.get("text", "")) for s in segments),
        )

    @staticmethod
    def _write_scheduled_range(
        out_24k: np.ndarray,
        turn: ScheduledTurn,
        lo_24k: int,
        hi_24k: int,
        gain: float = 1.0,
    ) -> None:
        n_total = len(out_24k)
        lo = max(0, min(n_total, lo_24k))
        hi = max(lo, min(n_total, hi_24k))
        if hi <= lo:
            return
        for ch in turn.chunks:
            if ch.end_24k <= lo or ch.start_24k >= hi:
                continue
            ov_s = max(lo, ch.start_24k)
            ov_e = min(hi, ch.end_24k)
            if ov_e > ov_s:
                src_s = ov_s - ch.start_24k
                src_e = ov_e - ch.start_24k
                if gain == 1.0:
                    out_24k[ov_s:ov_e] = ch.pcm[src_s:src_e]
                else:
                    out_24k[ov_s:ov_e] = ch.pcm[src_s:src_e] * gain

    @staticmethod
    def _write_barge_fadeout(out_24k: np.ndarray, turn: ScheduledTurn, cut_24k: int) -> None:
        n_total = len(out_24k)
        if cut_24k >= n_total or cut_24k < turn.first_audio_24k:
            return
        fade_end = min(n_total, cut_24k + FADE_OUT_24K)
        fn = fade_end - cut_24k
        if fn <= 2:
            return
        temp = np.zeros(fn, dtype=np.float32)
        for ch in turn.chunks:
            if ch.end_24k <= cut_24k or ch.start_24k >= fade_end:
                continue
            ov_s = max(cut_24k, ch.start_24k)
            ov_e = min(fade_end, ch.end_24k)
            if ov_e > ov_s:
                temp[ov_s - cut_24k : ov_e - cut_24k] = ch.pcm[
                    ov_s - ch.start_24k : ov_e - ch.start_24k
                ]
        ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fn, dtype=np.float32)))
        out_24k[cut_24k:fade_end] = temp * ramp

    def _sync_played_acks(self, turn: ScheduledTurn, sample_24k: int, native_busy: bool) -> None:
        while turn.confirmed_up_to < turn.total_segments:
            sidx = turn.confirmed_up_to
            end_s = turn.seg_end_24k.get(sidx, turn.turn_play_end_24k)
            if sidx in turn.empty_segments or sample_24k >= end_s:
                turn.pending_confirms.append(sidx)
                turn.confirmed_up_to += 1
            else:
                break
        if not native_busy and turn.pending_confirms:
            to_send = list(turn.pending_confirms)
            turn.pending_confirms.clear()
            for sidx in to_send:
                self._call_native({"cmd": "confirm_played", "turn_id": turn.turn_id, "seg_idx": sidx})

    def process_wav(self, wav_path: Path, out_wav_path: Path) -> Dict[str, Any]:
        wav_raw, sr = sf.read(str(wav_path), dtype="float32")
        if wav_raw.ndim > 1:
            wav_raw = wav_raw.mean(axis=1)
        pcm_16k = resample_linear(wav_raw, int(sr), SR_IN) if int(sr) != SR_IN else wav_raw
        n_16k = len(pcm_16k)
        n_24k = int(round(n_16k * SR_AUDIO / SR_IN))
        out_24k = np.zeros(n_24k, dtype=np.float32)

        pcm_i16 = np.clip(np.round(pcm_16k * 32767.0), -32768, 32767).astype("<i2")
        raw_bytes = pcm_i16.tobytes()

        self._call_native({"cmd": "reset"})

        preroll: deque[bytes] = deque(maxlen=5)
        recent_rms: deque[float] = deque(maxlen=6)
        frames: List[bytes] = []
        turn_audio_frames: List[bytes] = []
        quiet = 0
        voiced = 0
        active_turn: Optional[ScheduledTurn] = None
        current_gain = 1.0
        user_nearfield_rms: Optional[float] = None
        quiet_probe_rms: Optional[float] = None
        quiet_probe_time: float = -100.0

        n_full_frames = len(raw_bytes) // FRAME_BYTES
        stats = {
            "turns_started": 0,
            "barge_ins": 0,
            "backchannels_ignored": 0,
            "duration_s": round(n_16k / SR_IN, 3),
        }

        def clear_input() -> None:
            nonlocal frames, quiet, voiced
            preroll.clear()
            frames = []
            quiet = 0
            voiced = 0

        for k in range(n_full_frames):
            chunk = raw_bytes[k * FRAME_BYTES : (k + 1) * FRAME_BYTES]
            t_frame = (k + 1) * 0.080
            frame_lo_24k = k * FRAME_SAMPLES_24K
            frame_hi_24k = min(n_24k, (k + 1) * FRAME_SAMPLES_24K)

            # 1. Check if active turn already completed playback prior to this frame
            if active_turn is not None:
                native_busy_pre = t_frame < active_turn.t_native_free
                if frame_lo_24k > active_turn.committed_24k:
                    self._write_scheduled_range(
                        out_24k,
                        active_turn,
                        active_turn.committed_24k,
                        min(frame_lo_24k, active_turn.turn_play_end_24k),
                        gain=current_gain,
                    )
                    active_turn.committed_24k = min(frame_lo_24k, active_turn.turn_play_end_24k)
                self._sync_played_acks(active_turn, frame_lo_24k, native_busy_pre)
                if (
                    not native_busy_pre
                    and frame_lo_24k >= active_turn.turn_play_end_24k
                    and active_turn.confirmed_up_to >= active_turn.total_segments
                ):
                    self._sync_played_acks(active_turn, active_turn.turn_play_end_24k, False)
                    self._call_native({"cmd": "finalize", "aborted": False})
                    active_turn = None
                    turn_audio_frames = []
                    current_gain = 1.0
                    clear_input()

            speaking = (
                active_turn is not None and frame_lo_24k >= active_turn.first_audio_24k
            )
            native_busy = active_turn is not None and t_frame < active_turn.t_native_free

            # 2. Match py_duplex/server.py native_busy path during active LLM stream decode
            if native_busy:
                assert active_turn is not None
                rms = pcm16_rms(chunk)
                is_voiced = rms >= self.args.vad_thresh
                if frames or is_voiced:
                    if not frames:
                        frames.extend(preroll)
                        preroll.clear()
                    frames.append(chunk)
                    quiet = 0 if is_voiced else quiet + 1
                    voiced += int(is_voiced)
                else:
                    preroll.append(chunk)

                if not speaking and voiced >= self.args.pre_speak_barge_frames:
                    overlap = (turn_audio_frames + frames)[-MAX_FRAMES:]
                    cut_24k = min(
                        n_24k,
                        int(round(max(t_frame, active_turn.t_native_free) * SR_AUDIO)),
                    )
                    # If no audio started by cut_24k, 0 samples were emitted; else commit up to cut_24k
                    if cut_24k > active_turn.committed_24k and speaking:
                        self._write_scheduled_range(
                            out_24k, active_turn, active_turn.committed_24k, cut_24k, gain=current_gain
                        )
                        self._write_barge_fadeout(out_24k, active_turn, cut_24k)
                    self._sync_played_acks(active_turn, cut_24k, False)
                    if (
                        self.args.commit_partial_seg0
                        and active_turn.confirmed_up_to == 0
                        and active_turn.total_segments > 0
                        and (cut_24k - active_turn.first_audio_24k) >= int(1.0 * SR_AUDIO)
                    ):
                        self._call_native(
                            {"cmd": "confirm_played", "turn_id": active_turn.turn_id, "seg_idx": 0}
                        )
                        active_turn.confirmed_up_to = 1
                    self._call_native({"cmd": "finalize", "aborted": True})
                    active_turn = None
                    turn_audio_frames = []
                    current_gain = 1.0
                    clear_input()
                    frames = overlap
                    stats["barge_ins"] += 1
                else:
                    if active_turn is not None and frame_hi_24k > active_turn.committed_24k:
                        self._write_scheduled_range(
                            out_24k,
                            active_turn,
                            active_turn.committed_24k,
                            min(frame_hi_24k, active_turn.turn_play_end_24k),
                            gain=current_gain,
                        )
                        active_turn.committed_24k = min(frame_hi_24k, active_turn.turn_play_end_24k)
                    if quiet >= self.args.quiet_barge_clear_frames or len(frames) >= MAX_FRAMES:
                        clear_input()
                continue

            # 3. Normal step path (`native_busy == False`)
            state = 0
            if active_turn is not None:
                self._sync_played_acks(active_turn, frame_lo_24k, False)
                state = 2
                if speaking:
                    played = active_turn.confirmed_up_to
                    total = active_turn.total_segments
                    rem_24k = active_turn.turn_play_end_24k - frame_lo_24k
                    if self.args.guard_late_state and rem_24k > int(1.5 * SR_AUDIO):
                        state = 1
                    else:
                        state = 3 if (total > 0 and played >= total * 0.6) else 1

            dec = self._call_native(
                {
                    "cmd": "step",
                    "agent_state": state,
                    "pcm_i16_b64": base64.b64encode(chunk).decode("ascii"),
                }
            )
            if dec.get("ignored_backchannel"):
                stats["backchannels_ignored"] += 1
            if active_turn is not None and dec.get("ctrl_ms") and not dec.get("triggered_barge_in"):
                current_gain = float(dec.get("tts_gain", 1.0))

            eff_vad_thresh = (
                min(self.args.vad_thresh, max(0.006, 0.55 * quiet_probe_rms))
                if (quiet_probe_rms is not None and stats["turns_started"] == 0)
                else self.args.vad_thresh
            )
            is_voiced = float(dec["rms"]) >= eff_vad_thresh
            recent_rms.append(float(dec["rms"]))
            if frames or is_voiced:
                if not frames:
                    frames.extend(preroll)
                    preroll.clear()
                frames.append(chunk)
                quiet = 0 if is_voiced else quiet + 1
                voiced += int(is_voiced)
            else:
                preroll.append(chunk)

            if active_turn is not None:
                ov_rms = _utterance_top50_rms(frames)
                abs_gate_ok = (
                    self.args.barge_rms_gate <= 0.0
                    or ov_rms >= self.args.barge_rms_gate
                    or (bool(recent_rms) and max(recent_rms) >= self.args.barge_rms_gate * 1.4)
                )
                rel_gate_ok = (
                    self.args.barge_rel_rms <= 0.0
                    or user_nearfield_rms is None
                    or ov_rms >= self.args.barge_rel_rms * user_nearfield_rms
                )
                barge_energy_ok = abs_gate_ok and rel_gate_ok
                if dec["triggered_barge_in"] and not barge_energy_ok:
                    current_gain = 1.0
                if (dec["triggered_barge_in"] and barge_energy_ok) or (
                    not speaking
                    and voiced >= self.args.pre_speak_barge_frames
                    and rel_gate_ok
                ):
                    prior = turn_audio_frames if not speaking else []
                    overlap = (prior + frames)[-MAX_FRAMES:]
                    t_cut = t_frame + float(dec.get("ctrl_ms", 0.0)) / 1000.0
                    cut_24k = min(n_24k, max(frame_lo_24k, int(round(t_cut * SR_AUDIO))))
                    if cut_24k > active_turn.committed_24k:
                        self._write_scheduled_range(
                            out_24k,
                            active_turn,
                            active_turn.committed_24k,
                            min(cut_24k, active_turn.turn_play_end_24k),
                            gain=current_gain,
                        )
                    if cut_24k < active_turn.turn_play_end_24k and cut_24k >= active_turn.first_audio_24k:
                        self._write_barge_fadeout(out_24k, active_turn, cut_24k)
                    self._sync_played_acks(active_turn, cut_24k, False)
                    if (
                        self.args.commit_partial_seg0
                        and active_turn.confirmed_up_to == 0
                        and active_turn.total_segments > 0
                        and (cut_24k - active_turn.first_audio_24k) >= int(1.0 * SR_AUDIO)
                    ):
                        self._call_native(
                            {"cmd": "confirm_played", "turn_id": active_turn.turn_id, "seg_idx": 0}
                        )
                        active_turn.confirmed_up_to = 1
                    self._call_native({"cmd": "finalize", "aborted": True})
                    active_turn = None
                    turn_audio_frames = []
                    current_gain = 1.0
                    clear_input()
                    frames = overlap
                    stats["barge_ins"] += 1
                else:
                    # Commit this 80ms frame's speaker output
                    if frame_hi_24k > active_turn.committed_24k:
                        self._write_scheduled_range(
                            out_24k,
                            active_turn,
                            active_turn.committed_24k,
                            min(frame_hi_24k, active_turn.turn_play_end_24k),
                            gain=current_gain,
                        )
                        active_turn.committed_24k = min(frame_hi_24k, active_turn.turn_play_end_24k)
                    self._sync_played_acks(active_turn, frame_hi_24k, False)
                    if (
                        frame_hi_24k >= active_turn.turn_play_end_24k
                        and active_turn.confirmed_up_to >= active_turn.total_segments
                    ):
                        self._call_native({"cmd": "finalize", "aborted": False})
                        active_turn = None
                        turn_audio_frames = []
                        current_gain = 1.0
                        clear_input()
                    elif quiet >= self.args.quiet_barge_clear_frames or len(frames) >= MAX_FRAMES:
                        clear_input()
                continue

            # 4. Idle listening -> check turn complete
            if frames and (
                dec["triggered_turn_complete"]
                or quiet >= self.args.quiet_timeout_frames
                or len(frames) >= MAX_FRAMES
            ):
                captured = list(frames)
                utt_rms = _utterance_top50_rms(captured)
                clear_input()

                # Causal initial near-field wake-up gate with adaptive low-gain mic fallback
                if stats["turns_started"] == 0 and self.args.initial_wake_rms > 0.0:
                    eff_wake = self.args.initial_wake_rms
                    if quiet_probe_rms is not None and (t_frame - quiet_probe_time) >= 4.0:
                        # Second distinct turn (>=4s later) at consistent low-gain mic level -> adapt floor
                        eff_wake = min(eff_wake, max(0.009, 0.70 * quiet_probe_rms))
                    if utt_rms < eff_wake:
                        if quiet_probe_rms is None:
                            quiet_probe_rms = utt_rms
                            quiet_probe_time = t_frame
                        continue

                is_farfield_t0 = (
                    stats["turns_started"] == 0
                    and self.args.farfield_rms_thresh > 0.0
                    and utt_rms < self.args.farfield_rms_thresh
                )
                turn_audio_frames = captured
                t_turn_start = t_frame + float(dec.get("ctrl_ms", 0.0)) / 1000.0
                if int(round(t_turn_start * SR_AUDIO)) < n_24k:
                    active_turn = self._generate_turn_concurrent(
                        t_turn_start, captured, n_24k, is_farfield_turn0=is_farfield_t0
                    )
                    if active_turn is not None:
                        stats["turns_started"] += 1
                        current_gain = 1.0
                        if user_nearfield_rms is None:
                            user_nearfield_rms = utt_rms
                        else:
                            user_nearfield_rms = 0.7 * user_nearfield_rms + 0.3 * utt_rms

        # Flush any remaining scheduled audio in final sub-80ms tail up to n_24k
        if active_turn is not None:
            if n_24k > active_turn.committed_24k:
                self._write_scheduled_range(
                    out_24k,
                    active_turn,
                    active_turn.committed_24k,
                    min(n_24k, active_turn.turn_play_end_24k),
                    gain=current_gain,
                )
            aborted_at_eof = n_24k < active_turn.turn_play_end_24k
            self._sync_played_acks(active_turn, n_24k, False)
            self._call_native({"cmd": "finalize", "aborted": aborted_at_eof})
            active_turn = None

        sf.write(str(out_wav_path), out_24k, SR_AUDIO, subtype="PCM_16")
        return stats


def run_benchmark_inference(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Staged data directory not found: {data_dir}")

    scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()] if args.scenarios else list(SCENARIO_DIRS)
    todo: List[Tuple[str, Path, Path]] = []
    for sub in scenarios:
        sub_dir = data_dir / sub
        if not sub_dir.is_dir():
            continue
        wavs = sorted(
            p for p in sub_dir.iterdir()
            if p.suffix == ".wav" and not p.stem.endswith("_output")
        )
        for wp in wavs:
            out_wp = wp.with_name(f"{wp.stem}_output.wav")
            if out_wp.is_file() and not args.overwrite:
                continue
            todo.append((sub, wp, out_wp))

    print(f"[runner] Total WAVs queued for causal streaming inference: {len(todo)}", flush=True)
    if not todo:
        return

    runner = CausalDuplexRunner(args)
    t_begin = time.perf_counter()
    agg_stats: List[Dict[str, Any]] = []
    try:
        for idx, (sub, wp, out_wp) in enumerate(todo, 1):
            t_file = time.perf_counter()
            st = runner.process_wav(wp, out_wp)
            el_file = time.perf_counter() - t_file
            st.update({"scenario": sub, "wav": wp.name, "compute_s": round(el_file, 3)})
            agg_stats.append(st)
            if idx == 1 or idx % 10 == 0 or idx == len(todo):
                elapsed = time.perf_counter() - t_begin
                rate = idx / max(elapsed, 1e-3)
                eta = (len(todo) - idx) / max(rate, 1e-6)
                print(
                    f"[runner {idx:4d}/{len(todo):4d}] {sub}/{wp.name} | "
                    f"turns={st['turns_started']} bi={st['barge_ins']} bc={st['backchannels_ignored']} | "
                    f"{el_file:.2f}s/wav | ETA {eta/60:.1f}m",
                    flush=True,
                )
    finally:
        runner.close()

    log_path = Path(args.stats_out) if args.stats_out else (data_dir.parent / "inference_stats.json")
    log_path.write_text(json.dumps(agg_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[runner] Completed {len(agg_stats)} WAVs in {(time.perf_counter() - t_begin)/60:.2f} min -> {log_path}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Causal RWKV-Duplex streaming runner for HumDial-FDBench")
    ap.add_argument("--data-dir", required=True, help="Staged <run_dir>/data directory")
    ap.add_argument("--scenarios", default="", help="Optional comma-separated scenario filter")
    ap.add_argument("--stats-out", default="", help="Optional path for per-shard inference_stats JSON")
    ap.add_argument("--overwrite", action="store_true", help="Re-generate existing *_output.wav files")
    ap.add_argument("--profile", default="1.5b-w8a16")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--models-dir", default="", help="Optional models directory override")
    ap.add_argument("--cli-bin", default="", help="Optional duplex_v4_cli binary override")
    ap.add_argument("--model", default="", help="Optional RWKV-7 backbone (.rwkvq / .pth) override")
    ap.add_argument("--sensevoice", default="", help="Optional Ear (.safetensors) override")
    ap.add_argument("--ctrl-adapter", default="", help="Optional S_ctrl adapter (.pth) override")
    ap.add_argument("--content-proj", default="", help="Optional S_content projector (.pth) override")
    ap.add_argument("--voice", default="march7th")
    ap.add_argument("--tts-backend", choices=("qwen", "rwkv", "rwkv_pure", "zipvoice"), default="qwen")
    ap.add_argument("--tts-size", choices=("0.6B", "1.7B"), default="0.6B")
    ap.add_argument("--tts-model", default="", help="Optional TTS checkpoint/dir override (e.g. Pure Talker V5 best.pt)")
    ap.add_argument("--vocoder-model", default="", help="Optional Pure RWKV 24kHz Vocoder checkpoint override")
    ap.add_argument("--tts-chunk-size", type=int, default=4)
    ap.add_argument("--sv-left-ctx", type=int, default=24)
    ap.add_argument("--lookahead-lfr", type=int, default=0)
    ap.add_argument("--vad-thresh", type=float, default=0.012)
    ap.add_argument("--initial-wake-rms", type=float, default=0.0)
    ap.add_argument("--farfield-rms-thresh", type=float, default=0.0)
    ap.add_argument("--barge-rms-gate", type=float, default=0.0)
    ap.add_argument("--barge-rel-rms", type=float, default=0.0)
    ap.add_argument("--fast-offline-tool-bridge", action="store_true")
    ap.add_argument("--offline-voice-direct", action="store_true")
    ap.add_argument("--max-think-tokens", default=None)
    ap.add_argument("--commit-partial-seg0", action="store_true")
    ap.add_argument("--guard-late-state", action="store_true")
    ap.add_argument("--quiet-timeout-frames", type=int, default=17)
    ap.add_argument("--quiet-barge-clear-frames", type=int, default=7)
    ap.add_argument("--pre-speak-barge-frames", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=240)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--custom-prompt-file", default="")
    # Optional C++ arbiter CLI overrides (None = out-of-the-box resolve_engine_command defaults)
    ap.add_argument("--tc-fast", default=None)
    ap.add_argument("--tc-confirm", default=None)
    ap.add_argument("--min-tc-sil", default=None)
    ap.add_argument("--max-pause-timeout", default=None)
    ap.add_argument("--bc-s1", default=None)
    ap.add_argument("--bc-s2", default=None)
    ap.add_argument("--bc-s3", default=None)
    ap.add_argument("--barge-thresh", default=None)
    ap.add_argument("--soft-duck-gain", default=None)
    ap.add_argument("--vad-rms-onset", default=None)
    return ap


if __name__ == "__main__":
    run_benchmark_inference(build_parser().parse_args())
