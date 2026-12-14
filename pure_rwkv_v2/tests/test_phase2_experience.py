#!/usr/bin/env python3
"""Phase 2 Dialogue Experience & Reliability Verification Suite.

Covers every P1 scenario from Phase 2:
  1. Multi-connection session isolation (both per-connection factory & single-engine busy guard + reset_ok)
  2. Short utterances ("好", "停", "继续") with 1-2 spikes + immediate stop cue barge-in
  3. Playback-confirmed history & barge-in rollback (unplayed segments never enter memory)
  4. Weather cache key isolation (Chengdu vs Chongqing with identical tool query "明天天气")
  5. Long utterance (>15s / >240 LFR frames) trailing correction preservation ("等等，换成重庆")
  6. Disabled web search (`enable_search=False`) produces audible fallback instead of silent drop
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import sys
import threading
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "pure_rwkv_v2")):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_session_isolation_and_reset_ack() -> None:
    from fastapi.testclient import TestClient
    from scripts.live_pytorch_lightning_demo import build_app

    class _CounterEngine:
        def __init__(self) -> None:
            self.total = 0
            self.resets = 0
            self.closed = False

        def reset(self) -> None:
            self.total = 0
            self.resets += 1

        def step_frame_80ms(self, pcm_1280: np.ndarray):
            self.total += int(round(float(pcm_1280[0])))
            return {"text": f"sum={self.total}", "fade_out": False, "is_silent": True}, np.zeros(1920, dtype=np.float32)

        def close(self) -> None:
            self.closed = True

    def _frame(val: float) -> bytes:
        arr = np.zeros(1280, dtype=np.float32)
        arr[0] = val
        return arr.tobytes()

    # 1. Factory mode: A and B are completely isolated
    created: list[_CounterEngine] = []

    def _factory() -> _CounterEngine:
        e = _CounterEngine()
        created.append(e)
        return e

    client_f = TestClient(build_app(_factory))
    with client_f.websocket_connect("/ws/audio") as ws_a:
        assert json.loads(ws_a.receive_text())["type"] == "ready"
        ws_a.send_bytes(_frame(5.0))
        assert json.loads(ws_a.receive_text())["text"] == "sum=5"
        ws_a.receive_bytes()

        with client_f.websocket_connect("/ws/audio") as ws_b:
            assert json.loads(ws_b.receive_text())["type"] == "ready"
            ws_b.send_bytes(_frame(2.0))
            assert json.loads(ws_b.receive_text())["text"] == "sum=2"
            ws_b.receive_bytes()

            # A sends 1 -> must get 6, NOT 3!
            ws_a.send_bytes(_frame(1.0))
            assert json.loads(ws_a.receive_text())["text"] == "sum=6"
            ws_a.receive_bytes()

        # Reset must return explicit reset_ok
        ws_a.send_text(json.dumps({"cmd": "reset"}))
        assert json.loads(ws_a.receive_text())["type"] == "reset_ok"
        ws_a.send_bytes(_frame(4.0))
        assert json.loads(ws_a.receive_text())["text"] == "sum=4"
        ws_a.receive_bytes()

    assert len(created) == 2 and all(e.closed for e in created)

    # 2. Single-engine mode: second connection gets busy and NEVER resets A
    shared = _CounterEngine()
    client_s = TestClient(build_app(shared))
    with client_s.websocket_connect("/ws/audio") as ws_a:
        assert json.loads(ws_a.receive_text())["type"] == "ready"
        ws_a.send_bytes(_frame(5.0))
        assert json.loads(ws_a.receive_text())["text"] == "sum=5"
        ws_a.receive_bytes()

        with client_s.websocket_connect("/ws/audio") as ws_b:
            busy_msg = json.loads(ws_b.receive_text())
            assert busy_msg["type"] == "busy"

        # A is untouched and continues from 5 -> 6!
        ws_a.send_bytes(_frame(1.0))
        assert json.loads(ws_a.receive_text())["text"] == "sum=6"
        ws_a.receive_bytes()

    print("[PASS] test_session_isolation_and_reset_ack")


def _make_stub_v3_engine(reply_payload: str, *, enable_search: bool = True):
    from py_duplex.lightning_duplex_engine import PyTorchLightningDuplexEngine

    class _FakeResp:
        def __init__(self, payload: str) -> None:
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        def raise_for_status(self) -> None:
            pass

        def iter_lines(self, decode_unicode: bool = True):
            ev = {"choices": [{"delta": {"content": self._payload}, "finish_reason": "stop"}]}
            yield f"data: {json.dumps(ev, ensure_ascii=False)}"
            yield "data: [DONE]"

    class _FakeSession:
        def __init__(self, payload: str) -> None:
            self.payload = payload
            self.headers = {"x-rwkv-session-id": "s0"}
            self.calls = 0

        def post(self, url, json, stream=True, timeout=60.0):
            self.calls += 1
            return _FakeResp(self.payload)

        def close(self) -> None:
            pass

    class _FakePerception:
        def __init__(self) -> None:
            self.last_emotion = "NEUTRAL"
            self.script: deque[tuple[list[torch.Tensor], str, str]] = deque()
            self.full_text = ""

        def step(self, arr, in_rms, emb_table):
            if self.script:
                return self.script.popleft()
            return [], "", "NEUTRAL"

        def decode_utterance_text(self, clear: bool = True) -> str:
            t = self.full_text
            if clear:
                self.full_text = ""
            return t

        def reset(self) -> None:
            self.script.clear()
            self.full_text = ""

    class _FakeTTS:
        def __init__(self) -> None:
            self.enqueued: list[tuple[str, str]] = []
            self.completed: list[dict[str, Any]] = []
            self.active = False
            self.barge_ins = 0

        def completed_segments(self):
            result, self.completed = self.completed, []
            return result

        def enqueue_sentence(self, text: str, emotion: str = "neutral", *, segment=None) -> None:
            if segment is not None:
                self.completed.append(segment)
            self.enqueued.append((text, emotion))
            self.active = True

        def pull_frame_24k(self):
            return np.zeros(1920, dtype=np.float32), not self.active, False

        def is_active(self) -> bool:
            return self.active

        def request_barge_in(self) -> None:
            self.barge_ins += 1
            self.active = False

        def reset(self) -> None:
            self.enqueued.clear()
            self.active = False

        def close(self) -> None:
            pass

    class _FakeTools:
        def close(self) -> None:
            pass

    eng = object.__new__(PyTorchLightningDuplexEngine)
    eng.temperature = 0.7
    eng.top_p = 0.90
    eng.presence_penalty = 0.0
    eng.frequency_penalty = 0.0
    eng.barge_in_frames = 4
    eng.barge_in_rms = 0.03
    eng.end_of_turn_frames = 2
    eng.enable_search = enable_search
    eng.rwkv_base_url = "http://127.0.0.1:18430/v1"
    eng.native_dsh_tools = True
    eng._remote_http = _FakeSession(reply_payload)
    eng._remote_session_id = "s0"
    eng._remote_model_name = "test"
    eng._remote_sys_entry = {"role": "system", "text": "sys"}
    eng._remote_history = []
    eng._pending_error = ""
    eng._pending_turns = {}
    eng.model = None
    eng.emb_table = None
    eng._primer_state = []
    eng._state_lock = threading.Lock()
    eng._gpu_lock = threading.Lock()
    eng._gen_thread = None
    eng._turn_epoch = 0
    eng._agent_generating = False
    eng._agent_turn_open_in_rwkv = False
    eng._pending_soft_embeds = deque()
    eng._out_text_queue = deque()
    eng._turn_sem_spikes = 0
    eng._turn_heard_parts = []
    eng._user_speech_frames = 0
    eng._post_user_sil_frames = 0
    eng._user_voice_streak = 0
    eng._last_emotion = "neutral"
    eng._prev_turn_head_ids = []
    eng.last_turn_tool_calls = []
    eng.last_turn_metrics = {}
    eng._slow_filler_delay_s = 0.0
    eng._slow_fillers = []
    eng._slow_filler_idx = 0
    eng.perception = _FakePerception()
    eng.tts = _FakeTTS()
    eng.dsh_tools = _FakeTools()
    eng.search = _FakeTools()
    return eng


def test_short_utterance_and_immediate_stop() -> None:
    eng = _make_stub_v3_engine("<think>ok</think>[自然]好的，我继续往下说。")
    # Only 1 semantic spike for "好" (previously required >=3 and hung forever!)
    eng.perception.script.append(([torch.zeros(1)], "好", "NEUTRAL"))
    eng.perception.full_text = "好"

    loud = np.full(1280, 0.02, dtype=np.float32)
    sil = np.zeros(1280, dtype=np.float32)
    eng.step_frame_80ms(loud)
    eng.step_frame_80ms(sil)
    eng.step_frame_80ms(sil)

    assert eng._gen_thread is not None, "Short command '好' must trigger generation"
    eng._gen_thread.join(timeout=5.0)
    assert eng._remote_http.calls == 1
    assert len(eng.tts.enqueued) >= 1

    # While TTS is active, a single frame with stop cue "停" triggers immediate barge-in
    eng.perception.script.append(([torch.zeros(1)], "停", "NEUTRAL"))
    eng.step_frame_80ms(loud)
    assert eng.tts.barge_ins == 1 and eng.tts.is_active() is False
    print("[PASS] test_short_utterance_and_immediate_stop")


def test_playback_confirmed_history_and_barge_in_rollback() -> None:
    eng = _make_stub_v3_engine(
        "<think>ok</think>[自然]成都明天晴转多云，气温十八度。后天会有小雨记得带伞。"
    )
    eng._turn_epoch = 1
    eng._generate_remote_dsh_worker(epoch=1, heard_text="查成都明天天气", user_emotion="NEUTRAL")

    # Before any playback confirmation, history MUST be empty (no unplayed sentences committed!)
    assert len(eng._remote_history) == 0, f"Unplayed reply leaked into history: {eng._remote_history}"
    meta, _ = eng.step_frame_80ms(np.zeros(1280, dtype=np.float32))
    segs = meta["play_segments"]
    assert len(segs) >= 2, f"Expected >=2 staged segments, got {segs}"

    # Confirm ONLY segment 0 played
    assert eng.confirm_played(segs[0]["turn_id"], segs[0]["seg_idx"]) is True
    assert len(eng._remote_history) == 2
    assert "成都明天晴转多云" in eng._remote_history[1]["text"]
    assert "后天会有小雨" not in eng._remote_history[1]["text"]

    # Simulate barge-in before segment 1 plays
    with eng._state_lock:
        eng._abort_unplayed_turns_locked()
    assert eng.confirm_played(segs[1]["turn_id"], segs[1]["seg_idx"]) is False
    assert "后天会有小雨" not in eng._remote_history[1]["text"]
    print("[PASS] test_playback_confirmed_history_and_barge_in_rollback")


def test_weather_cache_key_isolation() -> None:
    from py_duplex.dsh_live_tools import DshLiveToolExecutor

    ex = object.__new__(DshLiveToolExecutor)
    ex._lock = threading.Lock()
    ex._ttl_seconds = 300.0
    ex._search_cache = {}
    ex._weather_cache = {}
    ex._url_cache = {}
    ex._ds_provider = None
    ex._ds_disabled_until = 0.0
    from concurrent.futures import ThreadPoolExecutor

    ex._pool = ThreadPoolExecutor(max_workers=2)
    ex._get_weather_cached = lambda city: f"{city}明天晴，22度"  # type: ignore[method-assign]

    try:
        obs1, ok1, meta1 = ex.execute(
            "web_search",
            {"queries": ["明天天气"]},
            ori_question="帮我查一下成都明天的天气",
            voice_mode=True,
        )
        obs2, ok2, meta2 = ex.execute(
            "web_search",
            {"queries": ["明天天气"]},
            ori_question="不对，换成重庆明天的天气",
            voice_mode=True,
        )
        assert ok1 and ok2
        assert meta1["weather_city"] == "成都" and "成都" in obs1
        assert meta2["weather_city"] == "重庆" and "重庆" in obs2 and "成都" not in obs2
        assert meta2.get("cached") is False
    finally:
        ex._pool.shutdown(wait=False)
    print("[PASS] test_weather_cache_key_isolation")


def test_long_utterance_trailing_correction() -> None:
    from py_duplex.sensevoice_bridge import StreamingSenseVoiceBridge

    br = object.__new__(StreamingSenseVoiceBridge)
    br._cuda_stream = None
    br._lfr_history = deque(maxlen=42)
    br._turn_lfr = []
    br._committed_turn_prefix = []
    br._active_countdown = 6

    # Monkeypatch _decode_lfr_frames_inner to inspect frame markers
    def _fake_decode(frames: list[torch.Tensor]) -> str:
        vals = [int(round(float(f[0].item()))) for f in frames]
        if max(vals) >= 280:
            return "等等，换成重庆"
        return "帮我查一下成都明天的天气"

    br._decode_lfr_frames_inner = _fake_decode  # type: ignore[method-assign]

    # Simulate 300 LFR frames (~18 seconds) appended continuously
    for idx in range(300):
        t = torch.full((560,), float(idx), dtype=torch.float32)
        br._lfr_history.append(t)
        br._turn_lfr.append(t)
        if len(br._turn_lfr) >= 240:
            chunk = br._decode_lfr_frames_inner(br._turn_lfr[:180])
            if chunk:
                br._committed_turn_prefix.append(chunk)
            br._turn_lfr = br._turn_lfr[160:]

    full = br.decode_utterance_text(clear=True)
    assert "成都" in full and "等等，换成重庆" in full, f"Trailing correction lost: {full}"
    print("[PASS] test_long_utterance_trailing_correction")


def test_disabled_search_audible_fallback() -> None:
    tool_payload = '<think>need search</think><tool_call>{"name":"web_search","arguments":{"queries":["今天新闻"]}}</tool_call>'
    eng = _make_stub_v3_engine(tool_payload, enable_search=False)
    eng._generate_remote_dsh_worker(epoch=0, heard_text="今天有什么新闻", user_emotion="NEUTRAL")
    assert len(eng.tts.enqueued) >= 1, "Disabled search must emit audible fallback, not silent drop"
    assert "联网搜索已关闭" in eng.tts.enqueued[0][0]
    print("[PASS] test_disabled_search_audible_fallback")


def test_streaming_pause_is_not_a_segment_boundary() -> None:
    from py_duplex.tts_expressive import PlaybackFIFO

    fifo = PlaybackFIFO()
    fifo.extend([0.3])
    fifo.popleft()
    assert fifo.completed() == []
    fifo.extend([0.4, 0.0], {"turn_id": 1})
    fifo.extend([0.5], {"turn_id": 2})
    fifo.popleft()
    assert fifo.completed() == []
    fifo.popleft()
    assert fifo.completed() == [{"turn_id": 1}]
    fifo.clear()
    assert fifo.completed() == []
    print("[PASS] test_streaming_pause_is_not_a_segment_boundary")


if __name__ == "__main__":
    test_session_isolation_and_reset_ack()
    test_short_utterance_and_immediate_stop()
    test_playback_confirmed_history_and_barge_in_rollback()
    test_weather_cache_key_isolation()
    test_long_utterance_trailing_correction()
    test_disabled_search_audible_fallback()
    test_streaming_pause_is_not_a_segment_boundary()
    print("\nALL_PHASE2_EXPERIENCE_TESTS_PASSED")
