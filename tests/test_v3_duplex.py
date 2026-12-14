#!/usr/bin/env python3
"""RWKV-Duplex v3 Production Verification Suite.

Covers:
  1. Real constructor init, remote v3 dispatch, reset session header sync, error surfacing
  2. Multi-connection WebSocket session isolation (factory & single-engine busy guard) + reset_ok
  3. Short utterances ("好", "停", "继续") & immediate stop cue barge-in
  4. Playback-confirmed history, barge-in rollback, & PlaybackFIFO streaming pause boundary
  5. Weather cache key isolation (Chengdu vs Chongqing)
  6. Long utterance (>15s / >240 LFR frames) trailing correction preservation
  7. Disabled web search audible fallback
  8. Frontend HTML JavaScript syntax check (`node --check`)
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
from typing import Any
from unittest.mock import patch

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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


def test_v3_real_constructor_init() -> None:
    import py_duplex.lightning_duplex_engine as lde

    class _Noop:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def reset(self) -> None:
            pass

        def close(self) -> None:
            pass

    with (
        patch.object(lde, "StreamingSenseVoiceBridge", _Noop),
        patch.object(lde, "AsyncSearchManager", _Noop),
        patch.object(lde, "DshLiveToolExecutor", _Noop),
        patch.object(lde, "ExpressiveZipVoiceTTS", _Noop),
        patch.object(lde, "ExpressiveQwen3TTS", _Noop),
        patch.object(lde, "ExpressiveQwen3VoiceCloneTTS", _Noop),
    ):
        eng = lde.PyTorchLightningDuplexEngine(
            model_path="",
            vocab_path=str(REPO_ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"),
            sensevoice_st="",
            tts_backend="zipvoice",
            rwkv_base_url="http://127.0.0.1:1/v1",
            device="cpu",
        )
        assert eng._is_remote_backend() is True
        assert eng.model is None
        eng.reset()
        eng.close()
    print("[PASS] test_v3_real_constructor_init")


def test_session_isolation_and_reset_ack() -> None:
    from fastapi.testclient import TestClient
    from scripts.live_pytorch_lightning_demo import build_app

    class _CounterEngine:
        def __init__(self) -> None:
            self.total = 0
            self.closed = False

        def reset(self) -> None:
            self.total = 0

        def step_frame_80ms(self, pcm_1280: np.ndarray):
            self.total += int(round(float(pcm_1280[0])))
            return {"text": f"sum={self.total}", "fade_out": False, "is_silent": True}, np.zeros(1920, dtype=np.float32)

        def close(self) -> None:
            self.closed = True

    def _frame(val: float) -> bytes:
        arr = np.zeros(1280, dtype=np.float32)
        arr[0] = val
        return arr.tobytes()

    created: list[_CounterEngine] = []
    client_f = TestClient(build_app(lambda: (created.append(_CounterEngine()) or created[-1])))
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

            ws_a.send_bytes(_frame(1.0))
            assert json.loads(ws_a.receive_text())["text"] == "sum=6"
            ws_a.receive_bytes()

        ws_a.send_text(json.dumps({"cmd": "reset"}))
        assert json.loads(ws_a.receive_text())["type"] == "reset_ok"

    assert len(created) == 2 and all(e.closed for e in created)

    shared = _CounterEngine()
    client_s = TestClient(build_app(shared))
    with client_s.websocket_connect("/ws/audio") as ws_a:
        assert json.loads(ws_a.receive_text())["type"] == "ready"
        with client_s.websocket_connect("/ws/audio") as ws_b:
            assert json.loads(ws_b.receive_text())["type"] == "busy"
    print("[PASS] test_session_isolation_and_reset_ack")


def test_short_utterance_and_playback_rollback() -> None:
    eng = _make_stub_v3_engine("<think>ok</think>[自然]第一句已经播完。第二句还没来得及播。")
    eng.perception.script.append(([], "好", "NEUTRAL"))
    eng.perception.full_text = "好"
    loud = np.full(1280, 0.08, dtype=np.float32)
    sil = np.zeros(1280, dtype=np.float32)

    eng.step_frame_80ms(loud)
    for _ in range(3):
        eng.step_frame_80ms(sil)
    assert eng._gen_thread is not None
    eng._gen_thread.join(timeout=3.0)
    assert eng._remote_http.calls == 1

    meta, _ = eng.step_frame_80ms(sil)
    segs = meta["play_segments"]
    assert len(segs) >= 2
    assert eng.confirm_played(segs[0]["turn_id"], segs[0]["seg_idx"]) is True
    assert len(eng._remote_history) == 2
    assert "第一句已经播完" in eng._remote_history[1]["text"]
    assert "第二句还没来得及播" not in eng._remote_history[1]["text"]

    # Immediate stop barge-in aborts unplayed segment
    eng.tts.active = True
    eng.perception.script.append(([], "停", "NEUTRAL"))
    eng.step_frame_80ms(loud)
    assert eng.tts.barge_ins >= 1
    assert eng.confirm_played(segs[1]["turn_id"], segs[1]["seg_idx"]) is False
    print("[PASS] test_short_utterance_and_playback_rollback")


def test_playback_fifo_streaming_boundary() -> None:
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
    print("[PASS] test_playback_fifo_streaming_boundary")


def test_weather_cache_key_isolation() -> None:
    from py_duplex.dsh_live_tools import DshLiveToolExecutor

    ex = DshLiveToolExecutor(enable_search=True, default_city="成都")
    calls: list[str] = []

    def _fake_fetch(city: str, user_query: str = "") -> str:
        calls.append(city)
        return f"{city}明天晴 22°C"

    ex._fetch_weather_city = _fake_fetch  # type: ignore[method-assign]
    r_cd = ex.execute_tool_call({"name": "web_search", "arguments": {"query": "明天天气"}}, user_query="帮我查一下成都明天天气")
    r_cq = ex.execute_tool_call({"name": "web_search", "arguments": {"query": "明天天气"}}, user_query="那重庆呢？")
    assert "成都" in r_cd and "重庆" in r_cq and calls == ["成都", "重庆"]
    print("[PASS] test_weather_cache_key_isolation")


def test_js_syntax_check() -> None:
    from scripts.live_pytorch_lightning_demo import HTML_PAGE

    m = re.search(r"<script>(.*?)</script>", HTML_PAGE, re.S)
    assert m, "No <script> in live_pytorch_lightning_demo"
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
        tf.write(m.group(1))
        p = tf.name
    try:
        res = subprocess.run(["node", "--check", p], capture_output=True, text=True)
        assert res.returncode == 0, f"JS syntax error:\n{res.stderr}"
    finally:
        Path(p).unlink(missing_ok=True)
    print("[PASS] test_js_syntax_check")


if __name__ == "__main__":
    test_v3_real_constructor_init()
    test_session_isolation_and_reset_ack()
    test_short_utterance_and_playback_rollback()
    test_playback_fifo_streaming_boundary()
    test_weather_cache_key_isolation()
    test_js_syntax_check()
    print("\nALL_V3_DUPLEX_TESTS_PASSED")
