"""Model-free checks for the server HTTP path and streaming protocol."""
import json
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from py_duplex import lightning_duplex_engine as engine
from scripts.live_pytorch_lightning_demo import build_app


@pytest.fixture
def model():
    http = Mock(headers={})
    http.get.return_value.status_code = 200
    http.get.return_value.json.return_value = {"data": [{"id": "test-2.9b"}]}
    with (
        patch("requests.Session", return_value=http),
        patch.object(engine, "StreamingSenseVoiceBridge"),
        patch.object(engine, "ExpressiveQwen3VoiceCloneTTS"),
        patch.object(engine, "DshLiveToolExecutor"),
    ):
        model = engine.PyTorchLightningDuplexEngine(device="cpu", end_of_turn_frames=2)
        try:
            assert model._remote_model_name == "test-2.9b"
            model.perception.push_audio.return_value = False
            model.perception.last_emotion = "NEUTRAL"
            model.tts.is_active.return_value = False
            model.tts.pull_frame_24k.return_value = np.zeros(1920), True, False
            model._stream_remote_dsh_step = Mock(return_value=(
                "</think>\n[自然]你好呀。\n\nUser", "stop", None, {}
            ))
            yield model
        finally:
            model.close()
        http.close.assert_called_once()


def test_http_turn_and_reset(model):
    model.perception.decode_utterance_text.side_effect = ["你号", "你好", "你好"]
    frames = [
        model.step_frame_80ms(np.full(1280, level))[0]
        for level in [0.02] * 6 + [0.0, 0.0]
    ]
    assert frames[2]["candidate"] == "你号" and not frames[2]["asr"]
    assert frames[5]["asr"] == "你" and not frames[5]["asr_final"]
    assert frames[-1]["asr"] == "你好" and frames[-1]["asr_final"]
    model._gen_thread.join(timeout=3)
    model._stream_remote_dsh_step.assert_called_once()
    assert "你好" in model._stream_remote_dsh_step.call_args.args[0]
    assert len(model._remote_history) == 2
    assert model._remote_history[-1]["text"] == "[自然]你好呀。"
    model.tts.enqueue_sentence.assert_called_once_with("你好呀。", emotion="neutral")
    model.reset()
    assert not model._remote_history
    assert model._remote_http.headers["x-rwkv-session-id"] == model._remote_session_id


def test_offline_weather(model):
    model.enable_search = False
    model._stream_remote_dsh_step.return_value = (
        '</think><tool_call>{"name":"web_search","arguments":{"queries":["上海天气"]}}</tool_call>',
        "stop", "</tool_call>", {},
    )
    model._generate_remote_dsh_worker(model._turn_epoch, "今天上海什么天气。", "NEUTRAL")
    assert "查不到实时天气" in model._remote_history[-1]["text"]
    assert "查不到实时天气" in model.tts.enqueue_sentence.call_args.args[0]
    assert not model._error
    model.dsh_tools.execute.assert_not_called()


def test_empty_reply_retry(model):
    model._stream_remote_dsh_step.side_effect = [
        ("", "length", None, {}), ("</think>[自然]恢复了。", "stop", None, {})
    ]
    model._generate_remote_dsh_worker(model._turn_epoch, "你好", "NEUTRAL")
    assert "恢复了" in model._remote_history[-1]["text"]
    assert model._route == "格式异常 · 已重试"


def test_quiet_asr_only(model):
    model.configure({"pause_ms": 400, "speech_db": -50, "update_ms": 160, "asr_only": True})
    model.perception.decode_utterance_text.side_effect = None
    model.perception.decode_utterance_text.return_value = "单独转录"
    count = model._stream_remote_dsh_step.call_count
    for level in [0.005] * 4 + [0] * 5:
        meta, _ = model.step_frame_80ms(np.full(1280, level))
    assert meta["asr_final"] and meta["asr"] == "单独转录"
    assert model._stream_remote_dsh_step.call_count == count
    model.reset_tuning()
    assert model.tuning()["speech_db"] == -44 and not model.asr_only


def test_long_turn_preserves_previous_segment(model):
    model.asr_only = True
    model.perception.push_audio.side_effect = [False, True, False, False, False]
    model.perception.decode_utterance_text.side_effect = ["前半句，", "后半句。"]
    for level in [0.02] * 3 + [0.0] * 2:
        meta, _ = model.step_frame_80ms(np.full(1280, level))
    assert meta["asr_final"] and meta["asr"] == "前半句，后半句。"


def test_reject_out_of_range_tuning(model):
    before = model.tuning()
    assert model.configure({"pause_ms": 1, "speech_db": 0, "update_ms": 161,
                            "barge_db": None, "asr_only": "yes"}) == before


def test_websocket_audio_and_reconnect():
    model = Mock()
    model.step_frame_80ms.return_value = (
        {"text": "你好", "fade_out": False}, np.zeros(1920, dtype=np.float32)
    )
    with TestClient(build_app(model)) as client:
        assert client.get("/").status_code == 200
        for _ in range(2):
            with client.websocket_connect("/ws/audio") as ws:
                ws.send_json({"cmd": "reset"})
                ws.send_bytes(bytes(1280 * 4))
                assert ws.receive_json()["text"] == "你好"
                assert len(ws.receive_bytes()) == 1920 * 4
    assert model.reset.call_count == 4


@pytest.mark.parametrize("suffix", [
    "\n\nUser", "\nuser：这是下一轮！", " User:", "\r\n User  ", "<|User|>", "\nSystem:", "<EOD>",
])
def test_role_marker_across_sse_chunks(suffix):
    model = engine.PyTorchLightningDuplexEngine.__new__(engine.PyTorchLightningDuplexEngine)
    model._remote_http = MagicMock()
    model._remote_model_name = "test"
    model.rwkv_base_url = "http://localhost"
    model._state_lock = MagicMock()
    model._turn_epoch = 1
    response = model._remote_http.post.return_value.__enter__.return_value
    body = "你好，这里是语音助手。User Experience 是用户体验。"
    stream = "</think>\n[自然]" + body + suffix
    response.iter_lines.return_value = [
        "data: " + json.dumps({"choices": [{"text": ch}]}) for ch in stream
    ]
    spoken = []
    raw, *_ = model._stream_remote_dsh_step("", 1, on_clause=lambda text, emo: spoken.append(text))
    assert "".join(spoken) == body
    assert engine.voice_reply_body(raw.partition("</think>")[2]).strip() == "[自然]" + body


def test_ui_audio_and_controls():
    model = Mock()
    model.step_frame_80ms.return_value = (
        {"text": "", "fade_out": False, "asr": "早", "asr_final": False},
        np.zeros(1920, dtype=np.float32),
    )
    with TestClient(build_app(model)) as client:
        for path in ["/assets/app.js", "/assets/style.css", "/assets/capture.js"]:
            assert client.get(path).status_code == 200
        with client.websocket_connect("/ws/audio?ui=1") as ws:
            assert ws.receive_json()["ready"]
            ws.send_bytes(bytes(1280 * 4))
            assert ws.receive_json()["asr"] == "早"
            assert len(ws.receive_bytes()) == 1920 * 4
            ws.send_json({"cmd": "interrupt"})
            assert ws.receive_json()["interrupted"]
            model.interrupt.assert_called_once()
            ws.send_json({"cmd": "reset"})
            assert ws.receive_json()["reset"]
