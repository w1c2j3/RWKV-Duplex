"""Model-free checks for the server HTTP path and streaming protocol."""
import json
from unittest.mock import MagicMock, Mock, patch

import pytest

import numpy as np
from fastapi.testclient import TestClient

from py_duplex import lightning_duplex_engine as engine
from scripts.live_pytorch_lightning_demo import build_app


def test_http_turn_and_reset():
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
            model.perception.step.side_effect = [
                ([None], "你号", "NEUTRAL"), ([], "", "NEUTRAL"), ([], "", "NEUTRAL")
            ]
            model.perception.decode_utterance_text.return_value = "你好"
            model.tts.pull_frame_24k.return_value = np.zeros(1920), True, False
            model._stream_remote_dsh_step = Mock(return_value=(
                "</think>\n[自然]你好呀。\n\nUser", "stop", None, {}
            ))
            frames = [
                model.step_frame_80ms(np.full(1280, level))[0]
                for level in (0.02, 0.0, 0.0)
            ]
            assert frames[0]["asr"] == "你号" and not frames[0]["asr_final"]
            assert frames[2]["asr"] == "你好" and frames[2]["asr_final"]
            model._gen_thread.join(timeout=3)
            model._stream_remote_dsh_step.assert_called_once()
            assert "你好" in model._stream_remote_dsh_step.call_args.args[0]
            assert len(model._remote_history) == 2
            assert model._remote_history[-1]["text"] == "[自然]你好呀。"
            model.tts.enqueue_sentence.assert_called_once_with("你好呀。", emotion="neutral")
            model.reset()
            assert not model._remote_history
            assert http.headers["x-rwkv-session-id"] == model._remote_session_id
        finally:
            model.close()
        http.close.assert_called_once()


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
