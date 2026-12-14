"""Model-free checks for the server HTTP path and streaming protocol."""
from unittest.mock import Mock, patch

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
                ([None], "你好", "NEUTRAL"), ([], "", "NEUTRAL"), ([], "", "NEUTRAL")
            ]
            model.perception.decode_utterance_text.return_value = "你好"
            model.tts.pull_frame_24k.return_value = np.zeros(1920), True, False
            model._stream_remote_dsh_step = Mock(return_value=(
                "</think>\n[自然]你好呀。", "stop", None, {}
            ))
            for level in (0.02, 0.0, 0.0):
                model.step_frame_80ms(np.full(1280, level))
            model._gen_thread.join(timeout=3)
            model._stream_remote_dsh_step.assert_called_once()
            assert "你好" in model._stream_remote_dsh_step.call_args.args[0]
            assert len(model._remote_history) == 2
            model.tts.enqueue_sentence.assert_called_once()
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
