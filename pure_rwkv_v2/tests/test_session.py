from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
try:
    import pytest
except ImportError:
    pytest = None  # type: ignore[assignment]
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pure_rwkv_v2.runtime.audio import AudioEngine
from pure_rwkv_v2.runtime.session import Action, DuplexSession, LightningThinker
from train_py.models.rwkv7_fla import TOKEN_AGENT_BOS, TOKEN_AGENT_EOS, TOKEN_DUPLEX_SIL


class FakeThinker:
    def __init__(self):
        self.model = self
        self.action = Action.SPEAK

    def create_state(self):
        return []

    def clone_state(self, state):
        return state.copy()

    def embedding(self, token):
        return token

    def forward(self, state, features, previous, tool):
        state.append(features.item())
        return 12, torch.zeros(4), self.action

    def step(self, state, token):
        state.append(token)
        return torch.tensor([0., 1.]), None


class FakeTalker:
    cfg = SimpleNamespace(acoustic_delay_frames=1, semantic_lead_frames=1)

    def reset(self):
        self.count = 0

    def step(self, token, hidden):
        self.count += 1
        return torch.tensor([[self.count, self.count + 10]])


def test_dual_clock_rollback_and_overlap():
    thinker = FakeThinker()
    session = DuplexSession(thinker, FakeTalker())
    assert session.tick(torch.tensor(1)).codes is None
    assert session.tick(torch.tensor(2)).codes is None
    assert session.tick(torch.tensor(3)).codes.tolist() == [[2, 13]]
    checks = iter([False, False, True])
    assert session.burst([4], 3, lambda: next(checks)) == []
    assert session.state == [1, 2, 3] and session.previous == 12
    thinker.action = Action.YIELD
    frame = session.tick(torch.tensor(4))
    assert frame.interrupted and frame.token == TOKEN_AGENT_EOS and frame.codes is None
    assert session.state == [1, 2, 3, 4]
    thinker.action = Action.BACKCHANNEL
    assert session.tick(torch.tensor(5)).codes is None
    assert session.burst([8], 2, lambda: False) == [1, 1]
    assert session.state[-3:] == [12, 8, 1]
    session.reset()
    assert session.state == [] and session.previous == TOKEN_DUPLEX_SIL


def test_python_web_audio():
    from fastapi.testclient import TestClient
    from scripts.live_pytorch_lightning_demo import build_app
    thinker = FakeThinker()
    encoder = SimpleNamespace(reset=lambda: None, step=lambda x: torch.tensor(x[0]))
    decoder = SimpleNamespace(reset=lambda: None, step=lambda codes: np.full(1920, .25))
    app = build_app(lambda: AudioEngine(DuplexSession(thinker, FakeTalker()), encoder, decoder, str))
    with TestClient(app) as client, client.websocket_connect("/ws/audio") as ws:
        assert ws.receive_json()["type"] == "ready"
        for value in (0, 0, .25):
            ws.send_bytes(bytes(1280 * 4))
            assert ws.receive_json()["text"] == "12"
            np.testing.assert_array_equal(np.frombuffer(ws.receive_bytes(), np.float32), np.full(1920, value))
        thinker.action = Action.YIELD
        ws.send_bytes(bytes(1280 * 4))
        assert ws.receive_json()["fade_out"]
        assert ws.receive_bytes() == bytes(1920 * 4)
        ws.send_json({"cmd": "reset"})
        assert ws.receive_json()["type"] == "reset_ok"


def test_stage2_export(tmp_path):
    from pure_rwkv_v2.models.init_utils import init_rwkv7_scratch_weights_
    from pure_rwkv_v2.models.dual_clock_thinker import DualClockRWKV7Thinker
    from pure_rwkv_v2.train.train_stage2_dual_clock import Stage2DualClockModule, save_stage2_ckpt
    from pure_rwkv_v2.train.export_stage2 import export
    from train_py.models.rwkv7_fla import RWKV7Backbone, RWKV7Dims

    torch.manual_seed(42)
    dims = RWKV7Dims(vocab_size=65536, d_model=128, n_layers=2, d_ffn=512,
                     rank_w=32, rank_a=32, rank_g=32, rank_v=32)
    base = tmp_path / "base.pth"
    ck = tmp_path / "stage2.pth"
    bb = init_rwkv7_scratch_weights_(RWKV7Backbone(dims, dtype=torch.float32))
    torch.save(bb.export_merged_blinkdl_state_dict(), base)
    bb = RWKV7Backbone.from_blinkdl_pth(base, peft_mode="lora", peft_rank=4, train_control_tokens_only=True)
    model = Stage2DualClockModule(DualClockRWKV7Thinker(bb, 32, 64))
    model.thinker.core.set_stage_trainable_params("s2")
    save_stage2_ckpt(model, ck, 0, 1, {}, False)
    try:
        export(base, ck, tmp_path)
    except ValueError as exc:
        assert "promoted" in str(exc)
    else:
        raise AssertionError("Expected ValueError for unpromoted checkpoint")
    save_stage2_ckpt(model, ck, 0, 1, {}, True)
    export(base, ck, tmp_path)
    weights = torch.load(tmp_path / "thinker.pth", weights_only=True)
    overlay = torch.load(tmp_path / "heads.pth", weights_only=True)
    torch.testing.assert_close(weights["emb.weight"][65530:], bb.emb_control.bfloat16())
    torch.testing.assert_close(overlay["action.weight"], model.turn_action_head.weight.float())
    if not torch.cuda.is_available():
        return
    if pytest is not None:
        pytest.importorskip("_rwkv_inference")
    else:
        try:
            import _rwkv_inference  # noqa: F401
        except ImportError:
            return
    thinker = LightningThinker(tmp_path)
    session = DuplexSession(thinker)
    result = session.tick(torch.ones(32, device="cuda"))
    assert result.hidden.shape == (128,) and torch.isfinite(result.hidden).all()
    backend = thinker.model
    try:
        backend.step(session.state, torch.zeros(128))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for CPU tensor passed to Lightning backend")
    clone = backend.clone_state(session.state)
    x = backend.embedding(TOKEN_AGENT_BOS)
    torch.testing.assert_close(x.cpu(), weights["emb.weight"][TOKEN_AGENT_BOS].half())
    actual = backend.step(session.state, x)
    expected = backend.step(clone, x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Exercise both Lightning backbones with Python acoustic conditioning and depth sampling.
    from pure_rwkv_v2.models.dual_delay_talker import DualDelayTalkerConfig, RWKV7DepthHead
    from pure_rwkv_v2.models.rwkv7_ear import RWKV7CausalEar, RWKV7EarConfig
    from pure_rwkv_v2.runtime.audio import LightningTalker, StreamingEar
    ear = RWKV7CausalEar(RWKV7EarConfig(n_layers=1, d_model=64, d_ffn=192, out_feat_dim=32),
                        dtype=torch.float32).cuda()
    encoder = StreamingEar(ear, lambda pcm: pcm.unfold(0, 400, 160)[:, :80])
    cfg = DualDelayTalkerConfig(thinker_d_model=128, num_codebooks=4, codebook_size=64)
    depth = RWKV7DepthHead(128, 64, 1, 192, 64, 4, 64, torch.float32).cuda()
    talker = LightningTalker(backend, cfg, torch.nn.Linear(128, 128).cuda(),
                             torch.randn(4, 64, 128, device="cuda"), depth)
    features = encoder.step(np.ones(1280, dtype=np.float32))
    assert features.shape == (32,) and torch.isfinite(features).all()
    codes = talker.step(12, session.tick(features).hidden)
    assert codes.shape == (1, 4) and (codes >= 0).all() and (codes < 64).all()


if __name__ == "__main__":
    import tempfile

    test_dual_clock_rollback_and_overlap()
    print("[PASS] test_dual_clock_rollback_and_overlap")
    test_python_web_audio()
    print("[PASS] test_python_web_audio")
    with tempfile.TemporaryDirectory() as td:
        test_stage2_export(Path(td))
    print("[PASS] test_stage2_export")
    print("\nALL_NATIVE_SESSION_TESTS_PASSED")
