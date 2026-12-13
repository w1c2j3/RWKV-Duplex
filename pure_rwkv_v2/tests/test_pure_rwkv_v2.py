#!/usr/bin/env python3
"""End-to-End Automated Verification Suite for Pure-RWKV 2.0 Architectures.

Verifies:
  1. `RWKV7CausalEar` strict causality (zero future leakage), streaming vs batched parity, & distillation backward pass.
  2. `DualClockRWKV7Thinker` Clock-A (12.5Hz) + Clock-B (ear=0 burst) shared-state continuity & mid-burst barge-in abort.
  3. `DualDelayRWKV7Talker` + 4L `RWKV7DepthHead` dual-delay shift, 3s speaker prompt prefill, training backward, & 80ms step.
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch

PURE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PURE_ROOT.parent
for p in (str(REPO_ROOT), str(PURE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from pure_rwkv_v2.models.dual_clock_thinker import DualClockRWKV7Thinker  # noqa: E402
from pure_rwkv_v2.models.dual_delay_talker import (  # noqa: E402
    DualDelayRWKV7Talker,
    DualDelayTalkerConfig,
    apply_dual_delay_targets,
)
from pure_rwkv_v2.models.init_utils import init_rwkv7_scratch_weights_  # noqa: E402
from pure_rwkv_v2.models.rwkv7_ear import RWKV7CausalEar, RWKV7EarConfig  # noqa: E402
from train_py.models.rwkv7_fla import RWKV7Backbone, RWKV7Dims  # noqa: E402


def test_rwkv7_ear_causality_and_streaming() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ear = RWKV7CausalEar(RWKV7EarConfig(n_layers=2, d_model=128, d_ffn=384, out_feat_dim=64), dtype=torch.float32).to(dev)
    ear.eval()

    mel_a = torch.randn(1, 32, 80, device=dev)  # 4 frames @ 12.5 Hz
    mel_b = mel_a.clone()
    mel_b[:, 16:, :] = torch.randn(1, 16, 80, device=dev)  # Perturb ONLY future frames (frames 2,3)

    with torch.no_grad():
        out_a, _, _ = ear(mel_a, force_recurrent_ref=True)
        out_b, _, _ = ear(mel_b, force_recurrent_ref=True)
        causal_diff = (out_a[:, :2, :] - out_b[:, :2, :]).abs().max().item()
        assert causal_diff < 1e-5, f"Causality violated! diff={causal_diff}"

        # Streaming 1-frame-at-a-time parity (8 mel frames per 80ms tick)
        st = ear.init_state(1, dev, dtype=torch.float32)
        stream_outs = []
        for t in range(4):
            y_t, st, _ = ear(mel_a[:, t * 8 : (t + 1) * 8, :], state=st, force_recurrent_ref=True)
            stream_outs.append(y_t)
        out_stream = torch.cat(stream_outs, dim=1)
        stream_diff = (out_a - out_stream).abs().max().item()
        assert stream_diff < 1e-4, f"Streaming parity drift! diff={stream_diff}"

    # Distillation loss backward check
    ear.train()
    pred, _, _ = ear(mel_a, force_recurrent_ref=True)
    teacher = torch.randn_like(pred)
    loss, m = ear.distillation_loss(pred, teacher)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in ear.parameters())
    print(f"[PASS] RWKV7CausalEar: causal_diff={causal_diff:.2e}, stream_diff={stream_diff:.2e}, distill_loss={m['distill_loss']:.4f}")


def test_dual_clock_thinker() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dims = RWKV7Dims(vocab_size=65536, d_model=128, n_layers=2, d_ffn=384, head_size=64)
    bb = init_rwkv7_scratch_weights_(RWKV7Backbone(dims, dtype=torch.float32))
    thinker = DualClockRWKV7Thinker(bb, audio_feat_dim=64, adapter_hidden_dim=128).to(dev)
    thinker.eval()

    st = thinker.init_state(1, device=dev)
    ear_f = torch.randn(1, 1, 64, device=dev)
    r1 = thinker.step_clock_a_80ms(ear_f, 65530, st)
    assert r1.post_ln_hidden.shape == (1, 1, 128)

    # Burst Clock B with barge-in abort after 3 tokens (1 pre-prefill check + 3 token checks)
    calls = [0]
    def _abort() -> bool:
        calls[0] += 1
        return calls[0] > 4

    btoks, bhids, st2, aborted = thinker.burst_decode_clock_b([12, 34], r1.next_state, max_tokens=16, abort_check=_abort)
    assert aborted is True and len(btoks) == 3 and len(bhids) == 3, f"Expected abort at 3 tokens, got {len(btoks)} aborted={aborted}"
    # Rolled back cleanly to pre-burst committed state!
    assert float((st2.wkv_state - r1.next_state.wkv_state).abs().max().item()) == 0.0
    # Seamless return to Clock A on rolled-back state!
    r2 = thinker.step_clock_a_80ms(ear_f, 65530, st2)
    assert r2.clock_mode == "clock_a_12p5hz"
    print(f"[PASS] DualClockRWKV7Thinker: Clock-A -> Burst(aborted@3) -> Clock-A seamless state handoff OK")


def test_dual_delay_talker_and_rwkv_depth() -> None:
    torch.manual_seed(99)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    raw = torch.arange(1, 1 + 1 * 6 * 16).reshape(1, 6, 16)
    shifted = apply_dual_delay_targets(raw, acoustic_delay_frames=2, semantic_lead_frames=1)
    assert (shifted[0, :2, 0] == -1).all() and (shifted[0, 2:, 0] == raw[0, :4, 0]).all()
    assert (shifted[0, :3, 1:] == -1).all() and (shifted[0, 3:, 1:] == raw[0, :3, 1:]).all()

    dims = RWKV7Dims(vocab_size=65536, d_model=128, n_layers=2, d_ffn=384, head_size=64)
    cfg = DualDelayTalkerConfig(
        thinker_d_model=128,
        depth_d_model=128,
        depth_n_layers=4,
        depth_d_ffn=384,
        num_codebooks=16,
        codebook_size=256,
        acoustic_delay_frames=2,
        semantic_lead_frames=1,
    )
    bb = init_rwkv7_scratch_weights_(RWKV7Backbone(dims, dtype=torch.float32))
    talker = DualDelayRWKV7Talker(bb, cfg).to(dev)
    talker.train()
    txt = torch.randint(1, 1000, (2, 8), device=dev)
    codes = torch.randint(0, 256, (2, 8, 16), device=dev)
    th = torch.randn(2, 8, 128, device=dev)
    loss, met, _ = talker(txt, codes, thinker_hidden=th, force_recurrent_ref=True)
    loss.backward()
    assert loss.item() > 0.0 and talker.proj.weight.grad is not None

    talker.eval()
    sp_st, last_c = talker.prefill_speaker_prompt(torch.randint(0, 256, (1, 6, 16), device=dev))
    out_c, _ = talker.step_80ms(42, last_c, sp_st, thinker_hidden=torch.randn(1, 1, 128, device=dev))
    assert out_c.shape == (1, 16)
    print(f"[PASS] DualDelayRWKV7Talker + 4L RWKV Depth: dual-delay verified, loss={met['rvq_loss']:.4f}, 80ms step={tuple(out_c.shape)}")


if __name__ == "__main__":
    test_rwkv7_ear_causality_and_streaming()
    test_dual_clock_thinker()
    test_dual_delay_talker_and_rwkv_depth()
    print("ALL_PURE_RWKV_V2_UNIT_TESTS_PASSED")
