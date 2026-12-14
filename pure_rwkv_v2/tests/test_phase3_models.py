#!/usr/bin/env python3
"""Phase 3 Pure-RWKV Model Timing, State Rollback & Training Data Pipeline Tests.

Covers:
  1. DualClockRWKV7Thinker: batch (prev_tool=None) vs single-step (prev_tool=TOKEN_TOOL_PAD) exact parity
  2. DualClockRWKV7Thinker: Clock-B immediate & mid-burst abort state rollback, token/hidden alignment,
     control-row masking, and top-p boundary
  3. DualDelayRWKV7Talker: DualDelayCodebookAligner streaming alignment + cross-window carry_raw_codes parity
  4. run_local_hybrid_thinker: barge-in audio feature preservation & EOS timing preservation
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "pure_rwkv_v2")):
    if p not in sys.path:
        sys.path.insert(0, p)


def test_dual_clock_thinker_parity_rollback_and_masking() -> None:
    from pure_rwkv_v2.models.dual_clock_thinker import DualClockRWKV7Thinker
    from pure_rwkv_v2.models.init_utils import init_rwkv7_scratch_weights_
    from train_py.models.rwkv7_fla import (
        TOKEN_AGENT_BOS,
        TOKEN_DUPLEX_SIL,
        TOKEN_TOOL_PAD,
        RWKV7Backbone,
        RWKV7Dims,
    )

    torch.manual_seed(7)
    dims = RWKV7Dims(vocab_size=65536, d_model=128, n_layers=2, d_ffn=384, head_size=64)
    bb = init_rwkv7_scratch_weights_(RWKV7Backbone(dims, dtype=torch.float32)).eval()
    thinker = DualClockRWKV7Thinker(bb, audio_feat_dim=64, adapter_hidden_dim=128).eval()

    # 1. Batch (prev_tool=None) vs single-step (prev_tool=TOKEN_TOOL_PAD) exact parity
    st0 = thinker.init_state(1)
    ear = torch.zeros(1, 1, 64)
    pt = torch.tensor([[TOKEN_DUPLEX_SIL]], dtype=torch.long)
    logits_batch, h_batch, st_batch, _ = thinker.forward_clock_a(
        ear, pt, prev_tool_tokens=None, state=st0, apply_text_dropout=False, force_recurrent_ref=True
    )
    res_step = thinker.step_clock_a_80ms(
        ear, TOKEN_DUPLEX_SIL, st0, prev_tool_token=TOKEN_TOOL_PAD, temperature=0.0, force_recurrent_ref=True
    )
    h_diff = float((h_batch - res_step.post_ln_hidden).abs().max().item())
    wkv_diff = float((st_batch.wkv_state - res_step.next_state.wkv_state).abs().max().item())
    assert h_diff < 1e-5 and wkv_diff < 1e-5, f"PAD parity broken: h_diff={h_diff}, wkv_diff={wkv_diff}"

    # 2. Immediate abort must NOT mutate or advance state by seed_tokens
    st_before = thinker.clone_state(res_step.next_state)
    toks_imm, hids_imm, st_imm, ab_imm = thinker.burst_decode_clock_b(
        [10, 20, 30], st_before, max_tokens=5, abort_check=lambda: True
    )
    assert ab_imm is True and toks_imm == [] and hids_imm == []
    assert float((st_imm.wkv_state - st_before.wkv_state).abs().max().item()) == 0.0

    # 3. Mid-burst abort rolls back to pre-burst snapshot AND aligns len(toks) == len(hids)
    calls = {"n": 0}

    def _abort_after_2() -> bool:
        calls["n"] += 1
        return calls["n"] > 3  # 1 pre-check + 2 token steps -> abort on 3rd token

    toks_mid, hids_mid, st_mid, ab_mid = thinker.burst_decode_clock_b(
        [10, 20], st_before, max_tokens=10, temperature=0.0, abort_check=_abort_after_2
    )
    assert ab_mid is True
    assert len(toks_mid) == len(hids_mid) == 2, f"Expected 2 aligned tokens/hiddens, got {len(toks_mid)}/{len(hids_mid)}"
    assert float((st_mid.wkv_state - st_before.wkv_state).abs().max().item()) == 0.0

    # 4. Control-row masking prevents spurious <|agent_bos|> (65531) in Clock B text mode
    with torch.no_grad():
        thinker.backbone.head.weight[TOKEN_AGENT_BOS].fill_(10.0)
        thinker.backbone.head.weight[42].fill_(0.5)
    toks_clean, _, _, _ = thinker.burst_decode_clock_b(
        [10], st_before, max_tokens=3, temperature=0.0, mask_control_tokens=True
    )
    assert TOKEN_AGENT_BOS not in toks_clean, f"Control token leaked into Clock B: {toks_clean}"

    # 5. Top-p boundary parity with C++
    lg = torch.full((10,), -1e9)
    lg[0] = math.log(0.60)
    lg[1] = math.log(0.35)
    lg[2] = math.log(0.05)
    torch.manual_seed(0)
    picks = {thinker._sample_token(lg, temperature=1.0, top_p=0.90) for _ in range(50)}
    assert 0 in picks and 1 in picks and 2 not in picks, f"Bad top-p picks: {picks}"
    print("[PASS] test_dual_clock_thinker_parity_rollback_and_masking")


def test_dual_delay_talker_aligner_and_cross_window_shift() -> None:
    from pure_rwkv_v2.models.dual_delay_talker import DualDelayCodebookAligner, apply_dual_delay_targets

    # 1. Cross-window shift: 8 frames x 2 codebooks split into 4 + 4 with carry_raw_codes
    raw = torch.arange(1, 17, dtype=torch.long).reshape(1, 8, 2)
    full_shifted = apply_dual_delay_targets(raw, acoustic_delay_frames=2, semantic_lead_frames=1)
    assert int((full_shifted >= 0).sum().item()) == 11

    c0 = apply_dual_delay_targets(raw[:, :4, :], acoustic_delay_frames=2, semantic_lead_frames=1)
    c1 = apply_dual_delay_targets(
        raw[:, 4:, :],
        acoustic_delay_frames=2,
        semantic_lead_frames=1,
        carry_raw_codes=raw[:, 1:4, :],  # last d1=3 frames of chunk 0
    )
    chunked = torch.cat([c0, c1], dim=1)
    assert int((chunked >= 0).sum().item()) == 11, f"Lost targets across chunk boundary: {int((chunked >= 0).sum().item())}"
    assert torch.equal(chunked, full_shifted), "Cross-window dual-delay targets do not match unchunked!"

    # 2. Streaming DualDelayCodebookAligner reconstructs exact raw frames 0..4 from steps 3..7
    aligner = DualDelayCodebookAligner(acoustic_delay_frames=2, semantic_lead_frames=1)
    emitted = []
    for t in range(8):
        out = aligner.push(full_shifted[0, t])
        if t < 3:
            assert out is None, f"Step {t} should be warmup None, got {out}"
        else:
            assert out is not None
            emitted.append(out)
    assert len(emitted) == 5
    reconstructed = torch.stack(emitted, dim=0)
    assert torch.equal(reconstructed, raw[0, :5]), f"Aligned mismatch:\n{reconstructed}\nvs\n{raw[0, :5]}"

    # Reset clears FIFO cleanly
    aligner.reset()
    assert aligner.push(full_shifted[0, 0]) is None
    print("[PASS] test_dual_delay_talker_aligner_and_cross_window_shift")


def test_hybrid_barge_in_preserves_audio_and_eos_timing() -> None:
    from train_py.models.rwkv7_fla import TOKEN_AGENT_BOS, TOKEN_AGENT_EOS, TOKEN_DUPLEX_SIL
    from train_py.run_local_hybrid_thinker import TimelineSample, convert_sample_to_contiguous_rwkv_turns

    # Exact 8-frame scenario: SIL, BOS, tok, SIL, tok, SIL, SIL, EOS
    # User starts interrupting at frames 4..7 (active non-zero features); frames 0..3 are quiet floor
    feats = np.zeros((8, 512), dtype=np.float16)
    feats[4:8] = 1.0  # active user barge-in audio
    tgt = np.array(
        [TOKEN_DUPLEX_SIL, TOKEN_AGENT_BOS, 100, TOKEN_DUPLEX_SIL, 200, TOKEN_DUPLEX_SIL, TOKEN_DUPLEX_SIL, TOKEN_AGENT_EOS],
        dtype=np.int32,
    )
    prev = np.concatenate([[TOKEN_DUPLEX_SIL], tgt[:-1]]).astype(np.int32)
    w = np.ones(8, dtype=np.float32)
    sample = TimelineSample(feats_fp16=feats, prev_tokens=prev, target_tokens=tgt, weights=w)

    out = convert_sample_to_contiguous_rwkv_turns(sample, is_s1_asr=False)
    # EOS must remain at frame 7 (NOT shifted early to frame 4 before barge-in!)
    assert int(out.target_tokens[7]) == TOKEN_AGENT_EOS, f"EOS shifted prematurely: {out.target_tokens.tolist()}"
    assert int(out.target_tokens[4]) != TOKEN_AGENT_EOS
    # Active user barge-in audio in frames 4..7 must NOT be zeroed out!
    assert float(np.abs(out.feats_fp16[4:8]).min()) > 0.5, "Barge-in audio features were erroneously zeroed!"
    print("[PASS] test_hybrid_barge_in_preserves_audio_and_eos_timing")


if __name__ == "__main__":
    test_dual_clock_thinker_parity_rollback_and_masking()
    test_dual_delay_talker_aligner_and_cross_window_shift()
    test_hybrid_barge_in_preserves_audio_and_eos_timing()
    print("\nALL_PHASE3_MODEL_TESTS_PASSED")
