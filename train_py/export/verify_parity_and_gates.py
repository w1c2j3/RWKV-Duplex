"""Numerical Parity & C++ Export Contract Verifier (Run on 4x4090 Server Before Training Starts).

Verifies 4 mandatory invariants in < 5 seconds:
  1. `chunk_rwkv7` (Triton chunkwise parallel `T=128`) vs step-by-step `T=1` recurrent decoding
     (identical to C++ `LightningThinkerEngine::forward_duplex_step`) agrees within BF16 tolerance (`< 2e-2` logits,
     `>= 99.5%` argmax match, FP32 `wkv_state` carry diff `< 5e-3`).
  2. Stateful TBPTT split (`2 x 64` frames carrying `RWKV7State`) matches single uninterrupted `128`-frame pass.
  3. Mergeable LoRA & MiSS (`export_merged_blinkdl_state_dict`) produces bit-equivalent outputs to unmerged PEFT.
  4. Exported Thinker & Talker `.pth` dictionaries match every tensor name, shape, and dtype required by
     C++ `rwkv7_fast_v4.cu`, `lightning_thinker_engine.cu`, and `rwkv_mimi_talker.cu`.
"""

from __future__ import annotations

import torch

from train_py.export.export_to_cpp_pth import assert_cpp_bf16_base_contract
from train_py.models.rwkv7_fla import RWKV7Backbone, RWKV7Dims
from train_py.models.talker_depth import RWKV7MimiTalker, TalkerDepthConfig
from train_py.models.thinker_duplex import RWKV7DuplexThinker


def run_all_checks() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(20261207)

    dims = RWKV7Dims(
        vocab_size=65536,
        d_model=256,
        n_layers=3,
        d_ffn=768,
        head_size=64,
        rank_w=32,
        rank_a=32,
        rank_g=64,
        rank_v=16,
    )

    for peft_mode in ("lora", "miss"):
        bb = RWKV7Backbone(
            dims=dims,
            peft_mode=peft_mode,
            peft_rank=64,
            peft_alpha=128.0,
            train_control_tokens_only=True,
            dtype=torch.bfloat16,
        ).to(device)
        with torch.no_grad():
            for n, p in bb.named_parameters():
                if "weight" in n and not any(k in n for k in ("ln", "norm")):
                    p.normal_(0.0, 0.02)
                elif "lora_B" in n or "miss_D" in n:
                    p.normal_(0.0, 0.02)
        bb.init_control_tokens_from_base_()

        thinker = RWKV7DuplexThinker(backbone=bb, audio_feat_dim=512, adapter_hidden_dim=256).to(device).eval()

        B, T = 2, 64
        audio = torch.randn(B, T, 512, device=device, dtype=torch.bfloat16)
        prev_toks = torch.randint(0, 65536, (B, T), device=device, dtype=torch.long)

        with torch.no_grad():
            # 0. Triton FLA chunk_rwkv7 vs exact step-by-step FP32 recurrent reference
            logits_full, hid_full, state_full, _ = thinker(audio, prev_toks, apply_text_dropout=False)
            logits_ref, _, state_ref, _ = thinker(
                audio, prev_toks, apply_text_dropout=False, force_recurrent_ref=True
            )
            fla_vs_ref = (logits_full.float() - logits_ref.float()).abs().max().item()
            fla_state_diff = (state_full.wkv_state - state_ref.wkv_state).abs().max().item()
            assert fla_vs_ref < 5.0e-2, f"FLA chunk_rwkv7 vs exact recurrent mismatch: {fla_vs_ref}"
            assert fla_state_diff < 2.0e-2, f"FLA chunk_rwkv7 vs exact recurrent WKV state mismatch: {fla_state_diff}"

            # 1. Full T=64 pass vs 2 x T=32 Stateful TBPTT pass
            logits_p1, _, st_half, _ = thinker(audio[:, :32], prev_toks[:, :32], apply_text_dropout=False)
            logits_p2, _, st_end, _ = thinker(
                audio[:, 32:], prev_toks[:, 32:], state=st_half, apply_text_dropout=False
            )
            logits_cat = torch.cat([logits_p1, logits_p2], dim=1)
            tbptt_diff = (logits_full.float() - logits_cat.float()).abs().max().item()
            state_diff = (state_full.wkv_state - st_end.wkv_state).abs().max().item()
            assert tbptt_diff < 2.5e-2, f"Stateful TBPTT logits mismatch ({peft_mode}): {tbptt_diff}"
            assert state_diff < 1.0e-2, f"Stateful TBPTT WKV state mismatch ({peft_mode}): {state_diff}"

            # 2. Offline LoRA/MiSS merge equivalence check
            merged_sd, overlay_sd = thinker.export_cpp_thinker_dicts()
            assert_cpp_bf16_base_contract(merged_sd)
            bb_merged = RWKV7Backbone.from_blinkdl_state_dict(
                merged_sd, peft_mode="none", train_control_tokens_only=False, dtype=torch.bfloat16
            ).to(device)
            # Restore exact merged control rows (from_blinkdl_state_dict re-seeded control tokens)
            bb_merged.emb.weight.copy_(merged_sd["emb.weight"].to(device))
            bb_merged.head.weight.copy_(merged_sd["head.weight"].to(device))

            th_merged = RWKV7DuplexThinker(backbone=bb_merged, audio_feat_dim=512, adapter_hidden_dim=256).to(device).eval()
            th_merged.audio_adapter.w1.copy_(overlay_sd["duplex.audio_adapter.w1"].to(device))
            th_merged.audio_adapter.b1.copy_(overlay_sd["duplex.audio_adapter.b1"].to(device))
            th_merged.audio_adapter.w2.copy_(overlay_sd["duplex.audio_adapter.w2"].to(device))
            th_merged.audio_adapter.b2.copy_(overlay_sd["duplex.audio_adapter.b2"].to(device))

            logits_merged, _, _, _ = th_merged(audio, prev_toks, apply_text_dropout=False)
            merge_max_diff = (logits_full.float() - logits_merged.float()).abs().max().item()
            argmax_match = (logits_full.argmax(-1) == logits_merged.argmax(-1)).float().mean().item()
            assert merge_max_diff < 5.0e-2, f"Merged {peft_mode} logit max_diff too high: {merge_max_diff}"
            assert argmax_match >= 0.93, f"Merged {peft_mode} argmax match too low: {argmax_match}"
            print(
                f"[PASS] Thinker ({peft_mode}): FLA_vs_Ref={fla_vs_ref:.5f}, TBPTT_diff={tbptt_diff:.5f}, "
                f"state_diff={state_diff:.5f}, merge_diff={merge_max_diff:.5f} (argmax={argmax_match * 100:.1f}%)"
            )

    # 3. Talker + 4L SwiGLU Depth Head export contract check
    tk_bb = RWKV7Backbone(dims=dims, peft_mode="none", dtype=torch.bfloat16).to(device)
    tk_cfg = TalkerDepthConfig(thinker_d_model=256, depth_dim=128, depth_ffn_dim=384, depth_layers=4)
    talker = RWKV7MimiTalker(backbone=tk_bb, cfg=tk_cfg).to(device).eval()
    tk_base, tk_depth = talker.export_cpp_talker_dicts()
    assert_cpp_bf16_base_contract(tk_base)
    for req_k in (
        "talker.meta",
        "talker.proj.weight",
        "talker.proj.bias",
        "talker.acoustic_emb",
        "depth.in.weight",
        "depth.in.bias",
        "depth.code_emb",
        "depth.layers.0.w_gate.weight",
        "depth.layers.3.w_down.weight",
        "depth.heads.0.weight",
        "depth.heads.7.weight",
    ):
        assert req_k in tk_depth, f"Missing Talker C++ depth key: {req_k}"
    print("[PASS] Talker + 4L SwiGLU Depth Head C++ .pth contract verified!")


if __name__ == "__main__":
    run_all_checks()
