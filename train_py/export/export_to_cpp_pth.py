"""Decrypt `RWKVPWE2` `.pth.enc` (`RWKVSFT1`, Zero-Pickle) & Invert Zero-Trust 4-Space Gauge Locally for C++ Export.

Security Guarantees (Runs 100% Locally on Your Private-Key Workstation):
  1. ZERO `pickle` / ZERO `weights_only=False` Deserialization:
     - Checkpoints pulled from the untrusted GPU server are parsed exclusively via `RWKVSFT1` safe-tensor
       framing inside `load_encrypted_safe_checkpoint`, eliminating any possibility of malicious server RCE
       against your local workstation.
  2. Verifies `RWKVPWE2` role-bound AES-256-GCM `AAD` (`thinker:*` vs `talker:*`) and `OAEP_LABEL_CKPT_V2`.
  3. Analytically inverts:
     - 4-space decoupled RWKV-7 Gauge (`cp_res`, `cp_val`, per-layer `cp_key_l`, per-layer `ffn_l`),
     - `147,456 -> 65,536` `pi`-weighted Dirichlet homophonic vocabulary (`0.000000` dither cancellation),
     - `AudioFeatureMorpher` `GL(512)` `(M_audio, c_audio)` folded into `AudioAdapter.{w1, b1}`,
     - `MimiCodebookMorpher` `(S_2048)^8` RVQ permutations on `talker_depth.pth`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch

from train_py.crypto.zero_trust_morph import (
    AudioFeatureMorpher,
    MimiCodebookMorpher,
    RWKV7GaugeAndVocabMorpher,
    generate_or_load_master_morph_secret,
)
from train_py.data.vault_io import (
    harden_process_memory,
    is_encrypted_pwe2_file,
    load_encrypted_safe_checkpoint,
)
from train_py.models.rwkv7_fla import VOCAB_SIZE_DEFAULT, RWKV7Backbone
from train_py.models.talker_depth import RWKV7MimiTalker, TalkerDepthConfig
from train_py.models.thinker_duplex import RWKV7DuplexThinker


def assert_cpp_bf16_base_contract(sd: Dict[str, torch.Tensor]) -> None:
    required = ["emb.weight", "blocks.0.ln0.weight", "blocks.0.ln0.bias", "ln_out.weight", "head.weight"]
    for req in required:
        if req not in sd:
            raise AssertionError(f"Exported base .pth missing required C++ key: {req}")
    if int(sd["emb.weight"].shape[0]) != VOCAB_SIZE_DEFAULT:
        raise AssertionError(
            f"C++ rwkv7_fast_v4 requires clean vocab_size={VOCAB_SIZE_DEFAULT}, got {sd['emb.weight'].shape[0]}"
        )
    for k, t in sd.items():
        if t.dtype != torch.bfloat16:
            raise AssertionError(f"C++ rwkv7_fast_v4 requires bfloat16 for {k}, got {t.dtype}")
        if not t.is_contiguous():
            raise AssertionError(f"C++ rwkv7_fast_v4 requires contiguous storage for {k}")


def _load_local_base_sd(
    base_pth: str,
    privkey: str,
    passin: str,
    expected_role: str,
) -> Dict[str, torch.Tensor]:
    if is_encrypted_pwe2_file(base_pth):
        sd, _ = load_encrypted_safe_checkpoint(
            base_pth,
            expected_role_tag=expected_role,
            local_privkey_pem=privkey,
            local_passin=passin,
        )
        return sd
    return torch.load(base_pth, map_location="cpu", weights_only=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe zero-pickle decrypt .pth.enc, un-morph & export C++ .pth")
    parser.add_argument("--mode", choices=["thinker", "talker"], required=True)
    parser.add_argument("--enc-ckpt", required=True, help="Input RWKVPWE2 .pth.enc from GPU server")
    parser.add_argument("--privkey", required=True, help="Local RSA-4096 private.pem")
    parser.add_argument("--passin", default="", help="Optional passphrase spec (`file:...` or `pass:...`)")
    parser.add_argument("--base-pth", required=True, help="Morphed base .pth.enc (or clean .pth with --morph-from-clean)")
    parser.add_argument("--pre-fold-enc", default="", help="Optional local Stage-1.5 .pth.enc to fold before --morph-from-clean")
    parser.add_argument("--clean-base-pth", default="", help="Optional clean BlinkDL .pth for block-0 dummy tensor roundtrip")
    parser.add_argument("--morph-key", required=True, help="Local ~/.duplex_keys/zero_trust_morph.key to invert 4-space gauge")
    parser.add_argument("--morph-from-clean", action="store_true", help="Morph --base-pth on the fly before loading PEFT")
    parser.add_argument("--thinker-n-layers", type=int, default=32)
    parser.add_argument("--out-base-pth", required=True, help="Output clean merged BF16 BlinkDL .pth for C++")
    parser.add_argument("--out-companion-pth", required=True, help="Output clean overlay/depth .pth for C++")
    parser.add_argument(
        "--require-gate-passed",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    harden_process_memory()
    allowed_roles = (
        ["thinker:s1", "thinker:s1_5", "thinker:s2"]
        if args.mode == "thinker"
        else ["talker:s3a", "talker:s3b"]
    )
    ckpt_tensors, ckpt_meta = load_encrypted_safe_checkpoint(
        args.enc_ckpt,
        local_privkey_pem=args.privkey,
        local_passin=args.passin,
        allowed_role_tags=allowed_roles,
    )

    secret = generate_or_load_master_morph_secret(args.morph_key)
    gauge_m = RWKV7GaugeAndVocabMorpher(secret)
    audio_m = AudioFeatureMorpher(secret)
    mimi_m = MimiCodebookMorpher(secret)
    ref_path = args.clean_base_pth or (args.base_pth if args.morph_from_clean and not is_encrypted_pwe2_file(args.base_pth) else "")
    clean_ref_sd = torch.load(ref_path, map_location="cpu", weights_only=True) if ref_path else None

    if args.mode == "thinker":
        if args.require_gate_passed and not ckpt_meta.get("gate_passed", False):
            raise RuntimeError(
                f"Refusing export: Thinker checkpoint {args.enc_ckpt} did NOT pass anti-deafening/duplex gate! "
                f"Recorded metrics: {ckpt_meta.get('metrics')}"
            )
        base_sd = _load_local_base_sd(args.base_pth, args.privkey, args.passin, "base_model:thinker")
        if args.pre_fold_enc:
            pf_tensors, pf_meta = load_encrypted_safe_checkpoint(
                args.pre_fold_enc,
                local_privkey_pem=args.privkey,
                local_passin=args.passin,
                allowed_role_tags=["thinker:s1", "thinker:s1_5"],
            )
            pf_bb = RWKV7Backbone.from_blinkdl_state_dict(
                base_sd,
                peft_mode=str(pf_meta.get("peft_mode", "lora")),
                peft_rank=int(pf_meta.get("peft_rank", 64)),
                peft_alpha=float(pf_meta.get("peft_alpha", 128.0)),
                train_control_tokens_only=True,
                dtype=torch.bfloat16,
            )
            pf_th = RWKV7DuplexThinker(
                backbone=pf_bb,
                audio_feat_dim=int(pf_meta.get("audio_feat_dim", 512)),
                adapter_hidden_dim=int(pf_meta.get("adapter_hidden_dim", 2048)),
            )
            pf_th.load_state_dict(pf_tensors, strict=False)
            base_sd, _ = pf_th.export_cpp_thinker_dicts()

        if args.morph_from_clean:
            morphed_sd, head_bias = gauge_m.morph_blinkdl_state_dict(base_sd)
            morphed_sd["zt.homophonic_head_bias"] = head_bias
            base_sd = morphed_sd

        backbone = RWKV7Backbone.from_blinkdl_state_dict(
            base_sd,
            peft_mode=str(ckpt_meta.get("peft_mode", "lora")),
            peft_rank=int(ckpt_meta.get("peft_rank", 64)),
            peft_alpha=float(ckpt_meta.get("peft_alpha", 128.0)),
            train_control_tokens_only=False,
            dtype=torch.bfloat16,
        )
        thinker = RWKV7DuplexThinker(
            backbone=backbone,
            audio_feat_dim=int(ckpt_meta.get("audio_feat_dim", 512)),
            adapter_hidden_dim=int(ckpt_meta.get("adapter_hidden_dim", 2048)),
        )
        thinker.load_state_dict(ckpt_tensors, strict=False)
        merged_base, slim_overlay = thinker.export_cpp_thinker_dicts()

        merged_base = gauge_m.unmorph_merged_blinkdl_state_dict(
            merged_base, clean_reference_base_sd=clean_ref_sd
        )
        slim_overlay = gauge_m.unmorph_thinker_overlay(
            slim_overlay,
            unmorphed_merged_base=merged_base,
            audio_morpher=audio_m,
            n_layers=backbone.dims.n_layers,
        )

        assert_cpp_bf16_base_contract(merged_base)
        Path(args.out_base_pth).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_companion_pth).parent.mkdir(parents=True, exist_ok=True)
        torch.save(merged_base, args.out_base_pth)
        torch.save(slim_overlay, args.out_companion_pth)
        print(
            f"[export_to_cpp_pth] Exported UN-MORPHED Thinker base -> {args.out_base_pth}\n"
            f"[export_to_cpp_pth] Exported UN-MORPHED AudioAdapter overlay -> {args.out_companion_pth}"
        )
    else:
        base_sd = _load_local_base_sd(args.base_pth, args.privkey, args.passin, "base_model:talker")
        if args.morph_from_clean:
            morphed_sd, head_bias = gauge_m.morph_blinkdl_state_dict(base_sd)
            morphed_sd["zt.homophonic_head_bias"] = head_bias
            base_sd = morphed_sd

        backbone = RWKV7Backbone.from_blinkdl_state_dict(
            base_sd,
            peft_mode="none",
            train_control_tokens_only=False,
            dtype=torch.bfloat16,
        )
        raw_cfg = ckpt_meta.get("cfg", {})
        clean_cfg = {}
        for k, v in raw_cfg.items():
            if k in TalkerDepthConfig.__dataclass_fields__:
                clean_cfg[k] = tuple(v) if k == "codebook_loss_weights" and isinstance(v, list) else v
        cfg = TalkerDepthConfig(**clean_cfg)
        talker = RWKV7MimiTalker(backbone=backbone, cfg=cfg)
        talker.load_state_dict(ckpt_tensors, strict=False)

        talker_base, depth_sd = talker.export_cpp_talker_dicts()
        talker_base = gauge_m.unmorph_merged_blinkdl_state_dict(
            talker_base, clean_reference_base_sd=clean_ref_sd
        )
        depth_sd = gauge_m.unmorph_talker_depth_dict(
            depth_sd,
            mimi_morpher=mimi_m,
            talker_d_model=backbone.dims.d_model,
            talker_n_layers=backbone.dims.n_layers,
            thinker_d_model=cfg.thinker_d_model,
            thinker_n_layers=args.thinker_n_layers,
        )

        assert_cpp_bf16_base_contract(talker_base)
        Path(args.out_base_pth).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_companion_pth).parent.mkdir(parents=True, exist_ok=True)
        torch.save(talker_base, args.out_base_pth)
        torch.save(depth_sd, args.out_companion_pth)
        print(
            f"[export_to_cpp_pth] Exported UN-MORPHED 0.4B Talker -> {args.out_base_pth}\n"
            f"[export_to_cpp_pth] Exported UN-MORPHED 4L Depth Head -> {args.out_companion_pth}"
        )


if __name__ == "__main__":
    main()
