"""Safetensors Exporter & Contract Validator for `RwkvCausalEar` (`rwkv7_causal_ear_v1`).

Exports `rwkv7_ear_bilingual.safetensors` matching the C++ CUDA backend 100% bit-for-bit:
  - `ear.arch_version`: F32 `[4]` = `[1.0, 12.0, 768.0, 64.0]`
  - `frontend.window` F32 `[400]`, `frontend.mel_banks` F32 `[80, 257]`,
    `frontend.cmvn_neg_mean` F32 `[560]`, `frontend.cmvn_inv_std` F32 `[560]`
  - `stem.fc1.weight` BF16 `[768, 1680]`, `stem.fc1.bias` F32 `[768]`,
    `stem.fc2.weight` BF16 `[768, 768]`, `stem.fc2.bias` F32 `[768]`
  - `blocks.0.ln0.{weight,bias}` F32 `[768]`
  - All 12 `blocks.{l}.*`:
      F32 `[768]`: `ln1.{weight,bias}`, `ln2.{weight,bias}`, `att.x_{r,w,k,v,a,g}`,
                   `att.w0`, `att.a0`, `att.v0` (`l>=1`), `att.k_k`, `att.k_a`,
                   `att.ln_x.{weight,bias}`, `ffn.x_k`
      F32 `[12, 64]`: `att.r_k`
      BF16: `att.w1`, `att.w2`, `att.a1`, `att.a2`, `att.g1`, `att.g2`,
            `att.v1` (`l>=1`), `att.v2` (`l>=1`),
            `att.{receptance,key,value,output}.weight`, `ffn.{key,value}.weight`
  - `ln_out.{weight,bias}` F32 `[768]`
  - `head_acoustic.weight` BF16 `[512, 768]`, `head_acoustic.bias` F32 `[512]`
  - `head_prefix.weight` BF16 `[1024, 768]`, `head_prefix.bias` F32 `[1024]`
  - Optional `ctc.weight` BF16 `[25055, 512]`, `ctc.bias` F32 `[25055]`
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Tuple

import safetensors
import safetensors.torch
import torch

from .model import EarConfig, RwkvCausalEar


def build_ear_safetensors_dict(
    ear: RwkvCausalEar,
    include_ctc: bool = True,
) -> "OrderedDict[str, torch.Tensor]":
    """Convert `RwkvCausalEar` (unwrapped module) into exact F32/BF16 safetensors dictionary."""
    raw_ear: RwkvCausalEar = ear.module if hasattr(ear, "module") else ear  # type: ignore[assignment]
    cfg = raw_ear.cfg
    C = cfg.n_embd
    H = cfg.n_head
    N = cfg.head_size

    out: "OrderedDict[str, torch.Tensor]" = OrderedDict()

    def _f32(t: torch.Tensor, expected_shape: Tuple[int, ...], name: str) -> torch.Tensor:
        res = t.detach().cpu().to(torch.float32)
        if res.numel() == torch.Size(expected_shape).numel() and tuple(res.shape) != expected_shape:
            res = res.reshape(expected_shape)
        if tuple(res.shape) != expected_shape:
            raise ValueError(f"Export shape mismatch for {name}: got {tuple(res.shape)}, expected {expected_shape}")
        return res.contiguous()

    def _bf16(t: torch.Tensor, expected_shape: Tuple[int, ...], name: str) -> torch.Tensor:
        res = t.detach().cpu().to(torch.bfloat16)
        if tuple(res.shape) != expected_shape:
            raise ValueError(f"Export shape mismatch for {name}: got {tuple(res.shape)}, expected {expected_shape}")
        return res.contiguous()

    # 1. Architecture header
    out["ear.arch_version"] = torch.tensor(
        [1.0, float(cfg.n_layer), float(C), float(N)],
        dtype=torch.float32,
    )

    # 2. Kaldi LFR(7, 6) + CMVN frontend
    out["frontend.window"] = _f32(raw_ear.frontend.window, (400,), "frontend.window")
    out["frontend.mel_banks"] = _f32(raw_ear.frontend.mel_banks, (80, 257), "frontend.mel_banks")
    out["frontend.cmvn_neg_mean"] = _f32(raw_ear.frontend.cmvn_neg_mean, (cfg.lfr_dim,), "frontend.cmvn_neg_mean")
    out["frontend.cmvn_inv_std"] = _f32(raw_ear.frontend.cmvn_inv_std, (cfg.lfr_dim,), "frontend.cmvn_inv_std")

    # 3. Causal 3-Frame Stem
    out["stem.fc1.weight"] = _bf16(raw_ear.stem.fc1.weight, (C, cfg.stem_in_dim), "stem.fc1.weight")
    out["stem.fc1.bias"] = _f32(raw_ear.stem.fc1.bias, (C,), "stem.fc1.bias")
    out["stem.fc2.weight"] = _bf16(raw_ear.stem.fc2.weight, (C, C), "stem.fc2.weight")
    out["stem.fc2.bias"] = _f32(raw_ear.stem.fc2.bias, (C,), "stem.fc2.bias")

    # 4. Block 0 pre-LayerNorm
    out["blocks.0.ln0.weight"] = _f32(raw_ear.blocks[0].ln0.weight, (C,), "blocks.0.ln0.weight")
    out["blocks.0.ln0.bias"] = _f32(raw_ear.blocks[0].ln0.bias, (C,), "blocks.0.ln0.bias")

    # 5. All 12 RWKV-7 blocks
    for l_idx, blk in enumerate(raw_ear.blocks):
        p = f"blocks.{l_idx}."
        out[p + "ln1.weight"] = _f32(blk.ln1.weight, (C,), p + "ln1.weight")
        out[p + "ln1.bias"] = _f32(blk.ln1.bias, (C,), p + "ln1.bias")
        out[p + "ln2.weight"] = _f32(blk.ln2.weight, (C,), p + "ln2.weight")
        out[p + "ln2.bias"] = _f32(blk.ln2.bias, (C,), p + "ln2.bias")

        att = blk.att
        for xk in ("x_r", "x_w", "x_k", "x_v", "x_a", "x_g"):
            out[p + f"att.{xk}"] = _f32(getattr(att, xk), (C,), p + f"att.{xk}")

        out[p + "att.w0"] = _f32(att.w0, (C,), p + "att.w0")
        out[p + "att.w1"] = _bf16(att.w1, (C, cfg.d_decay), p + "att.w1")
        out[p + "att.w2"] = _bf16(att.w2, (cfg.d_decay, C), p + "att.w2")

        out[p + "att.a0"] = _f32(att.a0, (C,), p + "att.a0")
        out[p + "att.a1"] = _bf16(att.a1, (C, cfg.d_iclr), p + "att.a1")
        out[p + "att.a2"] = _bf16(att.a2, (cfg.d_iclr, C), p + "att.a2")

        if l_idx >= 1:
            out[p + "att.v0"] = _f32(att.v0, (C,), p + "att.v0")
            out[p + "att.v1"] = _bf16(att.v1, (C, cfg.d_val), p + "att.v1")
            out[p + "att.v2"] = _bf16(att.v2, (cfg.d_val, C), p + "att.v2")

        out[p + "att.g1"] = _bf16(att.g1, (C, cfg.d_gate), p + "att.g1")
        out[p + "att.g2"] = _bf16(att.g2, (cfg.d_gate, C), p + "att.g2")

        out[p + "att.k_k"] = _f32(att.k_k, (C,), p + "att.k_k")
        out[p + "att.k_a"] = _f32(att.k_a, (C,), p + "att.k_a")
        out[p + "att.r_k"] = _f32(att.r_k, (H, N), p + "att.r_k")

        out[p + "att.receptance.weight"] = _bf16(att.receptance.weight, (C, C), p + "att.receptance.weight")
        out[p + "att.key.weight"] = _bf16(att.key.weight, (C, C), p + "att.key.weight")
        out[p + "att.value.weight"] = _bf16(att.value.weight, (C, C), p + "att.value.weight")
        out[p + "att.output.weight"] = _bf16(att.output.weight, (C, C), p + "att.output.weight")

        out[p + "att.ln_x.weight"] = _f32(att.ln_x.weight, (C,), p + "att.ln_x.weight")
        out[p + "att.ln_x.bias"] = _f32(att.ln_x.bias, (C,), p + "att.ln_x.bias")

        ffn = blk.ffn
        out[p + "ffn.x_k"] = _f32(ffn.x_k, (C,), p + "ffn.x_k")
        out[p + "ffn.key.weight"] = _bf16(ffn.key.weight, (cfg.d_ffn, C), p + "ffn.key.weight")
        out[p + "ffn.value.weight"] = _bf16(ffn.value.weight, (C, cfg.d_ffn), p + "ffn.value.weight")

    # 6. Output LayerNorm & Projection Heads
    out["ln_out.weight"] = _f32(raw_ear.ln_out.weight, (C,), "ln_out.weight")
    out["ln_out.bias"] = _f32(raw_ear.ln_out.bias, (C,), "ln_out.bias")

    out["head_acoustic.weight"] = _bf16(
        raw_ear.head_acoustic.weight, (cfg.acoustic_dim, C), "head_acoustic.weight"
    )
    out["head_acoustic.bias"] = _f32(raw_ear.head_acoustic.bias, (cfg.acoustic_dim,), "head_acoustic.bias")

    out["head_prefix.weight"] = _bf16(
        raw_ear.head_prefix.weight, (cfg.prefix_dim, C), "head_prefix.weight"
    )
    out["head_prefix.bias"] = _f32(raw_ear.head_prefix.bias, (cfg.prefix_dim,), "head_prefix.bias")

    # 7. Optional 25,055-vocab CTC head
    if include_ctc and raw_ear.aux_ctc_head is not None:
        out["ctc.weight"] = _bf16(
            raw_ear.aux_ctc_head.weight,
            (cfg.ctc_vocab_size, cfg.acoustic_dim),
            "ctc.weight",
        )
        out["ctc.bias"] = _f32(raw_ear.aux_ctc_head.bias, (cfg.ctc_vocab_size,), "ctc.bias")

    return out


def export_ear_to_safetensors(
    ear: RwkvCausalEar,
    output_path: str | Path,
    include_ctc: bool = True,
    metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """Export `RwkvCausalEar` to `rwkv7_ear_bilingual.safetensors` and verify schema."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tensors = build_ear_safetensors_dict(ear, include_ctc=include_ctc)

    raw_ear: RwkvCausalEar = ear.module if hasattr(ear, "module") else ear  # type: ignore[assignment]
    meta = {
        "format": "rwkv7_causal_ear_v1",
        "arch": f"rwkv7-{raw_ear.cfg.n_layer}L-{raw_ear.cfg.n_embd}D",
    }
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    safetensors.torch.save_file(tensors, str(out_p), metadata=meta)
    validate_ear_safetensors(out_p, expect_ctc=include_ctc and (getattr(raw_ear, "aux_ctc_head", None) is not None))
    return out_p


def validate_ear_safetensors(
    safetensors_path: str | Path,
    expect_ctc: Optional[bool] = None,
) -> Dict[str, int]:
    """Strictly validate every tensor name, shape, and dtype (`F32` / `BF16`) against `rwkv7_causal_ear_v1`."""
    p = Path(safetensors_path)
    with safetensors.safe_open(str(p), framework="pt", device="cpu") as f:
        actual_keys = set(f.keys())
        if "ear.arch_version" not in actual_keys:
            raise AssertionError(f"Missing ear.arch_version in {p}")
        arch = f.get_tensor("ear.arch_version")
        arch_list = arch.tolist()
        if len(arch_list) != 4 or int(round(arch_list[0])) != 1:
            raise AssertionError(f"Invalid ear.arch_version: {arch_list}")
        n_layer = int(round(arch_list[1]))
        C = int(round(arch_list[2]))
        N = int(round(arch_list[3]))
        if n_layer < 1 or n_layer > 128 or N != 64 or C < 64 or (C % 64) != 0:
            raise AssertionError(f"Invalid ear.arch_version dims: {arch_list}")
        H = C // N
        d_ffn = int(f.get_tensor("blocks.0.ffn.key.weight").shape[0])
        d_decay = int(f.get_tensor("blocks.0.att.w1").shape[1])
        d_iclr = int(f.get_tensor("blocks.0.att.a1").shape[1])
        d_val = int(f.get_tensor("blocks.1.att.v1").shape[1]) if n_layer > 1 else 32
        d_gate = int(f.get_tensor("blocks.0.att.g1").shape[1])

        expected: Dict[str, Tuple[Tuple[int, ...], torch.dtype]] = {
            "ear.arch_version": ((4,), torch.float32),
            "frontend.window": ((400,), torch.float32),
            "frontend.mel_banks": ((80, 257), torch.float32),
            "frontend.cmvn_neg_mean": ((560,), torch.float32),
            "frontend.cmvn_inv_std": ((560,), torch.float32),
            "stem.fc1.weight": ((C, 1680), torch.bfloat16),
            "stem.fc1.bias": ((C,), torch.float32),
            "stem.fc2.weight": ((C, C), torch.bfloat16),
            "stem.fc2.bias": ((C,), torch.float32),
            "blocks.0.ln0.weight": ((C,), torch.float32),
            "blocks.0.ln0.bias": ((C,), torch.float32),
            "ln_out.weight": ((C,), torch.float32),
            "ln_out.bias": ((C,), torch.float32),
            "head_acoustic.weight": ((512, C), torch.bfloat16),
            "head_acoustic.bias": ((512,), torch.float32),
            "head_prefix.weight": ((1024, C), torch.bfloat16),
            "head_prefix.bias": ((1024,), torch.float32),
        }

        for l_idx in range(n_layer):
            bp = f"blocks.{l_idx}."
            for k1 in (
                "ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias",
                "att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g",
                "att.w0", "att.a0", "att.k_k", "att.k_a",
                "att.ln_x.weight", "att.ln_x.bias", "ffn.x_k",
            ):
                expected[bp + k1] = ((C,), torch.float32)
            expected[bp + "att.r_k"] = ((H, N), torch.float32)
            expected[bp + "att.w1"] = ((C, d_decay), torch.bfloat16)
            expected[bp + "att.w2"] = ((d_decay, C), torch.bfloat16)
            expected[bp + "att.a1"] = ((C, d_iclr), torch.bfloat16)
            expected[bp + "att.a2"] = ((d_iclr, C), torch.bfloat16)
            expected[bp + "att.g1"] = ((C, d_gate), torch.bfloat16)
            expected[bp + "att.g2"] = ((d_gate, C), torch.bfloat16)
            if l_idx >= 1:
                expected[bp + "att.v0"] = ((C,), torch.float32)
                expected[bp + "att.v1"] = ((C, d_val), torch.bfloat16)
                expected[bp + "att.v2"] = ((d_val, C), torch.bfloat16)
            for proj in ("receptance", "key", "value", "output"):
                expected[bp + f"att.{proj}.weight"] = ((C, C), torch.bfloat16)
            expected[bp + "ffn.key.weight"] = ((d_ffn, C), torch.bfloat16)
            expected[bp + "ffn.value.weight"] = ((C, d_ffn), torch.bfloat16)

        has_ctc = "ctc.weight" in actual_keys or "ctc.bias" in actual_keys
        if expect_ctc is True and not ("ctc.weight" in actual_keys and "ctc.bias" in actual_keys):
            raise AssertionError(f"Expected ctc.weight & ctc.bias in {p}")
        if expect_ctc is False and has_ctc:
            raise AssertionError(f"Did not expect ctc.* in {p}")
        if has_ctc:
            expected["ctc.weight"] = ((25055, 512), torch.bfloat16)
            expected["ctc.bias"] = ((25055,), torch.float32)

        missing = sorted(set(expected.keys()) - actual_keys)
        extra = sorted(actual_keys - set(expected.keys()))
        if missing or extra:
            raise AssertionError(f"Safetensors key mismatch: missing={missing[:10]}, extra={extra[:10]}")

        n_f32 = 0
        n_bf16 = 0
        for k, (exp_shape, exp_dtype) in expected.items():
            t = f.get_tensor(k)
            if tuple(t.shape) != exp_shape:
                raise AssertionError(f"Shape mismatch on {k}: got {tuple(t.shape)}, expected {exp_shape}")
            if t.dtype != exp_dtype:
                raise AssertionError(f"Dtype mismatch on {k}: got {t.dtype}, expected {exp_dtype}")
            if not torch.isfinite(t.float()).all():
                raise AssertionError(f"Non-finite values detected in {k}")
            if exp_dtype == torch.float32:
                n_f32 += 1
            else:
                n_bf16 += 1

    return {"total_tensors": len(expected), "f32_tensors": n_f32, "bf16_tensors": n_bf16}


def main() -> int:
    ap = argparse.ArgumentParser(description="Export RwkvCausalEar to rwkv7_ear_bilingual.safetensors")
    ap.add_argument("--ckpt", type=str, default="", help="Trained PyTorch checkpoint (.pt) from train_stage0_ear_ddp.py")
    ap.add_argument(
        "--warm-start-rwkv7",
        type=str,
        default="models/rwkv7-g1d-0.1b-20260129-ctx8192.pth",
        help="Fallback RWKV-7 0.1B .pth when exporting an untuned warm-started model",
    )
    ap.add_argument(
        "--sensevoice",
        type=str,
        default="models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors",
        help="SenseVoice safetensors for Kaldi frontend + optional CTC head",
    )
    ap.add_argument("--output", type=str, required=True, help="Output .safetensors path")
    ap.add_argument("--no-ctc", action="store_true", help="Omit optional ctc.{weight,bias} from exported safetensors")
    args = ap.parse_args()

    include_ctc = not args.no_ctc
    if args.ckpt:
        payload = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        sd = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
        n_layer = max(int(k.split(".")[1]) for k in cleaned if k.startswith("blocks.")) + 1
        n_embd = int(cleaned["blocks.0.ln1.weight"].shape[0])
        head_size = int(cleaned["blocks.0.att.r_k"].shape[1])
        d_ffn = int(cleaned["blocks.0.ffn.key.weight"].shape[0])
        d_decay = int(cleaned["blocks.0.att.w1"].shape[1])
        d_iclr = int(cleaned["blocks.0.att.a1"].shape[1])
        d_val = int(cleaned["blocks.1.att.v1"].shape[1]) if n_layer > 1 else 32
        d_gate = int(cleaned["blocks.0.att.g1"].shape[1])
        cfg = EarConfig(
            arch_version=(1.0, float(n_layer), float(n_embd), float(head_size)),
            n_layer=n_layer,
            n_embd=n_embd,
            head_size=head_size,
            d_ffn=d_ffn,
            d_decay=d_decay,
            d_iclr=d_iclr,
            d_val=d_val,
            d_gate=d_gate,
            with_ctc_head=include_ctc,
        )
        ear = RwkvCausalEar(cfg)
        if Path(args.sensevoice).exists():
            ear.init_frontend_and_ctc_from_sensevoice(args.sensevoice)
        missing, unexpected = ear.load_state_dict(cleaned, strict=False)
        non_ctc_missing = [k for k in missing if not k.startswith("aux_ctc_head.")]
        if non_ctc_missing:
            raise RuntimeError(f"Checkpoint missing core Ear parameters: {non_ctc_missing}")
        if unexpected and not all(k.startswith("aux_ctc_head.") for k in unexpected):
            raise RuntimeError(f"Checkpoint had unexpected parameters: {unexpected}")
    else:
        cfg = EarConfig.from_rwkv7_pth(args.warm_start_rwkv7, with_ctc_head=include_ctc)
        ear = RwkvCausalEar(cfg)
        ear.warm_start_from_rwkv7_pth(args.warm_start_rwkv7, sensevoice_safetensors_path=args.sensevoice)

    out_p = export_ear_to_safetensors(ear, args.output, include_ctc=include_ctc)
    stats = validate_ear_safetensors(out_p, expect_ctc=include_ctc)
    size_mb = out_p.stat().st_size / (1024 ** 2)
    print(f"[export_ear_safetensors] Exported {out_p} ({size_mb:.2f} MiB) | {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
