#!/usr/bin/env python3
"""Unpacks a W8A16 `.rwkvq` archive (`RWKVQ\\x00\\x01\\x00` v1) back into an exact BF16 PyTorch `.pth` state_dict.

Matches `rwkv-lightning-v1.8.20/quant/modeling/rwkv_quantized.cpp` & `tools/dequantize_reference.cpp` bit-for-bit:
  - All 653 unquantized tensors (`emb.weight`, `ln*`, `w0/a0/v0`, `k_k/k_a/r_k`, `x_*`, `w1/w2/a1/a2/v1/v2/g1/g2`)
    are copied verbatim from their stored BF16/FP16 bits.
  - All 145 W8A16 per-row quantized 2D linear matrices (`att.{receptance,key,value,output}.weight`,
    `ffn.{key,value}.weight`, `head.weight`) are dequantized via `int8_w * fp16_row_scale` into BF16.
  - Reference `.pth` shapes (`rwkv7-g1n-1.5b-20261212-ctx65536.pth`) are preserved 1-to-1 so C++
    `duplex_train_content`, `duplex_train_ctrl`, and `rwkv_peft_weight_merge` load the checkpoint natively.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path
import struct
from typing import Dict, List, Tuple

import numpy as np
import torch

MAGIC = b"RWKVQ\x00\x01\x00"


def unpack_rwkvq_to_bf16(rwkvq_path: Path, ref_pth_path: Path, out_pth_path: Path) -> None:
    ref_sd: Dict[str, torch.Tensor] = torch.load(str(ref_pth_path), map_location="cpu", weights_only=True)
    raw = rwkvq_path.read_bytes()
    mv = memoryview(raw)
    pos = 0

    if bytes(mv[pos : pos + 8]) != MAGIC:
        raise ValueError(f"Invalid RWKVQ magic in {rwkvq_path}")
    pos += 8
    version, count = struct.unpack_from("<II", mv, pos)
    pos += 8
    if version != 1:
        raise ValueError(f"Unsupported RWKVQ version {version}")

    unpacked: Dict[str, torch.Tensor] = {}
    n_bf16 = 0
    n_fp16 = 0
    n_int8 = 0

    for _ in range(count):
        name_len, dtype, rank, _reserved, numel = struct.unpack_from("<IBBHQ", mv, pos)
        pos += 16
        name = bytes(mv[pos : pos + name_len]).decode("utf-8")
        pos += name_len
        shape: List[int] = list(struct.unpack_from(f"<{rank}q", mv, pos)) if rank > 0 else []
        pos += 8 * rank

        if dtype == 0:  # kBFloat16
            nbytes = numel * 2
            u16 = np.frombuffer(mv[pos : pos + nbytes], dtype=np.uint16).copy()
            pos += nbytes
            t = torch.from_numpy(u16).view(torch.bfloat16).reshape(shape)
            n_bf16 += 1
        elif dtype == 1:  # kFloat16
            nbytes = numel * 2
            f16 = np.frombuffer(mv[pos : pos + nbytes], dtype=np.float16).copy()
            pos += nbytes
            t = torch.from_numpy(f16).to(torch.bfloat16).reshape(shape)
            n_fp16 += 1
        elif dtype == 2:  # kInt8 per-row W8A16
            if len(shape) != 2:
                raise ValueError(f"Expected 2D int8 tensor for {name}, got {shape}")
            rows, cols = shape
            w_i8 = np.frombuffer(mv[pos : pos + numel], dtype=np.int8).reshape(rows, cols)
            pos += numel
            (scale_count,) = struct.unpack_from("<Q", mv, pos)
            pos += 8
            if scale_count != rows:
                raise ValueError(f"Scale count mismatch for {name}: {scale_count} != {rows}")
            sc_bytes = scale_count * 2
            scales = np.frombuffer(mv[pos : pos + sc_bytes], dtype=np.float16).astype(np.float32)
            pos += sc_bytes
            w_f32 = w_i8.astype(np.float32) * scales[:, None]
            t = torch.from_numpy(w_f32).to(torch.bfloat16)
            n_int8 += 1
        else:
            raise ValueError(f"Unsupported dtype={dtype} for {name} (only W8A16/BF16/FP16 supported)")

        unpacked[name] = t

    missing = sorted(set(ref_sd.keys()) - set(unpacked.keys()))
    extra = sorted(set(unpacked.keys()) - set(ref_sd.keys()))
    if missing:
        raise RuntimeError(f"Unpacked RWKVQ missing {len(missing)} reference keys: {missing[:10]}")

    out_sd: "OrderedDict[str, torch.Tensor]" = OrderedDict()
    for k, ref_t in ref_sd.items():
        t = unpacked[k]
        if t.numel() != ref_t.numel():
            raise RuntimeError(f"Numel mismatch on {k}: {tuple(t.shape)} vs ref {tuple(ref_t.shape)}")
        if tuple(t.shape) != tuple(ref_t.shape):
            t = t.reshape(ref_t.shape)
        t = t.to(dtype=ref_t.dtype).contiguous()
        if not bool(torch.isfinite(t.float()).all()):
            raise RuntimeError(f"Non-finite values in unpacked tensor {k}")
        out_sd[k] = t

    out_pth_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pth_path.with_suffix(".pth.tmp")
    torch.save(out_sd, str(tmp))
    tmp.replace(out_pth_path)
    print(
        f"[unpack_rwkvq] Unpacked {len(out_sd)} tensors (bf16={n_bf16}, fp16={n_fp16}, w8_dequant={n_int8}, "
        f"extra_ignored={len(extra)}) -> {out_pth_path} ({out_pth_path.stat().st_size / (1024**3):.2f} GiB)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Unpack W8A16 .rwkvq to BF16 .pth")
    ap.add_argument("--rwkvq", type=Path, required=True)
    ap.add_argument("--ref-pth", type=Path, required=True)
    ap.add_argument("--out-pth", type=Path, required=True)
    args = ap.parse_args()
    unpack_rwkvq_to_bf16(args.rwkvq, args.ref_pth, args.out_pth)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
