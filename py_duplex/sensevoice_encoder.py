"""Inference layers used by the streaming SenseVoice frontend."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _load_minimal_safetensors(st_file: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    """Zero-dependency Safetensors loader supporting F16 & F32 directly onto `device`."""
    import json
    import struct

    dt_map = {"F16": (torch.float16, 2), "F32": (torch.float32, 4)}
    out: Dict[str, torch.Tensor] = {}
    raw_bytes = st_file.read_bytes()
    (hdr_len,) = struct.unpack_from("<Q", raw_bytes, 0)
    hdr = json.loads(raw_bytes[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    mv = memoryview(raw_bytes)
    for name, spec in hdr.items():
        if name == "__metadata__":
            continue
        tdt, _ = dt_map[spec["dtype"]]
        s, e = int(spec["data_offsets"][0]), int(spec["data_offsets"][1])
        t = torch.frombuffer(bytearray(mv[base + s : base + e]), dtype=tdt).reshape(spec["shape"])
        out[name] = t.to(device=device)
    return out


class _NativeSafetensorsSenseVoiceGPU(nn.Module):
    """Bit-exact PyTorch GPU counterpart of `cpp/src/sensevoice_encoder.cu` (`SenseVoicePerceptionEncoder`)."""

    def __init__(self, st_file: Path, device: torch.device, normalize_features: bool = True) -> None:
        super().__init__()
        self.device = device
        self.normalize_features = normalize_features
        sd = _load_minimal_safetensors(st_file, device=device)

        meta = sd["frontend.meta"].float().cpu().tolist()
        self.xscale = float(meta[0]) if len(meta) >= 1 else math.sqrt(512.0)
        self.left_ctx_lfr = max(4, min(58, int(round(meta[1])))) if len(meta) >= 2 else 40
        self.num_enc = int(round(meta[3])) if len(meta) >= 4 else 49
        self.num_tp = int(round(meta[4])) if len(meta) >= 5 else 20

        self.query_prefix = sd["frontend.query_prefix"].float()  # [4, 560]
        self.sinusoidal_pe = sd["frontend.sinusoidal_pe"].float()  # [max_pe, 560]
        self.mel_banks = sd["frontend.mel_banks"].float()  # [80, 257]
        self.povey_window = sd["frontend.window"].float()  # [400]
        self.cmvn_neg_mean = sd["frontend.cmvn_neg_mean"].float()  # [560]
        self.cmvn_inv_std = sd["frontend.cmvn_inv_std"].float()  # [560]

        def _pack_block(prefix: str) -> dict:
            return {
                "n1_w": sd[f"{prefix}norm1.weight"].to(torch.bfloat16),
                "n1_b": sd[f"{prefix}norm1.bias"].to(torch.bfloat16),
                "qkv_w": sd[f"{prefix}self_attn.linear_q_k_v.weight"].to(torch.bfloat16),
                "qkv_b": sd[f"{prefix}self_attn.linear_q_k_v.bias"].to(torch.bfloat16),
                # Depthwise conv1d weight: [512, 1, 11]
                "fsmn_w": sd[f"{prefix}self_attn.fsmn_block.weight"].to(torch.bfloat16).reshape(512, 1, 11),
                "out_w": sd[f"{prefix}self_attn.linear_out.weight"].to(torch.bfloat16),
                "out_b": sd[f"{prefix}self_attn.linear_out.bias"].to(torch.bfloat16),
                "n2_w": sd[f"{prefix}norm2.weight"].to(torch.bfloat16),
                "n2_b": sd[f"{prefix}norm2.bias"].to(torch.bfloat16),
                "ffn_w1": sd[f"{prefix}feed_forward.w_1.weight"].to(torch.bfloat16),
                "ffn_b1": sd[f"{prefix}feed_forward.w_1.bias"].to(torch.bfloat16),
                "ffn_w2": sd[f"{prefix}feed_forward.w_2.weight"].to(torch.bfloat16),
                "ffn_b2": sd[f"{prefix}feed_forward.bias" if f"{prefix}feed_forward.bias" in sd else f"{prefix}feed_forward.w_2.bias"].to(torch.bfloat16),
            }

        self.enc0 = _pack_block("encoder.encoders0.0.")
        self.encoders = [_pack_block(f"encoder.encoders.{i}.") for i in range(self.num_enc)]
        self.after_norm_w = sd["encoder.after_norm.weight"].to(torch.bfloat16)
        self.after_norm_b = sd["encoder.after_norm.bias"].to(torch.bfloat16)
        self.tp_encoders = [_pack_block(f"encoder.tp_encoders.{i}.") for i in range(self.num_tp)]
        self.tp_norm_w = sd["encoder.tp_norm.weight"].to(torch.bfloat16)
        self.tp_norm_b = sd["encoder.tp_norm.bias"].to(torch.bfloat16)

    @staticmethod
    def _run_block_batch(x: torch.Tensor, blk: dict, has_residual: bool, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
        # x: [N, L, Din] fp16; valid_mask: [N, L] bool (True = valid token, False = right-pad)
        h = F.layer_norm(x, (x.shape[-1],), blk["n1_w"], blk["n1_b"], 1e-5)
        qkv = F.linear(h, blk["qkv_w"], blk["qkv_b"])
        q, k, v = qkv.chunk(3, dim=-1)  # [N, L, 512]
        if valid_mask is not None:
            v_masked = v * valid_mask.unsqueeze(-1).to(v.dtype)
        else:
            v_masked = v
        # FSMN depthwise conv1d (kernel=11, pad=5) + skip connection matching sv_fsmn_depthwise_kernel
        fsmn = v_masked + F.conv1d(v_masked.transpose(1, 2), blk["fsmn_w"], padding=5, groups=512).transpose(1, 2)

        N, L, _ = q.shape
        qh = q.view(N, L, 8, 64).transpose(1, 2)  # [N, 8, L, 64]
        kh = k.view(N, L, 8, 64).transpose(1, 2)
        vh = v.view(N, L, 8, 64).transpose(1, 2)
        attn_mask = valid_mask[:, None, None, :] if valid_mask is not None else None
        ctx = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask).transpose(1, 2).reshape(N, L, 512)

        y = F.linear(ctx, blk["out_w"], blk["out_b"]) + fsmn
        if has_residual:
            y = y + x
        h2 = F.layer_norm(y, (512,), blk["n2_w"], blk["n2_b"], 1e-5)
        ffn = F.linear(F.relu(F.linear(h2, blk["ffn_w1"], blk["ffn_b1"])), blk["ffn_w2"], blk["ffn_b2"])
        return y + ffn
