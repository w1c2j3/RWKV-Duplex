"""Clean scratch weight initialization for newly instantiated RWKV-7 G1 modules.

`train_py.models.rwkv7_fla.MergeableLinear` allocates `weight` with `torch.empty(...)`
because pretrained backbones immediately overwrite weights via `load_state_dict`.
Any RWKV-7 component trained from scratch (Stage 0 `RWKV7CausalEar`, Stage 3 `RWKV7DepthHead`,
or unit-test backbones) MUST call `init_rwkv7_scratch_weights_` to eliminate uninitialized
memory (`NaN`/`Inf`) and ensure clean gradient flow through `g1/g2` and `w1/w2`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from train_py.models.rwkv7_fla import MergeableLinear, RWKV7TimeMix


@torch.no_grad()
def init_rwkv7_scratch_weights_(module: nn.Module, std: float = 0.02) -> nn.Module:
    """In-place RWKV-7 G1 scratch initialization without mutating `train_py`."""
    for m in module.modules():
        if isinstance(m, MergeableLinear):
            scale = min(std, 1.0 / math.sqrt(max(1, m.in_features)))
            nn.init.normal_(m.weight, mean=0.0, std=scale)
        elif isinstance(m, RWKV7TimeMix):
            nn.init.constant_(m.w0, -0.5)
            for name in ("w1", "w2", "a1", "a2", "g1", "g2", "v1", "v2"):
                p = getattr(m, name, None)
                if isinstance(p, nn.Parameter):
                    nn.init.normal_(p, mean=0.0, std=std)
            nn.init.normal_(m.r_k, mean=0.0, std=std)
            nn.init.constant_(m.k_k, 1.0)
            nn.init.constant_(m.k_a, 1.0)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.LayerNorm):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.GroupNorm):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return module
