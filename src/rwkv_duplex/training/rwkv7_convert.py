"""Bidirectional BlinkDL RWKV-7 `.pth` <-> `fla` (Flash Linear Attention) weight converter.

Allows training RWKV-7 G1m/G1n on Colab L4 using `fla`'s fast Triton chunked WKV7 kernels
and exporting merged weights cleanly back into BlinkDL `.pth` format for `rwkv_lightning_cuda`
and `rwkv_quantize.exe` (W8A16 `.rwkvq`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


_EMB_HEAD_TO_FLA = {
    "emb.weight": "model.embeddings.weight",
    "ln_out.weight": "model.norm.weight",
    "ln_out.bias": "model.norm.bias",
    "head.weight": "lm_head.weight",
}
_EMB_HEAD_FROM_FLA = {v: k for k, v in _EMB_HEAD_TO_FLA.items()}

_ATTN_PROJ_TO_FLA = {
    "receptance": "r_proj",
    "key": "k_proj",
    "value": "v_proj",
    "ln_x": "g_norm",
    "output": "o_proj",
}
_ATTN_PROJ_FROM_FLA = {v: k for k, v in _ATTN_PROJ_TO_FLA.items()}

_BLOCK_SUB_TO_FLA = {
    "att": "attn",
    "ffn": "ffn",
    "ln0": "pre_norm",
    "ln1": "attn_norm",
    "ln2": "ffn_norm",
}
_BLOCK_SUB_FROM_FLA = {v: k for k, v in _BLOCK_SUB_TO_FLA.items()}

_UNUSED_BLINKDL_KEYS = {"blocks.0.att.v0", "blocks.0.att.v1", "blocks.0.att.v2"}


def blinkdl_key_to_fla(name: str) -> tuple[str, bool]:
    """Map one BlinkDL RWKV-7 parameter name to its `fla` equivalent and transpose flag."""
    if name in _UNUSED_BLINKDL_KEYS:
        return "", False
    if name in _EMB_HEAD_TO_FLA:
        return _EMB_HEAD_TO_FLA[name], False
    parts = name.split(".")
    if parts[0] != "blocks":
        raise KeyError(f"Unexpected BlinkDL RWKV-7 key: {name}")
    parts[0] = "model.layers"
    parts[2] = _BLOCK_SUB_TO_FLA[parts[2]]
    transposed = False
    if re.match(r"^[wvag][012]$", parts[3]):
        typ, num = parts[3][0], parts[3][1]
        parts[3] = f"{typ}_lora.lora." + {"0": "2.bias", "1": "0.weight", "2": "2.weight"}[num]
        transposed = num in ("1", "2")
    elif parts[2] == "attn" and parts[3] in _ATTN_PROJ_TO_FLA:
        parts[3] = _ATTN_PROJ_TO_FLA[parts[3]]
    return ".".join(parts), transposed


def fla_key_to_blinkdl(name: str) -> tuple[str, bool]:
    """Map one `fla` RWKV-7 parameter name back to BlinkDL `.pth` format and transpose flag."""
    if name in _EMB_HEAD_FROM_FLA:
        return _EMB_HEAD_FROM_FLA[name], False
    if not name.startswith("model.layers."):
        raise KeyError(f"Unexpected FLA RWKV-7 key: {name}")
    rest = name[len("model.layers.") :]
    parts = rest.split(".")
    layer_idx = parts[0]
    sub = _BLOCK_SUB_FROM_FLA[parts[1]]
    tail = parts[2:]
    transposed = False
    if len(tail) == 4 and tail[0].endswith("_lora") and tail[1] == "lora":
        typ = tail[0][0]  # w, v, a, g
        suffix = f"{tail[2]}.{tail[3]}"
        num = {"2.bias": "0", "0.weight": "1", "2.weight": "2"}[suffix]
        transposed = num in ("1", "2")
        return f"blocks.{layer_idx}.{sub}.{typ}{num}", transposed
    if sub == "att" and tail[0] in _ATTN_PROJ_FROM_FLA:
        tail[0] = _ATTN_PROJ_FROM_FLA[tail[0]]
    return f"blocks.{layer_idx}.{sub}." + ".".join(tail), transposed


def infer_rwkv7_config_dict(weights: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Infer exact RWKV7Config hyperparameters from a BlinkDL `.pth` state dict."""
    vocab_size = int(weights["emb.weight"].shape[0])
    ffn_k = weights["blocks.0.ffn.key.weight"]
    hidden_size = int(ffn_k.shape[1])
    intermediate_size = int(ffn_k.shape[0])
    num_layers = 0
    while f"blocks.{num_layers}.ffn.key.weight" in weights:
        num_layers += 1
    return {
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "hidden_ratio": intermediate_size / float(hidden_size),
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "value_dim": [hidden_size] * num_layers,
        "decay_low_rank_dim": int(weights["blocks.0.att.w1"].shape[1]),
        "gate_low_rank_dim": int(weights["blocks.0.att.g1"].shape[1]),
        "a_low_rank_dim": int(weights["blocks.0.att.a1"].shape[1]),
        "v_low_rank_dim": int(weights["blocks.1.att.v1"].shape[1])
        if "blocks.1.att.v1" in weights
        else 32,
    }


def load_blinkdl_pth_into_fla(
    pth_path: str | Path,
    dtype: Any = None,
) -> tuple[Any, dict[str, Any], dict[str, tuple[int, ...]]]:
    """Load BlinkDL `.pth` directly into `fla` `RWKV7ForCausalLM` without duplicating disk files."""
    import torch
    import fla  # noqa: F401
    from fla.models.rwkv7 import RWKV7Config
    from transformers import AutoModelForCausalLM

    if dtype is None:
        dtype = torch.bfloat16

    weights = torch.load(str(pth_path), map_location="cpu", weights_only=True)
    cfg_dict = infer_rwkv7_config_dict(weights)
    original_shapes = {k: tuple(v.shape) for k, v in weights.items()}

    config = RWKV7Config(**cfg_dict)
    config.torch_dtype = "bfloat16" if dtype == torch.bfloat16 else "float16"
    model = AutoModelForCausalLM.from_config(config).to(dtype=dtype)
    model_sd = model.state_dict()

    for b_name, tensor in weights.items():
        fla_name, transposed = blinkdl_key_to_fla(b_name)
        if not fla_name:
            continue
        w = tensor.t().contiguous() if transposed else tensor
        if w.ndim == 3 and w.shape[:2] == (1, 1):
            w = w.squeeze(0).squeeze(0)
        target = model_sd[fla_name]
        if target.ndim == 3 and target.shape[:2] == (1, 1) and w.ndim == 1:
            w = w.view(1, 1, -1)
        elif target.shape != w.shape:
            w = w.reshape(target.shape)
        target.data.copy_(w.to(dtype=target.dtype))

    del weights
    return model, cfg_dict, original_shapes


def export_fla_to_blinkdl_pth(
    model: Any,
    out_pth_path: str | Path,
    *,
    original_shapes: dict[str, tuple[int, ...]] | None = None,
    dtype: Any = None,
) -> Path:
    """Export an `fla` `RWKV7ForCausalLM` (after `merge_and_unload()`) back to BlinkDL `.pth`."""
    import torch

    if dtype is None:
        dtype = torch.bfloat16
    sd = model.state_dict()
    out_sd: dict[str, torch.Tensor] = {}

    for fla_name, tensor in sd.items():
        b_name, transposed = fla_key_to_blinkdl(fla_name)
        w = tensor.detach().cpu().to(dtype=dtype)
        if transposed:
            w = w.t().contiguous()
        if original_shapes and b_name in original_shapes:
            want = original_shapes[b_name]
            if tuple(w.shape) != want:
                w = w.reshape(want)
        else:
            # Match BlinkDL x_* convention [1, 1, C] and 1D bias/norm shapes
            if ".att.x_" in b_name or ".ffn.x_" in b_name:
                w = w.reshape(1, 1, -1)
            elif b_name.endswith(("w0", "a0", "v0", "k_k", "k_a")):
                w = w.reshape(-1)
        out_sd[b_name] = w.contiguous()

    out_path = Path(out_pth_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_sd, str(out_path))
    return out_path
