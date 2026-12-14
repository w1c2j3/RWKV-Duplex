"""Merge a promoted Stage 2 checkpoint for Lightning and save Python-side heads."""
import argparse
from pathlib import Path

import torch

from pure_rwkv_v2.models.dual_clock_thinker import DualClockRWKV7Thinker
from pure_rwkv_v2.train.train_stage2_dual_clock import Stage2DualClockModule
from train_py.models.rwkv7_fla import RWKV7Backbone


def export(base: Path, checkpoint: Path, output: Path):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck.get("format") != "pure_rwkv_v2_stage2_dual_clock" or ck.get("gate_passed") is not True:
        raise ValueError("Expected a promoted Stage 2 checkpoint")
    if "peft" not in ck:
        raise ValueError("Missing PEFT parameters. Use the Stage 2 trainer in this branch.")
    sd = ck["state_dict"]
    hidden, features = sd["thinker.core.audio_adapter.w1"].shape
    bb = RWKV7Backbone.from_blinkdl_pth(base, **ck["peft"], train_control_tokens_only=True)
    module = Stage2DualClockModule(DualClockRWKV7Thinker(bb, features, hidden))
    module.thinker.core.set_stage_trainable_params("s2")
    # Frozen backbone weights come from the base. Never silently omit trainable rows.
    params = {k: v for k, v in sd.items() if not k.startswith("duplex.")}
    expected = {n for n, p in module.named_parameters() if p.requires_grad}
    expected.add("thinker.core.fusion_scalars")
    if set(params) != expected:
        raise ValueError(f"Unexpected or missing Stage 2 keys: {sorted(set(params) ^ expected)}")
    module.load_state_dict(params, strict=False)
    weights, overlay = module.thinker.core.export_cpp_thinker_dicts()
    overlay.update({"action." + k: v.float() for k, v in module.turn_action_head.state_dict().items()})
    output.mkdir(parents=True, exist_ok=True)
    for name, tensors in (("thinker.pth", weights), ("heads.pth", overlay)):
        with (output / name).open("xb") as f:
            torch.save(tensors, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    export(**vars(parser.parse_args()))
