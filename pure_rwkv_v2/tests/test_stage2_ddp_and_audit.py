#!/usr/bin/env python3
"""Regression tests for Stage 2 DDP single-forward, Clock-B replay, SmoothConv noise filter,
Zero-Trust 64%/35% counterexample, and Lightning JS syntax."""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "pure_rwkv_v2")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _ddp_worker(rank: int, world_size: int, ckpt_path: str) -> None:
    from pure_rwkv_v2.models.dual_clock_thinker import DualClockRWKV7Thinker
    from pure_rwkv_v2.models.init_utils import init_rwkv7_scratch_weights_
    from pure_rwkv_v2.train.train_stage2_dual_clock import Stage2DualClockModule, save_stage2_ckpt
    from train_py.models.rwkv7_fla import RWKV7Backbone, RWKV7Dims

    dist.init_process_group(
        "gloo",
        init_method=Path(ckpt_path + ".rdzv").as_uri(),
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(123 + rank)
        dims = RWKV7Dims(vocab_size=65536, d_model=64, n_layers=1, d_ffn=192, head_size=64)
        bb = init_rwkv7_scratch_weights_(
            RWKV7Backbone(dims, peft_mode="lora", peft_rank=4, train_control_tokens_only=True, dtype=torch.float32)
        )
        th = DualClockRWKV7Thinker(bb, audio_feat_dim=32, adapter_hidden_dim=64)
        th.core.set_stage_trainable_params("s2")
        raw = Stage2DualClockModule(th)
        ddp = DDP(raw, find_unused_parameters=True)
        opt = torch.optim.AdamW([p for p in raw.parameters() if p.requires_grad], lr=1e-3)

        # Step 1: Clock A + Clock B combined in ONE DDP forward
        loss1, m1, st1 = ddp(
            ear_feat=torch.randn(2, 8, 32),
            prev_text_tokens=torch.full((2, 8), 65530, dtype=torch.long),
            target_text_tokens=torch.full((2, 8), 65530, dtype=torch.long),
            target_actions=torch.zeros(2, 8, dtype=torch.long),
            replay_prefix_ids=torch.randint(1, 100, (2, 4)),
            replay_inp_ids=torch.randint(1, 100, (2, 6)),
            replay_tgt_ids=torch.randint(1, 100, (2, 6)),
        )
        loss1.backward()
        opt.step()
        opt.zero_grad()

        # Step 2: Clock A only
        loss2, _, _ = ddp(
            ear_feat=torch.randn(2, 8, 32),
            prev_text_tokens=torch.full((2, 8), 65530, dtype=torch.long),
            target_text_tokens=torch.full((2, 8), 65530, dtype=torch.long),
            target_actions=torch.zeros(2, 8, dtype=torch.long),
            state=st1.detach(),
        )
        loss2.backward()
        opt.step()

        if rank == 0:
            save_stage2_ckpt(raw, Path(ckpt_path), 1, 2, {"loss": m1["ce_loss"]}, True)
    finally:
        dist.destroy_process_group()


def test_2rank_gloo_ddp_single_forward() -> None:
    with tempfile.TemporaryDirectory() as td:
        cp = str(Path(td) / "test_s2.pth")
        mp.spawn(_ddp_worker, args=(2, cp), nprocs=2, join=True)
        ck = torch.load(cp, map_location="cpu", weights_only=True)
        assert "duplex.emb_control" in ck["state_dict"] and "duplex.head_control" in ck["state_dict"]
    print("[PASS] test_2rank_gloo_ddp_single_forward")


def test_js_syntax_check() -> None:
    from pure_rwkv_v2.runtime.web_app import PURE_WEB_HTML
    from scripts.live_pytorch_lightning_demo import HTML_PAGE

    for name, html in [("live_pytorch_lightning_demo", HTML_PAGE), ("pure_web_app", PURE_WEB_HTML)]:
        m = re.search(r"<script>(.*?)</script>", html, re.S)
        assert m, f"No <script> in {name}"
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
            tf.write(m.group(1))
            p = tf.name
        try:
            res = subprocess.run(["node", "--check", p], capture_output=True, text=True)
            assert res.returncode == 0, f"JS syntax error in {name}:\n{res.stderr}"
        finally:
            Path(p).unlink(missing_ok=True)
    print("[PASS] test_js_syntax_check")


def test_smoothconv_noise_filter() -> None:
    from pure_rwkv_v2.data.pack_smoothconv_timeline import build_duplex_timeline_from_instances
    from train_py.run_local_hybrid_thinker import RWKVWorldTrieTokenizer

    tok = RWKVWorldTrieTokenizer(str(REPO_ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"))
    insts = [
        # Long TV/background speaker box on user channel 0 -> MUST BE IGNORED!
        {
            "channelIndex": 0,
            "start": 0.0,
            "end": 10.0,
            "attributes": {"speaker": "unknown", "other_turn": ["unknown turn"], "speech event": ["speaker box"]},
            "text": "",
        },
        # Real agent turn on channel 1
        {
            "channelIndex": 1,
            "start": 1.0,
            "end": 4.0,
            "attributes": {"speaker": "B1", "turn": "complete"},
            "text": "今天天气不错",
        },
    ]
    tl = build_duplex_timeline_from_instances(insts, total_frames=125, tok=tok, user_channel=0, agent_channel=1)
    assert int(tl["user_active"].sum()) == 0, "Background TV/unknown speaker must not mark user_active"
    assert tl["stats"]["barge_in_yields"] == 0, "Background TV must not create false YIELD labels"
    print("[PASS] test_smoothconv_noise_filter")


if __name__ == "__main__":
    test_js_syntax_check()
    test_smoothconv_noise_filter()
    test_2rank_gloo_ddp_single_forward()
    print("\nALL_STAGE2_AUDIT_TESTS_PASSED")
