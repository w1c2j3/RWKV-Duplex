"""4x RTX 4090 Strict Zero-Trust DDP Trainer for RWKV-7 0.4B Native Talker + 4L SwiGLU Depth Head (Stage 3).

Security Guarantees (Single Strictest Mode):
  1. Requires `--oracle-fd` (`EphemeralOracleClient`) — zero master keys in server RAM, live SPKI public-key
     pinning, and millisecond-0 `PR_SET_DUMPABLE=0`.
  2. Loads morphed Talker base `--talker-base-pth` strictly from `RWKVPWE2` `.pth.enc` in RAM.
  3. Saves checkpoints strictly via zero-pickle `RWKVSFT1 -> RWKVPWE2` with role-bound `AAD` (`talker:s3a|s3b`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from train_py.crypto.rwkvdpe2_vault import EphemeralOracleClient
from train_py.data.vault_io import (
    harden_process_memory,
    load_encrypted_safe_checkpoint,
    pubkey_spki_sha256,
    save_encrypted_safe_checkpoint,
)
from train_py.data.zero_disk_dataset import MultiShardVaultPool, StatefulConversationStreamer, resolve_shard_paths
from train_py.models.rwkv7_fla import RWKV7Backbone, RWKV7State
from train_py.models.talker_depth import RWKV7MimiTalker, TalkerDepthConfig

_TALKER_ALLOWED_RESUME_ROLES = {
    "s3a": ("talker:s3a",),
    "s3b": ("talker:s3a", "talker:s3b"),
}


def setup_distributed() -> tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, local_rank, world_size, torch.device(f"cuda:{local_rank}")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def all_reduce_mean(val: float, device: torch.device, world_size: int) -> float:
    if world_size <= 1:
        return val
    t = torch.tensor([val], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float((t / float(world_size)).item())


def save_encrypted_talker_ckpt(
    raw_model: RWKV7MimiTalker,
    epoch: int,
    step: int,
    stage: str,
    metrics: Dict[str, float],
    out_path: Path,
    pubkey_pem: Path,
    oracle_client: EphemeralOracleClient,
) -> None:
    tensors = {k: v.detach().cpu() for k, v in raw_model.state_dict().items()}
    metadata = {
        "format": "rwkv7_mimi_talker_safe_v3",
        "stage": stage,
        "epoch": epoch,
        "global_step": step,
        "zero_trust_morphed": raw_model.backbone.is_zero_trust_morphed,
        "cfg": {
            k: (list(v) if isinstance(v, tuple) else v)
            for k, v in raw_model.cfg.__dict__.items()
        },
        "metrics": metrics,
    }
    save_encrypted_safe_checkpoint(
        tensors=tensors,
        metadata=metadata,
        out_enc_path=out_path,
        pubkey_pem=pubkey_pem,
        role_tag=f"talker:{stage}",
        oracle_client=oracle_client,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="4x RTX 4090 Strict Zero-Trust RWKV-7 0.4B Talker + 4L Depth Trainer")
    parser.add_argument("--stage", choices=["s3a", "s3b"], required=True)
    parser.add_argument("--talker-base-pth", required=True, help="RWKVPWE2-encrypted morphed Talker .pth.enc")
    parser.add_argument("--train-shards", required=True, help="RWKVDPE2 .duplex.enc shards with Mimi codes")
    parser.add_argument("--val-shards", default="")
    parser.add_argument("--pubkey", required=True, help="RSA-4096 public.pem")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resume-enc", default="", help="Optional Stage-3A RWKVPWE2 .pth.enc when starting Stage-3B")
    parser.add_argument("--oracle-fd", type=int, required=True)
    parser.add_argument("--thinker-d-model", type=int, default=2560)
    parser.add_argument("--depth-dim", type=int, default=1024)
    parser.add_argument("--depth-ffn-dim", type=int, default=2816)
    parser.add_argument("--depth-layers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tbptt-win", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr-backbone", type=float, default=6.0e-5)
    parser.add_argument("--lr-depth", type=float, default=2.0e-4)
    parser.add_argument("--scheduled-sampling", type=float, default=0.15)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=20)
    args = parser.parse_args()

    harden_process_memory()
    rank, local_rank, world_size, device = setup_distributed()
    oracle_client = EphemeralOracleClient(args.oracle_fd)

    pinned_fp = oracle_client.get_pinned_pubkey_sha256()
    actual_fp = pubkey_spki_sha256(args.pubkey)
    if actual_fp.lower() != pinned_fp.lower():
        raise RuntimeError(
            f"SECURITY ALERT: Server public.pem SPKI SHA-256 ({actual_fp}) != LocalKeyOracle pin ({pinned_fp})!"
        )

    train_paths = resolve_shard_paths(args.train_shards)
    val_paths = resolve_shard_paths(args.val_shards) if args.val_shards else train_paths[:1]
    train_pool = MultiShardVaultPool(train_paths, oracle_client=oracle_client)
    val_pool = MultiShardVaultPool(val_paths, oracle_client=oracle_client)

    backbone = RWKV7Backbone.from_blinkdl_pth(
        args.talker_base_pth,
        peft_mode="none",
        train_control_tokens_only=False,
        gradient_checkpointing=True,
        dtype=torch.bfloat16,
        map_location="cpu",
        oracle_client=oracle_client,
        expected_role_tag="base_model:talker",
        allow_local_plain_pth=False,
    )
    if not backbone.is_zero_trust_morphed:
        raise RuntimeError("SECURITY POLICY VIOLATION: Server Talker base model is NOT Zero-Trust morphed!")

    cfg = TalkerDepthConfig(
        thinker_d_model=args.thinker_d_model,
        depth_dim=args.depth_dim,
        depth_ffn_dim=args.depth_ffn_dim,
        depth_layers=args.depth_layers,
        scheduled_sampling_prob=(0.0 if args.stage == "s3a" else args.scheduled_sampling),
    )
    model = RWKV7MimiTalker(backbone=backbone, cfg=cfg)

    if args.resume_enc:
        ckpt_tensors, ckpt_meta = load_encrypted_safe_checkpoint(
            args.resume_enc,
            oracle_client=oracle_client,
            allowed_role_tags=list(_TALKER_ALLOWED_RESUME_ROLES[args.stage]),
        )
        model.load_state_dict(ckpt_tensors, strict=False)
        if args.stage == "s3b" and ckpt_meta.get("stage") == "s3a":
            torch.nn.init.zeros_(model.proj.weight)
            torch.nn.init.zeros_(model.proj.bias)
        if rank == 0:
            print(f"[train_talker] Resumed in RAM from {args.resume_enc} (prev_stage={ckpt_meta.get('stage')})", flush=True)

    model.set_stage_trainable_params(args.stage)
    model.to(device)

    bb_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    proj_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("proj.")]
    depth_params = [
        p
        for n, p in model.named_parameters()
        if p.requires_grad and not n.startswith("backbone.") and not n.startswith("proj.")
    ]
    eff_lr_depth = (args.lr_depth * 0.15) if args.stage == "s3b" else args.lr_depth
    param_groups = [
        {"params": bb_params, "lr": args.lr_backbone},
        {"params": depth_params, "lr": eff_lr_depth},
    ]
    if proj_params:
        param_groups.append({"params": proj_params, "lr": 2.0e-6})
    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=0.01,
        betas=(0.9, 0.98),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr_backbone * 0.1
    )

    ddp_model: torch.nn.Module = (
        DDP(model, device_ids=[local_rank], find_unused_parameters=(args.stage == "s3a")) if world_size > 1 else model
    )
    raw_model: RWKV7MimiTalker = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model  # type: ignore[assignment]

    need_th = args.stage == "s3b"
    train_streamer = StatefulConversationStreamer(
        pool=train_pool,
        batch_size=args.batch_size,
        tbptt_window=args.tbptt_win,
        rank=rank,
        world_size=world_size,
        shuffle=True,
        need_mimi=True,
        need_thinker_hidden=need_th,
        thinker_d_model=args.thinker_d_model,
        wrap_for_ddp_sync=(world_size > 1),
    )
    val_streamer = StatefulConversationStreamer(
        pool=val_pool,
        batch_size=min(args.batch_size, max(1, len(val_pool))),
        tbptt_window=args.tbptt_win,
        rank=rank,
        world_size=world_size,
        shuffle=False,
        need_mimi=True,
        need_thinker_hidden=need_th,
        thinker_d_model=args.thinker_d_model,
        wrap_for_ddp_sync=True,
    )

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(out_dir, 0o700)
        print(
            f"[train_talker] Stage={args.stage} | GPUs={world_size} | B/gpu={args.batch_size} "
            f"| V_srv={raw_model.backbone.dims.vocab_size} | Full-param 0.4B + 4L SwiGLU Depth"
        )

    global_step = 0
    best_val_loss = 1e9
    pubkey_path = Path(args.pubkey)

    for epoch in range(1, args.epochs + 1):
        ddp_model.train()
        state = RWKV7State.zeros(raw_model.backbone.dims, args.batch_size, device=device, dtype=torch.bfloat16)
        prev_last_codes = torch.zeros(args.batch_size, 8, dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        t0 = time.time()

        for batch_np in train_streamer.iter_epoch_windows(epoch):
            assert batch_np.mimi_codes is not None
            reset_mask = torch.from_numpy(batch_np.lane_reset_mask).to(device=device)
            state.reset_lanes_(reset_mask)
            prev_last_codes = torch.where(reset_mask.unsqueeze(-1), torch.zeros_like(prev_last_codes), prev_last_codes)

            prev_toks = torch.from_numpy(batch_np.prev_text_tokens).to(device=device, dtype=torch.long)
            toks = torch.from_numpy(batch_np.target_text_tokens).to(device=device, dtype=torch.long)
            toks = torch.where(toks >= 0, toks, prev_toks)
            mimi_t = torch.from_numpy(batch_np.mimi_codes).to(device=device, dtype=torch.long)
            th_t = (
                torch.from_numpy(batch_np.thinker_hidden).to(device=device, dtype=torch.bfloat16)
                if (need_th and batch_np.thinker_hidden is not None)
                else None
            )

            loss, metrics, next_state, last_codes = ddp_model(
                text_tokens=toks,
                target_mimi_codes=mimi_t,
                thinker_hidden=th_t,
                initial_prev_codes=prev_last_codes,
                state=state,
                use_scheduled_sampling=(args.stage == "s3b"),
            )
            (loss / float(args.grad_accum)).backward()
            state = next_state.detach()
            prev_last_codes = last_codes.detach()
            accum_count += 1

            if accum_count >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in raw_model.parameters() if p.requires_grad], max_norm=args.grad_clip
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accum_count = 0
                global_step += 1
                if rank == 0 and global_step % args.log_every == 0:
                    print(
                        f"[Talker {args.stage} | Ep {epoch} | Step {global_step}] "
                        f"rvq_loss={metrics['rvq_loss'].item():.4f} "
                        f"q0_acc={metrics['q0_acc'].item():.3f} "
                        f"elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )
                if world_size > 1:
                    done_t = torch.tensor([1 if batch_np.primary_epoch_done else 0], dtype=torch.int32, device=device)
                    dist.all_reduce(done_t, op=dist.ReduceOp.MIN)
                    if int(done_t.item()) == 1:
                        break
                elif batch_np.primary_epoch_done:
                    break

        if accum_count > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in raw_model.parameters() if p.requires_grad], max_norm=args.grad_clip
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        scheduler.step()
        ddp_model.eval()
        val_B = min(args.batch_size, max(1, len(val_pool)))
        v_state = RWKV7State.zeros(raw_model.backbone.dims, val_B, device=device, dtype=torch.bfloat16)
        v_prev = torch.zeros(val_B, 8, dtype=torch.long, device=device)
        v_loss_sum = 0.0
        v_q0_sum = 0.0
        n_val = 0
        with torch.no_grad():
            for v_idx, v_np in enumerate(val_streamer.iter_epoch_windows(0)):
                if v_idx >= 32 or v_np.mimi_codes is None:
                    break
                rmask = torch.from_numpy(v_np.lane_reset_mask).to(device=device)
                v_state.reset_lanes_(rmask)
                v_prev = torch.where(rmask.unsqueeze(-1), torch.zeros_like(v_prev), v_prev)
                prev_v_toks = torch.from_numpy(v_np.prev_text_tokens).to(device=device, dtype=torch.long)
                toks = torch.from_numpy(v_np.target_text_tokens).to(device=device, dtype=torch.long)
                toks = torch.where(toks >= 0, toks, prev_v_toks)
                mimi_v = torch.from_numpy(v_np.mimi_codes).to(device=device, dtype=torch.long)
                th_v = (
                    torch.from_numpy(v_np.thinker_hidden).to(device=device, dtype=torch.bfloat16)
                    if (need_th and v_np.thinker_hidden is not None)
                    else None
                )
                _, m_v, v_state, v_prev = raw_model(
                    text_tokens=toks,
                    target_mimi_codes=mimi_v,
                    thinker_hidden=th_v,
                    initial_prev_codes=v_prev,
                    state=v_state,
                    use_scheduled_sampling=False,
                )
                v_state = v_state.detach()
                v_loss_sum += float(m_v["rvq_loss"].item())
                v_q0_sum += float(m_v["q0_acc"].item())
                n_val += 1

        val_metrics = {
            "val_rvq_loss": all_reduce_mean(v_loss_sum / max(1, n_val), device, world_size),
            "val_q0_acc": all_reduce_mean(v_q0_sum / max(1, n_val), device, world_size),
        }
        if rank == 0:
            print(f"[Talker VAL Ep {epoch}] {json.dumps(val_metrics)}", flush=True)
            save_encrypted_talker_ckpt(
                raw_model=raw_model,
                epoch=epoch,
                step=global_step,
                stage=args.stage,
                metrics=val_metrics,
                out_path=out_dir / f"talker_{args.stage}_latest.pth.enc",
                pubkey_pem=pubkey_path,
                oracle_client=oracle_client,
            )
            if val_metrics["val_rvq_loss"] < best_val_loss:
                best_val_loss = val_metrics["val_rvq_loss"]
                save_encrypted_talker_ckpt(
                    raw_model=raw_model,
                    epoch=epoch,
                    step=global_step,
                    stage=args.stage,
                    metrics=val_metrics,
                    out_path=out_dir / f"talker_{args.stage}_best.pth.enc",
                    pubkey_pem=pubkey_path,
                    oracle_client=oracle_client,
                )

    train_pool.close()
    val_pool.close()
    oracle_client.close()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
