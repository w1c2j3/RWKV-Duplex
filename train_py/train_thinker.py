"""4x RTX 4090 Strict Zero-Trust Distributed TBPTT Trainer for RWKV-7 2.9B Duplex Thinker (Stages 1, 1.5 & 2).

Security & Architectural Guarantees (Single Strictest Mode):
  1. Requires `--oracle-fd` (`EphemeralOracleClient` over unnamed `AF_UNIX` `socketpair`) — zero master
     DEKs in server RAM, zero secrets in `/proc/<pid>/environ`, and millisecond-0 `PR_SET_DUMPABLE=0`.
  2. Loads morphed base model `--base-pth` strictly from `RWKVPWE2` `.pth.enc` in RAM (`allow_local_plain_pth=False`).
  3. Zero-Pickle Safe-Tensor Checkpointing (`RWKVPWE2` + `RWKVSFT1`):
     - Serializes trainable weights via `RWKVSFT1` (0% `pickle`), binds `role_tag = f"thinker:{stage}"` into
       AES-256-GCM `AAD`, verifies `public.pem` SPKI SHA-256 against `LocalKeyOracle`, and wipes RAM.
  4. Honest Curriculum Gate Enforcement (`evaluate_audio_ablation`).
"""

from __future__ import annotations

import argparse
import json
import math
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
    save_encrypted_safe_checkpoint,
)
from train_py.data.zero_disk_dataset import MultiShardVaultPool, StatefulConversationStreamer, resolve_shard_paths
from train_py.models.rwkv7_fla import RWKV7Backbone, RWKV7State
from train_py.models.thinker_duplex import DuplexFusionConfig, RWKV7DuplexThinker

_STAGE_ALLOWED_RESUME_ROLES = {
    "s1": ("thinker:s1",),
    "s1_5": ("thinker:s1", "thinker:s1_5"),
    "s2": ("thinker:s1_5", "thinker:s2"),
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


def all_reduce_sum(val: float, device: torch.device, world_size: int) -> float:
    if world_size <= 1:
        return val
    t = torch.tensor([val], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item())


def check_stage_gate(stage: str, metrics: Dict[str, float]) -> tuple[bool, str]:
    delta_zero = metrics.get("delta_loss_zero_nats", 0.0)
    delta_shuf = metrics.get("delta_loss_shuffle_nats", 0.0)
    sp_loss = metrics.get("speech_loss_real", 99.0)
    bos_rec = metrics.get("bos_recall_pm160ms", float("nan"))
    eos_rec = metrics.get("eos_recall_pm160ms", float("nan"))
    false_sp = metrics.get("false_speak_on_sil_rate", float("nan"))
    bos_gt = metrics.get("bos_gt", None)
    eos_gt = metrics.get("eos_gt", None)
    sil_total = metrics.get("sil_total", None)

    if stage == "s1":
        ok = math.isfinite(sp_loss) and math.isfinite(delta_zero) and (sp_loss <= 0.90) and (delta_zero >= 1.20)
        reason = f"Stage-1 ASR Gate: speech_loss={sp_loss:.3f} (<=0.90), delta_zero={delta_zero:.3f} (>=1.20)"
        return ok, reason
    if stage == "s1_5":
        ok = (
            math.isfinite(delta_zero)
            and math.isfinite(delta_shuf)
            and math.isfinite(sp_loss)
            and (delta_zero >= 1.50)
            and (delta_shuf >= 1.20)
            and (sp_loss <= 1.80)
        )
        reason = (
            f"Stage-1.5 SpeechQA Anti-Deafening Gate: delta_zero={delta_zero:.3f} (>=1.50), "
            f"delta_shuffle={delta_shuf:.3f} (>=1.20), speech_loss={sp_loss:.3f} (<=1.80)"
        )
        return ok, reason
    has_samples = (
        math.isfinite(bos_rec)
        and math.isfinite(eos_rec)
        and math.isfinite(false_sp)
        and (bos_gt is None or bos_gt > 0)
        and (eos_gt is None or eos_gt > 0)
        and (sil_total is None or sil_total > 0)
    )
    ok = (
        has_samples
        and math.isfinite(delta_zero)
        and (delta_zero >= 1.50)
        and (bos_rec >= 0.88)
        and (eos_rec >= 0.88)
        and (false_sp <= 0.025)
    )
    reason = (
        f"Stage-2 Full-Duplex Gate: delta_zero={delta_zero:.3f} (>=1.50), "
        f"BOS_recall={bos_rec:.3f} (>=0.88), EOS_recall={eos_rec:.3f} (>=0.88), "
        f"false_speak_on_sil={false_sp:.4f} (<=0.025)"
    )
    return ok, reason


def save_encrypted_thinker_ckpt(
    raw_model: RWKV7DuplexThinker,
    epoch: int,
    step: int,
    stage: str,
    metrics: Dict[str, float],
    gate_passed: bool,
    out_path: Path,
    pubkey_pem: Path,
    oracle_client: EphemeralOracleClient,
) -> None:
    """Serializes trainable Thinker overlay + PEFT state strictly via zero-pickle `RWKVSFT1 -> RWKVPWE2`."""
    trainable_names = {n for n, p in raw_model.named_parameters() if p.requires_grad}
    keep_sd = {
        k: (
            v.detach().to(torch.bfloat16).cpu()
            if k in ("backbone.emb.weight", "backbone.head.weight")
            else v.detach().cpu()
        )
        for k, v in raw_model.state_dict().items()
        if (
            k in trainable_names
            or k.startswith("audio_adapter.")
            or k == "fusion_scalars"
            or any(tag in k for tag in ("lora_A", "lora_B", "miss_D", "emb_control", "head_control"))
        )
    }
    metadata = {
        "format": "rwkv7_duplex_thinker_safe_v3",
        "stage": stage,
        "epoch": epoch,
        "global_step": step,
        "zero_trust_morphed": raw_model.backbone.is_zero_trust_morphed,
        "peft_mode": raw_model.backbone.peft_mode,
        "peft_rank": raw_model.backbone.peft_rank,
        "peft_alpha": raw_model.backbone.peft_alpha,
        "adapter_hidden_dim": raw_model.audio_adapter.hidden_dim,
        "audio_feat_dim": raw_model.audio_adapter.feat_dim,
        "gate_passed": gate_passed,
        "metrics": metrics,
    }
    save_encrypted_safe_checkpoint(
        tensors=keep_sd,
        metadata=metadata,
        out_enc_path=out_path,
        pubkey_pem=pubkey_pem,
        role_tag=f"thinker:{stage}",
        oracle_client=oracle_client,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="4x RTX 4090 Strict Zero-Trust RWKV-7 2.9B Duplex Thinker Trainer")
    parser.add_argument("--stage", choices=["s1", "s1_5", "s2"], required=True)
    parser.add_argument("--base-pth", required=True, help="Path to RWKVPWE2-encrypted morphed Thinker .pth.enc")
    parser.add_argument("--train-shards", required=True, help="Comma/glob of RWKVDPE2 .duplex.enc training shards")
    parser.add_argument("--val-shards", default="", help="Optional comma/glob of RWKVDPE2 validation shards")
    parser.add_argument("--pubkey", required=True, help="RSA-4096 public.pem (verified against LocalKeyOracle SPKI pin)")
    parser.add_argument("--out-dir", required=True, help="Output directory for encrypted RWKVPWE2 .pth.enc checkpoints")
    parser.add_argument("--resume-enc", default="", help="Optional previous stage RWKVPWE2 .pth.enc to resume in RAM")
    parser.add_argument("--oracle-fd", type=int, required=True, help="Unnamed socketpair FD to Zero-Trust LocalKeyOracle")
    parser.add_argument("--peft-mode", choices=["lora", "miss"], default="lora")
    parser.add_argument("--peft-rank", type=int, default=64)
    parser.add_argument("--peft-alpha", type=float, default=128.0)
    parser.add_argument("--adapter-hidden", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tbptt-win", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr-adapter", type=float, default=2.0e-4)
    parser.add_argument("--lr-peft", type=float, default=8.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--text-dropout", type=float, default=0.15)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-ckpt", action="store_true", default=True)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument(
        "--require-gate-pass",
        action="store_true",
        help="Exit non-zero if no epoch passes the stage gate (prevents promoting HOLD checkpoints)",
    )
    args = parser.parse_args()

    harden_process_memory()
    rank, local_rank, world_size, device = setup_distributed()

    oracle_client = EphemeralOracleClient(args.oracle_fd)
    # Verify remote public.pem SPKI fingerprint immediately at startup before spending GPU hours!
    pinned_fp = oracle_client.get_pinned_pubkey_sha256()
    from train_py.data.vault_io import pubkey_spki_sha256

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
        args.base_pth,
        peft_mode=args.peft_mode,
        peft_rank=args.peft_rank,
        peft_alpha=args.peft_alpha,
        train_control_tokens_only=True,
        gradient_checkpointing=args.grad_ckpt,
        dtype=torch.bfloat16,
        map_location="cpu",
        oracle_client=oracle_client,
        expected_role_tag="base_model:thinker",
        allow_local_plain_pth=False,
    )
    if not backbone.is_zero_trust_morphed:
        raise RuntimeError("SECURITY POLICY VIOLATION: Server Thinker base model is NOT Zero-Trust morphed!")

    fusion_cfg = DuplexFusionConfig(
        alpha_audio=1.0,
        beta_text=1.0,
        gamma_tool=0.0,
        text_dropout_prob=(0.0 if args.stage == "s1" else args.text_dropout),
    )
    model = RWKV7DuplexThinker(
        backbone=backbone,
        audio_feat_dim=train_pool.audio_feat_dim,
        adapter_hidden_dim=args.adapter_hidden,
        fusion_cfg=fusion_cfg,
    )

    calibrated_already = bool(getattr(backbone, "_zt_init_overlay", None))
    if args.resume_enc:
        sd_to_load, ckpt_meta = load_encrypted_safe_checkpoint(
            args.resume_enc,
            oracle_client=oracle_client,
            allowed_role_tags=list(_STAGE_ALLOWED_RESUME_ROLES[args.stage]),
        )
        _, unexpected = model.load_state_dict(sd_to_load, strict=False)
        calibrated_already = True
        if rank == 0:
            print(
                f"[train_thinker] Resumed in RAM from {args.resume_enc} "
                f"(prev_stage={ckpt_meta.get('stage')}, unexpected={len(unexpected)})",
                flush=True,
            )

    model.set_stage_trainable_params(args.stage, unfreeze_s1_peft=True)
    model.to(device)

    adapter_params = []
    peft_params = []
    vocab_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name in ("backbone.emb.weight", "backbone.head.weight"):
            vocab_params.append(p)
        elif name.startswith("audio_adapter.") or "control" in name:
            adapter_params.append(p)
        else:
            peft_params.append(p)

    s1_peft_lr = (args.lr_peft * 0.65) if args.stage == "s1" else args.lr_peft
    param_groups = [{"params": adapter_params, "lr": args.lr_adapter}]
    if peft_params:
        param_groups.append({"params": peft_params, "lr": s1_peft_lr})
    if vocab_params:
        param_groups.append({"params": vocab_params, "lr": s1_peft_lr * 0.5, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr_peft * 0.1
    )

    ddp_model: torch.nn.Module = (
        DDP(model, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else model
    )
    raw_model: RWKV7DuplexThinker = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model  # type: ignore[assignment]

    train_streamer = StatefulConversationStreamer(
        pool=train_pool,
        batch_size=args.batch_size,
        tbptt_window=args.tbptt_win,
        rank=rank,
        world_size=world_size,
        shuffle=True,
        wrap_for_ddp_sync=(world_size > 1),
    )
    val_streamer = StatefulConversationStreamer(
        pool=val_pool,
        batch_size=min(args.batch_size, max(1, len(val_pool))),
        tbptt_window=args.tbptt_win,
        rank=rank,
        world_size=world_size,
        shuffle=False,
        wrap_for_ddp_sync=True,
    )

    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(out_dir, 0o700)
        n_train = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        print(
            f"[train_thinker] Stage={args.stage} | GPUs={world_size} | B/gpu={args.batch_size} "
            f"| TBPTT={args.tbptt_win} | V_srv={raw_model.backbone.dims.vocab_size} | Trainable={n_train / 1e6:.2f}M"
        )

    global_step = 0
    best_resumable_score = -1e9
    best_promoted_score = -1e9
    any_gate_passed = False
    pubkey_path = Path(args.pubkey)

    for epoch in range(1, args.epochs + 1):
        ddp_model.train()
        state = RWKV7State.zeros(raw_model.backbone.dims, args.batch_size, device=device, dtype=torch.bfloat16)
        optimizer.zero_grad(set_to_none=True)
        t0 = time.time()
        accum_count = 0

        for step_idx, batch_np in enumerate(train_streamer.iter_epoch_windows(epoch), start=1):
            reset_mask = torch.from_numpy(batch_np.lane_reset_mask).to(device=device)
            state.reset_lanes_(reset_mask)

            audio_t = torch.from_numpy(batch_np.audio_feat).to(device=device, dtype=torch.bfloat16)
            prev_txt_t = torch.from_numpy(batch_np.prev_text_tokens).to(device=device, dtype=torch.long)
            tgt_txt_t = torch.from_numpy(batch_np.target_text_tokens).to(device=device, dtype=torch.long)
            w_txt_t = torch.from_numpy(batch_np.text_loss_weights).to(device=device, dtype=torch.float32)

            if not calibrated_already and args.stage == "s1" and epoch == 1 and step_idx == 1:
                emb_f = raw_model.backbone.emb.weight.float()
                base_rms = (emb_f - emb_f.mean(dim=-1, keepdim=True)).pow(2).mean().sqrt().clamp(min=1e-4).item()
                scale = raw_model.audio_adapter.calibrate_output_rms_(audio_t, target_rms=base_rms)
                if world_size > 1:
                    for p in raw_model.audio_adapter.parameters():
                        dist.broadcast(p.data, src=0)
                calibrated_already = True
                if rank == 0:
                    print(
                        f"[train_thinker] One-shot AudioAdapter RMS calibration scale={scale:.4f} (target={base_rms:.5f})",
                        flush=True,
                    )

            text_logits, _, next_state, _ = ddp_model(
                audio_t, prev_txt_t, state=state, apply_text_dropout=(args.stage != "s1")
            )
            loss, loss_metrics = raw_model.compute_weighted_loss(
                text_logits=text_logits,
                target_text_tokens=tgt_txt_t,
                sample_loss_weights=w_txt_t,
            )
            (loss / float(args.grad_accum)).backward()
            state = next_state.detach()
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
                    dt = max(1e-3, time.time() - t0)
                    print(
                        f"[Stage {args.stage} | Ep {epoch} | Step {global_step}] "
                        f"ce={loss_metrics['ce_loss'].item():.4f} "
                        f"speech_ce={loss_metrics['speech_token_loss'].item():.4f} "
                        f"elapsed={dt:.1f}s",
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
        val_B = min(args.batch_size, max(1, len(val_pool)))
        val_state = RWKV7State.zeros(raw_model.backbone.dims, val_B, device=device, dtype=torch.bfloat16)
        agg: Dict[str, float] = {}
        n_val = 0
        for v_idx, v_np in enumerate(val_streamer.iter_epoch_windows(0)):
            if v_idx >= 32:
                break
            val_state.reset_lanes_(torch.from_numpy(v_np.lane_reset_mask).to(device=device))
            a_v = torch.from_numpy(v_np.audio_feat).to(device=device, dtype=torch.bfloat16)
            p_v = torch.from_numpy(v_np.prev_text_tokens).to(device=device, dtype=torch.long)
            t_v = torch.from_numpy(v_np.target_text_tokens).to(device=device, dtype=torch.long)
            w_v = torch.from_numpy(v_np.text_loss_weights).to(device=device, dtype=torch.float32)

            ab = raw_model.evaluate_audio_ablation(a_v, p_v, t_v, state=val_state, sample_loss_weights=w_v)
            with torch.no_grad():
                _, _, val_state, _ = raw_model(a_v, p_v, state=val_state, apply_text_dropout=False)
                val_state = val_state.detach()

            for k, v in ab.items():
                agg[k] = agg.get(k, 0.0) + v
            n_val += 1

        count_keys = {
            "bos_tp",
            "bos_gt",
            "bos_pred",
            "eos_tp",
            "eos_gt",
            "eos_pred",
            "sil_false_speak",
            "sil_total",
        }
        rate_keys_from_counts = {
            "bos_recall_pm160ms",
            "bos_precision_pm160ms",
            "eos_recall_pm160ms",
            "eos_precision_pm160ms",
            "false_speak_on_sil_rate",
        }
        final_metrics: Dict[str, float] = {}
        for k, v in agg.items():
            if k in count_keys:
                final_metrics[k] = all_reduce_sum(v, device=device, world_size=world_size)
            elif k not in rate_keys_from_counts:
                final_metrics[k] = all_reduce_mean(v / max(1, n_val), device=device, world_size=world_size)

        bos_gt = final_metrics.get("bos_gt", 0.0)
        bos_tp = final_metrics.get("bos_tp", 0.0)
        bos_pred = final_metrics.get("bos_pred", 0.0)
        eos_gt = final_metrics.get("eos_gt", 0.0)
        eos_tp = final_metrics.get("eos_tp", 0.0)
        eos_pred = final_metrics.get("eos_pred", 0.0)
        sil_total = final_metrics.get("sil_total", 0.0)
        sil_false = final_metrics.get("sil_false_speak", 0.0)

        final_metrics["bos_recall_pm160ms"] = (bos_tp / bos_gt) if bos_gt > 0 else float("nan")
        final_metrics["bos_precision_pm160ms"] = (bos_tp / bos_pred) if bos_pred > 0 else 0.0
        final_metrics["eos_recall_pm160ms"] = (eos_tp / eos_gt) if eos_gt > 0 else float("nan")
        final_metrics["eos_precision_pm160ms"] = (eos_tp / eos_pred) if eos_pred > 0 else 0.0
        final_metrics["false_speak_on_sil_rate"] = (sil_false / sil_total) if sil_total > 0 else float("nan")

        gate_ok, gate_msg = check_stage_gate(args.stage, final_metrics)
        if gate_ok:
            any_gate_passed = True

        if rank == 0:
            print(f"[VAL Ep {epoch}] {'PASS' if gate_ok else 'HOLD'} | {gate_msg}", flush=True)
            print(f"[VAL Ep {epoch}] metrics={json.dumps(final_metrics, indent=2)}", flush=True)

            ep_ckpt = out_dir / f"thinker_{args.stage}_latest.pth.enc"
            save_encrypted_thinker_ckpt(
                raw_model=raw_model,
                epoch=epoch,
                step=global_step,
                stage=args.stage,
                metrics=final_metrics,
                gate_passed=gate_ok,
                out_path=ep_ckpt,
                pubkey_pem=pubkey_path,
                oracle_client=oracle_client,
            )
            score = final_metrics.get("delta_loss_zero_nats", 0.0) - final_metrics.get("speech_loss_real", 0.0)
            if score > best_resumable_score:
                best_resumable_score = score
                resumable_ckpt = out_dir / f"thinker_{args.stage}_best_resumable.pth.enc"
                save_encrypted_thinker_ckpt(
                    raw_model=raw_model,
                    epoch=epoch,
                    step=global_step,
                    stage=args.stage,
                    metrics=final_metrics,
                    gate_passed=gate_ok,
                    out_path=resumable_ckpt,
                    pubkey_pem=pubkey_path,
                    oracle_client=oracle_client,
                )
            # Only gate-passing checkpoints may be promoted to `thinker_{stage}_best.pth.enc`!
            if gate_ok and score > best_promoted_score:
                best_promoted_score = score
                best_ckpt = out_dir / f"thinker_{args.stage}_best.pth.enc"
                save_encrypted_thinker_ckpt(
                    raw_model=raw_model,
                    epoch=epoch,
                    step=global_step,
                    stage=args.stage,
                    metrics=final_metrics,
                    gate_passed=True,
                    out_path=best_ckpt,
                    pubkey_pem=pubkey_path,
                    oracle_client=oracle_client,
                )
            gate_file = out_dir / f"thinker_{args.stage}_gate.json"
            gate_file.write_text(
                json.dumps(
                    {
                        "stage": args.stage,
                        "last_epoch": epoch,
                        "any_gate_passed": any_gate_passed,
                        "last_gate_passed": gate_ok,
                        "last_gate_msg": gate_msg,
                        "promoted_ckpt": str(out_dir / f"thinker_{args.stage}_best.pth.enc") if any_gate_passed else "",
                        "metrics": {k: (v if math.isfinite(v) else None) for k, v in final_metrics.items()},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    train_pool.close()
    val_pool.close()
    oracle_client.close()
    if world_size > 1:
        dist.destroy_process_group()
    if args.require_gate_pass and not any_gate_passed:
        if rank == 0:
            print(
                f"[train_thinker] Stage={args.stage} finished with NO gate-passing epoch; "
                "refusing promotion (--require-gate-pass).",
                flush=True,
            )
        raise SystemExit(2)


if __name__ == "__main__":
    main()
