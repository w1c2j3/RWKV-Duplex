"""Stage 2.1 -> 2.2 -> 2.3 Phase 2 L2 Native Full-Duplex Trainer for RWKV-7.

Trains a CausalAudioProjector (SenseVoiceSmall 512d @ 16.67Hz -> RWKV-7 @ 8.33Hz),
reserved control token rows (65530..65535 inside existing 65536 vocab), and
RWKV-7 LoRA with weighted control-token CE loss + differentiable L_PID silence
identity regularization. Exports directly back to BlinkDL `.pth` for rwkv_lightning_cuda.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure @torch.compile(fullgraph=True) in `fla` is a clean pass-through (keep native Triton kernels)
torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)  # type: ignore[assignment]

from rwkv_duplex.protocol.timeslice import ControlTokenId
from rwkv_duplex.training.audio_projector import AudioProjectorConfig, CausalAudioProjector
from rwkv_duplex.training.pid_loss import compute_pid_regularization_torch
from rwkv_duplex.training.rwkv7_convert import (
    export_fla_to_blinkdl_pth,
    load_blinkdl_pth_into_fla,
)

CONTROL_ROW_START = 65530
CONTROL_ROW_END = 65536  # exclusive -> 65530..65535
SUPERVISED_CONTROL_IDS = (
    int(ControlTokenId.INCOMPLETE),
    int(ControlTokenId.IGNORE),
    int(ControlTokenId.RESPONSE),
    int(ControlTokenId.INTERRUPTED),
)


@dataclass
class TrainL2Config:
    base_pth: str
    data_dir: str
    output_dir: str
    stage: str = "all"  # "2.1", "2.2", "2.3", or "all"
    encoder_dim: int = 512
    downsample_stride: int = 2
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lr_stage_2_1: float = 1.5e-4
    lr_stage_2_2_lora: float = 2e-5
    lr_stage_2_2_proj: float = 5e-5
    lr_stage_2_3_lora: float = 1e-5
    lr_stage_2_3_proj: float = 2e-5
    steps_stage_2_1: int = 600
    steps_stage_2_2: int = 1000
    steps_stage_2_3: int = 600
    micro_batch_size: int = 4
    grad_accum: int = 4
    max_seq_len: int = 768
    control_token_weight: float = 3.0
    pid_loss_weight: float = 0.2
    save_every_steps: int = 100
    eval_every_steps: int = 100
    val_ratio: float = 0.05
    export_merged_pth: bool = True
    grad_checkpointing: bool | None = None  # None = auto (disable on >=38GB A100/H100 for +35% speed)
    resume_ckpt_dir: str = ""  # Optional path to prior ckpt_{stage} dir to load projector/control/LoRA
    smoke: bool = False
    seed: int = 2026


class ShardedDuplexDataset:
    """Loads pre-extracted SmoothConv/DuplexConv `.pt` window shards into host RAM."""

    def __init__(self, shard_paths: list[str], max_seq_len: int = 768) -> None:
        self.samples: list[dict[str, Any]] = []
        self.max_seq_len = max_seq_len
        for sp in sorted(shard_paths):
            items = torch.load(sp, map_location="cpu", weights_only=False)
            self.samples.extend(items)
        if not self.samples:
            raise RuntimeError(f"No training windows found in shards: {shard_paths}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        toks = s["token_ids"][: self.max_seq_len]
        lbls = s["labels"][: self.max_seq_len]
        idle = s["idle_mask"][: self.max_seq_len]
        feats = s["audio_feats"]
        # Ensure audio_feats matches exact number of -1 slots present after truncation
        n_audio_slots = int((toks == -1).sum().item())
        return {
            "token_ids": toks.long(),
            "labels": lbls.long(),
            "idle_mask": idle.bool(),
            "audio_feats": feats,
            "n_audio_slots": torch.tensor(n_audio_slots, dtype=torch.long),
        }


def make_synthetic_smoke_shards(
    out_dir: str | Path,
    *,
    num_windows: int = 40,
    encoder_dim: int = 512,
    seq_slices: int = 16,
) -> list[str]:
    """Create tiny synthetic 360ms time-slice shards for <2min GPU smoke testing."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    items: list[dict[str, Any]] = []
    for i in range(num_windows):
        toks: list[int] = []
        lbls: list[int] = []
        idle: list[int] = []
        feats = torch.randn(seq_slices, 6, encoder_dim, dtype=torch.float16) * 0.1
        for s in range(seq_slices):
            mode = (i + s) % 3
            if mode == 0:
                ctrl = int(ControlTokenId.INCOMPLETE)
                is_idle = 0
                reply: list[int] = []
            elif mode == 1:
                ctrl = int(ControlTokenId.IGNORE)
                is_idle = 1
                feats[s].mul_(0.05)  # low-amplitude idle/noise pattern
                reply = []
            else:
                ctrl = int(ControlTokenId.RESPONSE)
                is_idle = 0
                reply = [100 + (s % 50), 200 + (s % 50), int(ControlTokenId.EOT)]
            toks.extend([int(ControlTokenId.AUDIO_START), -1, -1, -1, int(ControlTokenId.AUDIO_END), ctrl] + reply)
            lbls.extend([-100, -100, -100, -100, -100, ctrl] + reply)
            idle.extend([is_idle] * 6 + [0] * len(reply))
        items.append(
            {
                "token_ids": torch.tensor(toks, dtype=torch.int32),
                "labels": torch.tensor(lbls, dtype=torch.int32),
                "audio_feats": feats,
                "idle_mask": torch.tensor(idle, dtype=torch.uint8),
                "source_id": f"smoke_{i}",
                "perspective": 0,
            }
        )
    sp = out_path / "smoke_shard_0000.pt"
    torch.save(items, str(sp))
    return [str(sp)]


class PIDDecayHookTracker:
    """Captures RWKV-7 decay gate `w_t` and write key `k_t` from selected layers for L_PID."""

    def __init__(self, rwkv_model: nn.Module, layer_stride: int = 4) -> None:
        self._handles: list[Any] = []
        self.w_captures: list[torch.Tensor] = []
        self.k_captures: list[torch.Tensor] = []
        self.enabled = False

        base = rwkv_model.get_base_model() if hasattr(rwkv_model, "get_base_model") else rwkv_model
        layers = getattr(getattr(base, "model", base), "layers", None)
        if layers is None:
            return

        for idx in range(0, len(layers), max(1, layer_stride)):
            attn = getattr(layers[idx], "attn", None)
            if attn is None:
                continue
            w_mod = getattr(attn, "w_lora", None)
            k_mod = getattr(attn, "k_proj", None)
            if w_mod is not None:
                self._handles.append(w_mod.register_forward_hook(self._on_w))
            if k_mod is not None:
                self._handles.append(k_mod.register_forward_hook(self._on_k))

    def _on_w(self, _mod: nn.Module, _inp: Any, out: Any) -> None:
        if not self.enabled:
            return
        # Never create autograd ops inside a gradient-checkpointed forward hook
        t = out[0] if isinstance(out, tuple) else out
        if isinstance(t, torch.Tensor) and t.ndim == 3:
            self.w_captures.append(t)

    def _on_k(self, _mod: nn.Module, _inp: Any, out: Any) -> None:
        if not self.enabled:
            return
        t = out[0] if isinstance(out, tuple) else out
        if isinstance(t, torch.Tensor) and t.ndim == 3:
            self.k_captures.append(t)

    def clear(self) -> None:
        self.w_captures.clear()
        self.k_captures.clear()

    def compute_loss(self, idle_mask_bt: torch.Tensor) -> torch.Tensor:
        if not self.w_captures or not self.k_captures or not idle_mask_bt.any():
            return torch.zeros((), device=idle_mask_bt.device, dtype=torch.float32)
        n = min(len(self.w_captures), len(self.k_captures))
        total = torch.zeros((), device=idle_mask_bt.device, dtype=torch.float32)
        for i in range(n):
            w_raw = self.w_captures[i]
            k_raw = self.k_captures[i]
            t_len = min(w_raw.shape[1], k_raw.shape[1], idle_mask_bt.shape[1])
            # RWKV-7 x070 decay computed OUTSIDE checkpointed layer frame:
            w_decay = torch.exp(-0.606531 * torch.sigmoid(w_raw[:, :t_len, :].float()))
            total = total + compute_pid_regularization_torch(
                w_decay, k_raw[:, :t_len, :].float(), idle_mask_bt[:, :t_len]
            )
        return total / float(n)

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear()


def _init_reserved_control_rows(rwkv_model: nn.Module) -> None:
    """Initialize unused vocab rows 65530..65535 near the existing embedding distribution."""
    emb = rwkv_model.get_input_embeddings().weight
    head = rwkv_model.get_output_embeddings().weight
    with torch.no_grad():
        mean_e = emb[:65529].float().mean(dim=0, keepdim=True)
        std_e = emb[:65529].float().std(dim=0, keepdim=True).clamp(min=1e-3)
        emb[CONTROL_ROW_START:CONTROL_ROW_END].copy_(
            (mean_e + 0.02 * std_e * torch.randn(6, emb.shape[1], device=emb.device)).to(emb.dtype)
        )
        mean_h = head[:65529].float().mean(dim=0, keepdim=True)
        std_h = head[:65529].float().std(dim=0, keepdim=True).clamp(min=1e-3)
        head[CONTROL_ROW_START:CONTROL_ROW_END].copy_(
            (mean_h + 0.02 * std_h * torch.randn(6, head.shape[1], device=head.device)).to(head.dtype)
        )


def _register_control_row_grad_masks(rwkv_model: nn.Module) -> list[Any]:
    """Allow gradients ONLY on reserved control token rows 65530..65535 (text vocab stays frozen)."""
    handles: list[Any] = []
    for p in (rwkv_model.get_input_embeddings().weight, rwkv_model.get_output_embeddings().weight):
        p.requires_grad_(True)

        def _hook(grad: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(grad)
            out[CONTROL_ROW_START:CONTROL_ROW_END] = grad[CONTROL_ROW_START:CONTROL_ROW_END]
            return out

        handles.append(p.register_hook(_hook))
    return handles


def _build_interleaved_single(
    rwkv_model: nn.Module,
    projector: CausalAudioProjector,
    sample: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splice projected audio embeddings into `-1` slots of `token_ids` (unpadded 1D)."""
    token_ids = sample["token_ids"].to(device)
    labels = sample["labels"].to(device)
    idle_mask = sample["idle_mask"].to(device)
    audio_feats = sample["audio_feats"].to(device=device, dtype=dtype)

    proj_audio = projector(audio_feats).reshape(-1, projector.config.rwkv_dim).to(dtype)

    audio_mask = token_ids == -1
    safe_ids = token_ids.clamp(min=0)
    emb_layer = rwkv_model.get_input_embeddings()
    base_embeds = emb_layer(safe_ids).to(dtype)

    n_slots = int(audio_mask.sum().item())
    n_use = min(n_slots, int(proj_audio.shape[0]))
    if n_use > 0:
        out_embeds = base_embeds.clone()
        slot_indices = torch.nonzero(audio_mask, as_tuple=False).squeeze(-1)[:n_use]
        out_embeds[slot_indices] = proj_audio[:n_use]
    else:
        out_embeds = base_embeds
    return out_embeds, labels, idle_mask


def _pad_to_bucket(
    items: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad a micro-batch to a fixed length bucket (128..1024) so Triton kernels stay cached."""
    max_seq = max(int(e.shape[0]) for e, _, _ in items)
    target_len = max_seq
    for b in (128, 256, 384, 512, 640, 768, 1024):
        if max_seq <= b:
            target_len = b
            break

    embeds_b: list[torch.Tensor] = []
    labels_b: list[torch.Tensor] = []
    idle_b: list[torch.Tensor] = []
    for e, l, m in items:
        pad_n = target_len - int(e.shape[0])
        if pad_n > 0:
            e = F.pad(e, (0, 0, 0, pad_n))
            l = F.pad(l, (0, pad_n), value=-100)
            m = F.pad(m, (0, pad_n), value=False)
        embeds_b.append(e)
        labels_b.append(l)
        idle_b.append(m)
    return torch.stack(embeds_b, dim=0), torch.stack(labels_b, dim=0), torch.stack(idle_b, dim=0)


def _build_interleaved_embeds(
    rwkv_model: nn.Module,
    projector: CausalAudioProjector,
    sample: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splice projected audio embeddings for a single sample `[1, T, D]`."""
    return _pad_to_bucket([_build_interleaved_single(rwkv_model, projector, sample, device, dtype)])


def _build_interleaved_batch(
    rwkv_model: nn.Module,
    projector: CausalAudioProjector,
    samples: list[dict[str, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Splice projected audio embeddings for a micro-batch `[B, T, D]`."""
    singles = [_build_interleaved_single(rwkv_model, projector, s, device, dtype) for s in samples]
    return _pad_to_bucket(singles)


def _weighted_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    control_weight: float = 3.0,
) -> torch.Tensor:
    shift_labels = labels[:, 1:].reshape(-1)
    valid = shift_labels != -100
    if not valid.any():
        return torch.zeros((), device=logits.device, dtype=torch.float32)

    valid_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])[valid].float()
    target_valid = shift_labels[valid]
    per_tok = F.cross_entropy(valid_logits, target_valid, reduction="none")
    weights = torch.ones_like(per_tok)
    if control_weight > 1.0:
        # Class-balanced control token weighting so rarer action tokens (RESPONSE, INTERRUPTED)
        # never collapse to majority IGNORE / INCOMPLETE classes.
        scale = control_weight / 3.0
        per_class = (
            (int(ControlTokenId.IGNORE), 2.0 * scale),
            (int(ControlTokenId.INCOMPLETE), 2.5 * scale),
            (int(ControlTokenId.RESPONSE), 6.0 * scale),
            (int(ControlTokenId.INTERRUPTED), 8.0 * scale),
            (int(ControlTokenId.EOT), 2.0 * scale),
        )
        for cid, w_val in per_class:
            weights = torch.where(target_valid == cid, torch.full_like(weights, w_val), weights)
    return (per_tok * weights).sum() / weights.sum().clamp(min=1e-6)


@torch.no_grad()
def evaluate_model(
    rwkv_model: nn.Module,
    projector: CausalAudioProjector,
    val_dataset: ShardedDuplexDataset,
    device: torch.device,
    dtype: torch.dtype,
    max_samples: int = 64,
) -> dict[str, float]:
    rwkv_model.eval()
    projector.eval()
    n_eval = min(len(val_dataset), max_samples)
    losses: list[float] = []
    correct_by_id = {cid: 0 for cid in SUPERVISED_CONTROL_IDS}
    total_by_id = {cid: 0 for cid in SUPERVISED_CONTROL_IDS}
    ctrl3_ids = (
        int(ControlTokenId.INCOMPLETE),
        int(ControlTokenId.IGNORE),
        int(ControlTokenId.RESPONSE),
    )
    ctrl3_correct = {cid: 0 for cid in ctrl3_ids}
    ctrl3_total = {cid: 0 for cid in ctrl3_ids}

    for i in range(n_eval):
        sample = val_dataset[i]
        embeds, labels, _idle = _build_interleaved_embeds(rwkv_model, projector, sample, device, dtype)
        out = rwkv_model(inputs_embeds=embeds, use_cache=False)
        loss = _weighted_ce_loss(out.logits, labels, control_weight=1.0)
        losses.append(float(loss.item()))

        shift_logits = out.logits[:, :-1, :].reshape(-1, out.logits.shape[-1])
        preds = shift_logits.argmax(dim=-1)
        tgts = labels[:, 1:].reshape(-1)
        for cid in SUPERVISED_CONTROL_IDS:
            m = tgts == cid
            cnt = int(m.sum().item())
            if cnt > 0:
                total_by_id[cid] += cnt
                correct_by_id[cid] += int((preds[m] == cid).sum().item())

        # 3-way control-token decision accuracy (matches inference-time Phase2ControlTokenArbitrator)
        c3_logits = shift_logits[:, list(ctrl3_ids)]
        c3_preds = c3_logits.argmax(dim=-1)
        for pos_idx, cid in enumerate(ctrl3_ids):
            m = tgts == cid
            cnt = int(m.sum().item())
            if cnt > 0:
                ctrl3_total[cid] += cnt
                ctrl3_correct[cid] += int((c3_preds[m] == pos_idx).sum().item())

    rwkv_model.train()
    projector.train()

    metrics: dict[str, float] = {
        "val_loss": round(sum(losses) / max(1, len(losses)), 4),
    }
    name_map = {
        int(ControlTokenId.INCOMPLETE): "acc_incomplete",
        int(ControlTokenId.IGNORE): "acc_ignore",
        int(ControlTokenId.RESPONSE): "acc_response",
        int(ControlTokenId.INTERRUPTED): "acc_interrupted",
    }
    tot_c = 0
    tot_n = 0
    for cid, key in name_map.items():
        if total_by_id[cid] > 0:
            metrics[key] = round(correct_by_id[cid] / total_by_id[cid], 4)
            tot_c += correct_by_id[cid]
            tot_n += total_by_id[cid]
    metrics["acc_control_overall"] = round(tot_c / max(1, tot_n), 4)

    c3_c = 0
    c3_n = 0
    for cid, key in (
        (int(ControlTokenId.INCOMPLETE), "ctrl3_incomplete"),
        (int(ControlTokenId.IGNORE), "ctrl3_ignore"),
        (int(ControlTokenId.RESPONSE), "ctrl3_response"),
    ):
        if ctrl3_total[cid] > 0:
            metrics[key] = round(ctrl3_correct[cid] / ctrl3_total[cid], 4)
            c3_c += ctrl3_correct[cid]
            c3_n += ctrl3_total[cid]
    metrics["ctrl3_overall"] = round(c3_c / max(1, c3_n), 4)
    return metrics


def _save_stage_checkpoint(
    out_dir: Path,
    stage_name: str,
    step: int,
    projector: CausalAudioProjector,
    rwkv_model: nn.Module,
    metrics: dict[str, Any],
) -> None:
    ckpt_dir = out_dir / f"ckpt_{stage_name}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    projector.save_checkpoint(ckpt_dir / "audio_projector.pt", extra={"stage": stage_name, "step": step})
    control_rows = {
        "emb_control_rows": rwkv_model.get_input_embeddings().weight[CONTROL_ROW_START:CONTROL_ROW_END].detach().cpu(),
        "head_control_rows": rwkv_model.get_output_embeddings().weight[CONTROL_ROW_START:CONTROL_ROW_END].detach().cpu(),
        "row_start": CONTROL_ROW_START,
        "row_end": CONTROL_ROW_END,
    }
    torch.save(control_rows, str(ckpt_dir / "control_token_rows.pt"))
    if hasattr(rwkv_model, "save_pretrained"):
        try:
            # Saves only lightweight LoRA adapter if PEFT-wrapped
            from peft import PeftModel

            if isinstance(rwkv_model, PeftModel):
                rwkv_model.save_pretrained(str(ckpt_dir / "lora_adapter"))
        except Exception:
            pass
    (ckpt_dir / "metrics.json").write_text(json.dumps({"step": step, **metrics}, indent=2), encoding="utf-8")
    print(f"[checkpoint] Saved {ckpt_dir} (step={step}, metrics={metrics})")


def _run_stage(
    stage_name: str,
    steps: int,
    lr_proj: float,
    lr_lora: float,
    rwkv_model: nn.Module,
    projector: CausalAudioProjector,
    train_ds: ShardedDuplexDataset,
    val_ds: ShardedDuplexDataset,
    cfg: TrainL2Config,
    device: torch.device,
    dtype: torch.dtype,
    pid_tracker: PIDDecayHookTracker | None = None,
) -> dict[str, float]:
    proj_params = [p for p in projector.parameters() if p.requires_grad]
    ctrl_params: list[torch.nn.Parameter] = []
    lora_params: list[torch.nn.Parameter] = []
    for p in rwkv_model.parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and p.shape[0] == 65536:
            ctrl_params.append(p)
        else:
            lora_params.append(p)

    param_groups: list[dict[str, Any]] = []
    if proj_params:
        param_groups.append({"params": proj_params, "lr": lr_proj, "base_lr": lr_proj, "weight_decay": 0.01})
    if ctrl_params:
        # Zero weight decay on emb/head matrices so frozen text rows 0..65529 stay bitwise unchanged!
        param_groups.append({"params": ctrl_params, "lr": lr_proj, "base_lr": lr_proj, "weight_decay": 0.0})
    if lora_params:
        param_groups.append({"params": lora_params, "lr": lr_lora, "base_lr": lr_lora, "weight_decay": 0.01})

    trainable_params = proj_params + ctrl_params + lora_params
    n_trainable = (
        sum(p.numel() for p in proj_params)
        + sum(6 * p.shape[1] for p in ctrl_params)
        + sum(p.numel() for p in lora_params)
    )
    print(
        f"\n=== Starting Stage {stage_name} | steps={steps} | mb={cfg.micro_batch_size}x{cfg.grad_accum} | "
        f"lr_proj={lr_proj:.1e} lr_lora={lr_lora:.1e} | eff_trainable~{n_trainable:,} ===",
        flush=True,
    )

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95))
    rwkv_model.train()
    projector.train()

    order = list(range(len(train_ds)))
    rng = random.Random(cfg.seed + hash(stage_name) % 1000)
    rng.shuffle(order)
    cursor = 0

    out_path = Path(cfg.output_dir)
    warmup = max(2, min(50, steps // 10))
    t0 = time.perf_counter()
    last_eval: dict[str, float] = {}

    for step in range(1, steps + 1):
        # Cosine LR schedule with linear warmup applied per parameter group
        if step <= warmup:
            scale = step / float(warmup)
        else:
            prog = (step - warmup) / float(max(1, steps - warmup))
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * scale
        cur_lr = optimizer.param_groups[-1]["lr"]

        optimizer.zero_grad(set_to_none=True)
        ce_accum = 0.0
        pid_accum = 0.0
        valid_micros = 0

        for _ in range(cfg.grad_accum):
            batch_samples: list[dict[str, torch.Tensor]] = []
            for _b in range(max(1, cfg.micro_batch_size)):
                if cursor >= len(order):
                    rng.shuffle(order)
                    cursor = 0
                batch_samples.append(train_ds[order[cursor]])
                cursor += 1

            if pid_tracker is not None:
                pid_tracker.clear()
                pid_tracker.enabled = True

            embeds, labels, idle_mask = _build_interleaved_batch(
                rwkv_model, projector, batch_samples, device, dtype
            )
            out = rwkv_model(inputs_embeds=embeds, use_cache=False)
            ce_loss = _weighted_ce_loss(out.logits, labels, control_weight=cfg.control_token_weight)

            if pid_tracker is not None:
                pid_tracker.enabled = False
                l_pid = pid_tracker.compute_loss(idle_mask)
                pid_tracker.clear()
                total_loss = ce_loss + cfg.pid_loss_weight * l_pid
                pid_val = float(l_pid.detach().item())
            else:
                total_loss = ce_loss
                pid_val = 0.0

            if not torch.isfinite(total_loss):
                print(f"[warn] stage={stage_name} step={step}: non-finite loss, skipping micro-step")
                continue

            (total_loss / float(cfg.grad_accum)).backward()
            ce_accum += float(ce_loss.detach().item())
            pid_accum += pid_val
            valid_micros += 1

        if valid_micros == 0:
            continue

        gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        if torch.isfinite(gnorm):
            optimizer.step()

        if step == 1 or step % 10 == 0 or step == steps:
            peak_gb = torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0
            elapsed = time.perf_counter() - t0
            print(
                f"[Stage {stage_name}] step {step:4d}/{steps} | "
                f"ce={ce_accum / valid_micros:.4f} | pid={pid_accum / valid_micros:.5f} | "
                f"lr={cur_lr:.2e} | gnorm={float(gnorm):.2f} | peak={peak_gb:.2f}GB | {elapsed:.1f}s",
                flush=True,
            )

        if step % cfg.eval_every_steps == 0 or step == steps:
            last_eval = evaluate_model(rwkv_model, projector, val_ds, device, dtype)
            print(f"[Stage {stage_name} EVAL step={step}] {last_eval}", flush=True)

        if step % cfg.save_every_steps == 0 or step == steps:
            _save_stage_checkpoint(out_path, stage_name, step, projector, rwkv_model, last_eval)

    return last_eval


def run_training(cfg: TrainL2Config) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    out_path = Path(cfg.output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    # 1. Load dataset shards (or generate tiny smoke shards)
    if cfg.smoke:
        shard_paths = make_synthetic_smoke_shards(out_path / "smoke_data", encoder_dim=cfg.encoder_dim)
        cfg.steps_stage_2_1 = 4
        cfg.steps_stage_2_2 = 4
        cfg.steps_stage_2_3 = 4
        cfg.micro_batch_size = 1
        cfg.grad_accum = 2
        cfg.eval_every_steps = 4
        cfg.save_every_steps = 4
    else:
        shard_paths = sorted(glob.glob(str(Path(cfg.data_dir) / "*.pt")))
        if not shard_paths:
            raise FileNotFoundError(f"No .pt shards found in {cfg.data_dir}")

    full_ds = ShardedDuplexDataset(shard_paths, max_seq_len=cfg.max_seq_len)
    n_val = max(4, int(len(full_ds) * cfg.val_ratio))
    val_ds = ShardedDuplexDataset(shard_paths[:1], max_seq_len=cfg.max_seq_len)
    val_ds.samples = full_ds.samples[-n_val:]
    train_ds = ShardedDuplexDataset(shard_paths[:1], max_seq_len=cfg.max_seq_len)
    train_ds.samples = full_ds.samples[:-n_val] if len(full_ds) > n_val else full_ds.samples
    print(f"[data] train_windows={len(train_ds)} | val_windows={len(val_ds)} | device={device} | dtype={dtype}")

    # 2. Load BlinkDL RWKV-7 `.pth` into FLA for fast Triton chunked training
    print(f"[model] Loading BlinkDL RWKV-7 from {cfg.base_pth} ...")
    rwkv_model, rwkv_cfg_dict, original_shapes = load_blinkdl_pth_into_fla(cfg.base_pth, dtype=dtype)
    rwkv_model.to(device)
    total_vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if device.type == "cuda"
        else 0.0
    )
    use_gc = (
        cfg.grad_checkpointing
        if cfg.grad_checkpointing is not None
        else (total_vram_gb < 38.0)
    )
    print(f"[model] GPU VRAM={total_vram_gb:.1f}GB | grad_checkpointing={use_gc}", flush=True)
    if use_gc and hasattr(rwkv_model, "gradient_checkpointing_enable"):
        try:
            rwkv_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            rwkv_model.gradient_checkpointing_enable()
    _init_reserved_control_rows(rwkv_model)

    proj_cfg = AudioProjectorConfig(
        encoder_dim=cfg.encoder_dim,
        rwkv_dim=int(rwkv_cfg_dict["hidden_size"]),
        downsample_stride=cfg.downsample_stride,
        mlp_hidden_dim=int(rwkv_cfg_dict["hidden_size"]),
    )
    projector = CausalAudioProjector(proj_cfg).to(device=device, dtype=dtype)

    # Freeze all base RWKV weights initially
    for p in rwkv_model.parameters():
        p.requires_grad_(False)
    grad_mask_handles = _register_control_row_grad_masks(rwkv_model)

    results: dict[str, Any] = {"rwkv_config": rwkv_cfg_dict}

    # --- Stage 2.1: Acoustic Alignment Warmup (Projector + Control Token rows only) ---
    if cfg.stage in ("2.1", "all"):
        results["stage_2_1"] = _run_stage(
            "2.1",
            cfg.steps_stage_2_1,
            cfg.lr_stage_2_1,
            0.0,
            rwkv_model,
            projector,
            train_ds,
            val_ds,
            cfg,
            device,
            dtype,
        )

    # --- Attach PEFT LoRA for Stage 2.2 / 2.3 ---
    if cfg.stage in ("2.2", "2.3", "all"):
        from peft import LoraConfig, get_peft_model

        for h in grad_mask_handles:
            h.remove()
        grad_mask_handles.clear()

        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["r_proj", "k_proj", "v_proj", "o_proj", "key", "value"],
        )
        rwkv_model = get_peft_model(rwkv_model, lora_cfg)
        grad_mask_handles = _register_control_row_grad_masks(rwkv_model)

    # --- Stage 2.2: Turn-Taking Control Token Fine-Tuning ---
    if cfg.stage in ("2.2", "all"):
        results["stage_2_2"] = _run_stage(
            "2.2",
            cfg.steps_stage_2_2,
            cfg.lr_stage_2_2_proj,
            cfg.lr_stage_2_2_lora,
            rwkv_model,
            projector,
            train_ds,
            val_ds,
            cfg,
            device,
            dtype,
        )

    # --- Stage 2.3: Full-Duplex Overlap + L_PID Silence Identity Regularization ---
    if cfg.stage in ("2.3", "all"):
        pid_tracker = PIDDecayHookTracker(rwkv_model, layer_stride=4)
        try:
            results["stage_2_3"] = _run_stage(
                "2.3",
                cfg.steps_stage_2_3,
                cfg.lr_stage_2_3_proj,
                cfg.lr_stage_2_3_lora,
                rwkv_model,
                projector,
                train_ds,
                val_ds,
                cfg,
                device,
                dtype,
                pid_tracker=pid_tracker,
            )
        finally:
            pid_tracker.remove()

    for h in grad_mask_handles:
        h.remove()

    # 3. Export final artifacts (AudioProjector + merged BlinkDL `.pth` for rwkv_lightning_cuda!)
    final_dir = out_path / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    projector.save_checkpoint(final_dir / "audio_projector.pt", extra=results)

    if cfg.export_merged_pth:
        print("[export] Merging LoRA and converting back to BlinkDL .pth for rwkv_lightning_cuda ...")
        merged_model = rwkv_model.merge_and_unload() if hasattr(rwkv_model, "merge_and_unload") else rwkv_model
        merged_pth = export_fla_to_blinkdl_pth(
            merged_model,
            final_dir / "rwkv7_l2_duplex_merged.pth",
            original_shapes=original_shapes,
            dtype=torch.bfloat16,
        )
        results["merged_pth"] = str(merged_pth)
        print(f"[export] Saved rwkv_lightning_cuda compatible model: {merged_pth}")

    (final_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RWKV-7 Phase 2 L2 Full-Duplex Model")
    parser.add_argument("--base-pth", type=str, required=True)
    parser.add_argument("--data-dir", type=str, default="/content/data/smoothconv_shards")
    parser.add_argument("--output-dir", type=str, default="/content/outputs/rwkv7_l2")
    parser.add_argument("--stage", choices=["2.1", "2.2", "2.3", "all"], default="all")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--steps-2-1", type=int, default=600)
    parser.add_argument("--steps-2-2", type=int, default=1000)
    parser.add_argument("--steps-2-3", type=int, default=600)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-export-merged", action="store_true")
    args = parser.parse_args()

    cfg = TrainL2Config(
        base_pth=args.base_pth,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        stage=args.stage,
        lora_r=args.lora_r,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        steps_stage_2_1=args.steps_2_1,
        steps_stage_2_2=args.steps_2_2,
        steps_stage_2_3=args.steps_2_3,
        smoke=args.smoke,
        export_merged_pth=not args.no_export_merged,
    )
    summary = run_training(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
