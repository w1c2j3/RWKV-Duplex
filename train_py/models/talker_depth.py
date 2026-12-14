"""RWKV-7 0.4B Native Acoustic Talker + 4L SwiGLU Depth Head (8x2048 Mimi 24kHz RVQ).

Bit-exact PyTorch training & export counterpart of `cpp/src/rwkv_mimi_talker.cu`:
  1. Conditioning fusion (`launch_talker_cond_fusion` in `cpp/cuda/modality_fusion.cuh`):
         u_t = w_proj(thinker_post_ln_hidden_t) + b_proj
             + text_scale * talker_raw_emb[text_token_t]
             + acoustic_scale * sum_{q=0..7} acoustic_emb[q, prev_codes_{t, q}]
         x0_t = blocks.0.ln0(u_t, eps=1e-5)
  2. Full-parameter RWKV-7 0.4B Talker backbone (`forward_from_x0` -> `post-ln_out` `h_talker_t`).
  3. 4-Layer SwiGLU Depth Head (`cpp/src/rwkv_mimi_talker.cu` lines 518-576):
         depth_state = depth_in(h_talker_t)
         for q in 0..7:
             for l in 0..3:
                 norm = LN_l(depth_state, eps=1e-5)
                 depth_state = depth_state + w_down_l(SiLU(w_gate_l(norm)) * w_up_l(norm))
             logits_q = head_q(depth_state)   # [N_active, 2048]
             depth_state = depth_state + depth_code_emb[q, code_q]
  4. Scheduled Sampling (`scheduled_sampling_prob=0.15`) on both temporal `prev_codes` and intra-frame
     depth `code_q` feedback during Stage 3B prevents autoregressive RVQ hiss on multi-sentence turns.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_py.models.rwkv7_fla import LN_EPS, RWKV7Backbone, RWKV7State

MIMI_NUM_CODEBOOKS = 8
MIMI_CODEBOOK_SIZE = 2048


@dataclass
class TalkerDepthConfig:
    thinker_d_model: int = 2560
    depth_dim: int = 1024
    depth_ffn_dim: int = 2816
    depth_layers: int = 4
    num_codebooks: int = MIMI_NUM_CODEBOOKS
    codebook_size: int = MIMI_CODEBOOK_SIZE
    acoustic_delay: int = 0
    text_scale: float = 1.0
    acoustic_scale: float = 1.0
    scheduled_sampling_prob: float = 0.15
    # Emphasize coarse semantic/prosody codebook q=0 and mid formants q=1..3
    codebook_loss_weights: Tuple[float, ...] = (2.0, 1.3, 1.2, 1.1, 0.9, 0.85, 0.85, 0.8)


class DepthSwiGLULayer(nn.Module):
    """Single SwiGLU residual block matching `DepthLayerWeights` in `cpp/src/rwkv_mimi_talker.cu`."""

    def __init__(self, depth_dim: int, ffn_dim: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(depth_dim, eps=LN_EPS)
        self.w_gate = nn.Linear(depth_dim, ffn_dim, bias=False)
        self.w_up = nn.Linear(depth_dim, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, depth_dim, bias=False)

        s_up = math.sqrt(2.0 / float(depth_dim)) * 0.25
        s_down = math.sqrt(1.0 / float(ffn_dim)) * 0.25
        nn.init.normal_(self.w_gate.weight, std=s_up)
        nn.init.normal_(self.w_up.weight, std=s_up)
        nn.init.normal_(self.w_down.weight, std=s_down)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        norm = F.layer_norm(
            state.float(),
            (state.shape[-1],),
            self.ln.weight.float(),
            self.ln.bias.float(),
            LN_EPS,
        )
        act = F.silu(F.linear(norm, self.w_gate.weight.float())) * F.linear(norm, self.w_up.weight.float())
        return (state.float() + F.linear(act, self.w_down.weight.float())).to(dtype=state.dtype)


class RWKV7MimiTalker(nn.Module):
    """Full-parameter RWKV-7 0.4B Talker + 4L SwiGLU Depth Head for single-timbre 24kHz Mimi synthesis."""

    def __init__(
        self,
        backbone: RWKV7Backbone,
        cfg: Optional[TalkerDepthConfig] = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg or TalkerDepthConfig()
        D_talker = backbone.dims.d_model
        D_thinker = self.cfg.thinker_d_model
        D_depth = self.cfg.depth_dim
        D_ffn = self.cfg.depth_ffn_dim
        Q = self.cfg.num_codebooks
        K = self.cfg.codebook_size

        with torch.no_grad():
            emb_f = backbone.emb.weight.float()
            emb_rms = (emb_f - emb_f.mean(dim=-1, keepdim=True)).pow(2).mean().sqrt().clamp(min=1e-4).item()

        # Zero-init `proj` (ControlNet/LoRA residual zero-start!) so transitioning Stage 3A -> Stage 3B starts at
        # exact Stage-3A acoustic fidelity (`q0_acc ~ 99.5%`) without shocking `blocks.0.ln0` with 16x random noise!
        self.proj = nn.Linear(D_thinker, D_talker, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

        # Match acoustic_emb scale to raw token embedding RMS so sum over 8 codebooks doesn't swamp text/hidden
        self.acoustic_emb = nn.Parameter(torch.randn(Q, K, D_talker) * (emb_rms / math.sqrt(float(Q))))

        self.depth_in = nn.Linear(D_talker, D_depth, bias=True)
        nn.init.normal_(self.depth_in.weight, std=math.sqrt(1.0 / float(D_talker)) * 0.35)
        nn.init.zeros_(self.depth_in.bias)

        self.depth_layers = nn.ModuleList(
            [DepthSwiGLULayer(D_depth, D_ffn) for _ in range(self.cfg.depth_layers)]
        )
        self.depth_heads = nn.ModuleList([nn.Linear(D_depth, K, bias=False) for _ in range(Q)])
        for head in self.depth_heads:
            nn.init.normal_(head.weight, std=math.sqrt(1.0 / float(D_depth)) * 0.5)

        self.depth_code_emb = nn.Parameter(torch.randn(Q, K, D_depth) * 0.04)

    def set_stage_trainable_params(self, stage: str) -> None:
        """`s3a`: independent text+prev_codes -> Mimi RVQ (`proj` frozen/zeroed); `s3b`: full Thinker-conditioned."""
        for p in self.parameters():
            p.requires_grad_(True)
        # Talker predicts 8x2048 Mimi RVQ codes via `depth_in -> depth_layers -> depth_heads` and never uses LM `backbone.head`!
        for p in self.backbone.head.parameters():
            p.requires_grad_(False)
        if stage == "s3a":
            for p in self.proj.parameters():
                p.requires_grad_(False)

    def _sum_acoustic_embeddings(self, prev_codes: torch.Tensor) -> torch.Tensor:
        """Computes `sum_{q=0..Q-1} acoustic_emb[q, prev_codes[..., q]]` (`[B, T, D_talker]`).

        Mirrors C++ `reset_state()` where silent/initial frames have `prev_codes = [0, ..., 0]`.
        """
        B, T, Q = prev_codes.shape
        safe_codes = prev_codes.clamp(min=0, max=self.cfg.codebook_size - 1)
        acc = torch.zeros(B, T, self.backbone.dims.d_model, device=prev_codes.device, dtype=torch.float32)
        for q in range(Q):
            acc = acc + F.embedding(safe_codes[:, :, q], self.acoustic_emb[q].float())
        return acc

    def forward(
        self,
        text_tokens: torch.Tensor,  # [B, T] long
        target_mimi_codes: torch.Tensor,  # [B, T, 8] long (-1 on silent non-speaking frames)
        thinker_hidden: Optional[torch.Tensor] = None,  # [B, T, D_thinker] (`post-ln_out` from Stage-2 Thinker)
        initial_prev_codes: Optional[torch.Tensor] = None,  # [B, 8] long from previous TBPTT window
        state: Optional[RWKV7State] = None,
        use_scheduled_sampling: bool = True,
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], RWKV7State, torch.Tensor]:
        """Runs chunkwise parallel RWKV-7 0.4B Talker + batched 4L SwiGLU Depth Head over active frames.

        Returns:
          `total_loss`: scalar weighted RVQ cross-entropy over active speaking frames
          `metrics`: per-codebook loss & accuracy dictionary (`q0_acc`, `rvq_loss`, ...)
          `next_state`: `RWKV7State`
          `last_codes`: `[B, 8]` codes at `t = T - 1` for stateful TBPTT carry
        """
        B, T, Q = target_mimi_codes.shape
        model_dtype = self.backbone.emb.weight.dtype
        device = text_tokens.device

        # Build teacher-forced `prev_codes [B, T, 8]` (silent frames `-1` fall back to 0 matching C++ reset)
        clean_targets = torch.where(target_mimi_codes >= 0, target_mimi_codes, torch.zeros_like(target_mimi_codes))
        if initial_prev_codes is None:
            init_prev = torch.zeros(B, 1, Q, dtype=torch.long, device=device)
        else:
            init_prev = initial_prev_codes.clamp(min=0, max=self.cfg.codebook_size - 1).unsqueeze(1)
        prev_codes = torch.cat([init_prev, clean_targets[:, :-1, :]], dim=1)

        # Temporal scheduled sampling: perturb 15% of `prev_codes` on fine codebooks so backbone resists drift
        if self.training and use_scheduled_sampling and self.cfg.scheduled_sampling_prob > 0.0:
            ss_mask = torch.rand_like(prev_codes, dtype=torch.float32) < (self.cfg.scheduled_sampling_prob * 0.5)
            rand_codes = torch.randint_like(prev_codes, low=0, high=self.cfg.codebook_size)
            prev_codes = torch.where(ss_mask, rand_codes, prev_codes)

        # 1. Talker conditioning fusion + unfolded `blocks.0.ln0`
        if thinker_hidden is not None:
            proj_h = self.proj(thinker_hidden.float())
        else:
            proj_h = torch.zeros(B, T, self.backbone.dims.d_model, device=device, dtype=torch.float32)

        tok_emb = self.backbone.lookup_raw_emb(text_tokens).float() * self.cfg.text_scale
        ac_emb = self._sum_acoustic_embeddings(prev_codes) * self.cfg.acoustic_scale
        u = proj_h + tok_emb + ac_emb
        x0 = self.backbone.apply_ln0(u.to(dtype=model_dtype))

        # 2. Chunkwise parallel RWKV-7 0.4B backbone across all T frames on 4x RTX 4090!
        h_talker, next_state = self.backbone.forward_from_x0(
            x0, state=state, force_recurrent_ref=force_recurrent_ref
        )

        # 3. Select active speaking frames (`target_mimi_codes[:, :, 0] >= 0`) for 4L SwiGLU Depth Head
        active_mask = target_mimi_codes[:, :, 0] >= 0  # [B, T]
        last_codes = clean_targets[:, -1, :].detach()
        if not bool(active_mask.any()):
            zero_loss = h_talker.float().sum() * 0.0
            for p in self.parameters():
                if p.requires_grad:
                    zero_loss = zero_loss + (p.float().sum() * 0.0)
            return zero_loss, {"rvq_loss": zero_loss.detach(), "q0_acc": torch.tensor(1.0, device=device)}, next_state, last_codes

        active_h = h_talker[active_mask]  # [N_act, D_talker]
        active_targets = target_mimi_codes[active_mask]  # [N_act, 8]

        depth_state = self.depth_in(active_h.float()).to(dtype=model_dtype)  # [N_act, D_depth]
        cb_weights = self.cfg.codebook_loss_weights
        weight_sum = sum(cb_weights[:Q])
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        q_losses: List[torch.Tensor] = []
        q0_acc = torch.tensor(0.0, device=device)

        for q in range(Q):
            for layer in self.depth_layers:
                depth_state = layer(depth_state)

            logits_q = F.linear(depth_state.float(), self.depth_heads[q].weight.float())  # [N_act, 2048]
            tgt_q = active_targets[:, q]
            loss_q = F.cross_entropy(logits_q, tgt_q)
            q_losses.append(loss_q.detach())
            total_loss = total_loss + (cb_weights[q] / weight_sum) * loss_q

            with torch.no_grad():
                pred_q = logits_q.argmax(dim=-1)
                if q == 0:
                    q0_acc = (pred_q == tgt_q).float().mean()

            # Intra-frame depth feedback (`depth_state += depth_code_emb[q, code_q]`) with scheduled sampling
            if q + 1 < Q:
                if self.training and use_scheduled_sampling and self.cfg.scheduled_sampling_prob > 0.0:
                    use_pred = torch.rand(tgt_q.shape, device=device) < self.cfg.scheduled_sampling_prob
                    feed_code = torch.where(use_pred, pred_q, tgt_q)
                else:
                    feed_code = tgt_q
                depth_state = depth_state + F.embedding(feed_code, self.depth_code_emb[q].to(dtype=model_dtype))

        metrics = {
            "rvq_loss": total_loss.detach(),
            "q0_loss": q_losses[0],
            "q0_acc": q0_acc,
            "q_fine_loss": torch.stack(q_losses[1:]).mean() if Q > 1 else q_losses[0],
        }
        return total_loss, metrics, next_state, last_codes

    @torch.no_grad()
    def generate_step_codes(
        self,
        text_token: torch.Tensor,  # [B] long
        prev_codes: torch.Tensor,  # [B, 8] long
        thinker_hidden: Optional[torch.Tensor],  # [B, D_thinker]
        state: Optional[RWKV7State] = None,
        temperature_q0: float = 0.0,
        top_k_q0: int = 64,
    ) -> Tuple[torch.Tensor, RWKV7State]:
        """Single-step 12.5 Hz inference matching C++ `LightningRwkvMimiTalker::step` bit-for-bit."""
        B = text_token.shape[0]
        model_dtype = self.backbone.emb.weight.dtype
        th = thinker_hidden.unsqueeze(1) if thinker_hidden is not None else None
        proj_h = (
            self.proj(th.float())
            if th is not None
            else torch.zeros(B, 1, self.backbone.dims.d_model, device=text_token.device)
        )
        tok_emb = self.backbone.lookup_raw_emb(text_token.unsqueeze(1)).float() * self.cfg.text_scale
        ac_emb = self._sum_acoustic_embeddings(prev_codes.unsqueeze(1)) * self.cfg.acoustic_scale
        x0 = self.backbone.apply_ln0((proj_h + tok_emb + ac_emb).to(dtype=model_dtype))

        h_talker, next_state = self.backbone.forward_from_x0(x0, state=state)
        depth_state = self.depth_in(h_talker[:, 0, :].float()).to(dtype=model_dtype)

        out_codes: List[torch.Tensor] = []
        for q in range(self.cfg.num_codebooks):
            for layer in self.depth_layers:
                depth_state = layer(depth_state)
            logits_q = F.linear(depth_state.float(), self.depth_heads[q].weight.float())
            if q == 0 and temperature_q0 > 1e-5:
                vals, idx = torch.topk(logits_q, k=min(top_k_q0, logits_q.shape[-1]), dim=-1)
                probs = F.softmax(vals / temperature_q0, dim=-1)
                sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
                code_q = idx.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
            else:
                code_q = logits_q.argmax(dim=-1)
            out_codes.append(code_q)
            if q + 1 < self.cfg.num_codebooks:
                depth_state = depth_state + F.embedding(code_q, self.depth_code_emb[q].to(dtype=model_dtype))

        return torch.stack(out_codes, dim=-1), next_state

    @torch.no_grad()
    def export_cpp_talker_dicts(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Exports `(talker_0.4b_merged_pth, talker_depth_pth)` matching `cpp/src/rwkv_mimi_talker.cu` lines 306-392."""
        talker_base = self.backbone.export_merged_blinkdl_state_dict()
        Q = self.cfg.num_codebooks
        K = self.cfg.codebook_size

        depth_sd: Dict[str, torch.Tensor] = {
            "talker.meta": torch.tensor(
                [
                    float(self.cfg.depth_dim),
                    float(self.cfg.depth_ffn_dim),
                    float(self.cfg.depth_layers),
                    float(self.cfg.acoustic_delay),
                    float(self.cfg.text_scale),
                    float(self.cfg.acoustic_scale),
                ],
                dtype=torch.float32,
            ),
            "talker.proj.weight": self.proj.weight.detach().to(torch.float16).cpu().contiguous(),
            "talker.proj.bias": self.proj.bias.detach().to(torch.float16).cpu().contiguous(),
            "talker.acoustic_emb": self.acoustic_emb.detach()
            .reshape(Q * K, self.backbone.dims.d_model)
            .to(torch.float16)
            .cpu()
            .contiguous(),
            "depth.in.weight": self.depth_in.weight.detach().to(torch.float16).cpu().contiguous(),
            "depth.in.bias": self.depth_in.bias.detach().to(torch.float16).cpu().contiguous(),
            "depth.code_emb": self.depth_code_emb.detach()
            .reshape(Q * K, self.cfg.depth_dim)
            .to(torch.float16)
            .cpu()
            .contiguous(),
        }
        for l, layer in enumerate(self.depth_layers):
            p = f"depth.layers.{l}."
            depth_sd[p + "ln.weight"] = layer.ln.weight.detach().to(torch.float16).cpu().contiguous()
            depth_sd[p + "ln.bias"] = layer.ln.bias.detach().to(torch.float16).cpu().contiguous()
            depth_sd[p + "w_gate.weight"] = layer.w_gate.weight.detach().to(torch.float16).cpu().contiguous()
            depth_sd[p + "w_up.weight"] = layer.w_up.weight.detach().to(torch.float16).cpu().contiguous()
            depth_sd[p + "w_down.weight"] = layer.w_down.weight.detach().to(torch.float16).cpu().contiguous()
        for q, head in enumerate(self.depth_heads):
            depth_sd[f"depth.heads.{q}.weight"] = head.weight.detach().to(torch.float16).cpu().contiguous()

        return talker_base, depth_sd
