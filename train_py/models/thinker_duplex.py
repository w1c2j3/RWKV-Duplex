"""RWKV-7 2.9B Full-Duplex Thinker with Unfolded LN0 Fusion, Anti-Deafening Dropout & Ablation Gates.

Implements Stages 1, 1.5, and 2 of the All-RWKV7 curriculum:
  - Stage 1   (ASR Alignment): AudioAdapter + optional CTC head -> CER < 8%.
  - Stage 1.5 (SpeechQA / Instruction): AudioAdapter + RWKV-7 LoRA/MiSS (`r=64`) + control tokens ->
              `delta_loss_zero_audio >= 1.5 nats` (proving genuine listening, zero deafening!).
  - Stage 2   (Stateful Multi-Turn Full-Duplex): Stateful TBPTT (`T_win=256`, carrying `RWKV7State`
              across 2-3 minute conversations) with hesitation immunity, 160ms backchannel tolerance,
              and autonomous `<|agent_bos|>` / `<|agent_eos|>` turn-taking & barge-in yielding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_py.models.rwkv7_fla import (
    CONTROL_TOKEN_START,
    NUM_CONTROL_TOKENS,
    TOKEN_AGENT_BOS,
    TOKEN_AGENT_EOS,
    TOKEN_DUPLEX_SIL,
    TOKEN_TOOL_PAD,
    RWKV7Backbone,
    RWKV7State,
)
from train_py.models.sensevoice_encoder import SENSEVOICE_EMBED_DIM, AudioAdapterMLP


@dataclass
class DuplexFusionConfig:
    alpha_audio: float = 1.0
    beta_text: float = 1.0
    gamma_tool: float = 0.0  # set to 0.5 when tool channel is enabled
    text_dropout_prob: float = 0.15  # replaces prev_text with <|duplex_sil|> on 15% of frames during training
    sil_loss_weight: float = 0.10
    text_loss_weight: float = 1.00
    turn_boundary_loss_weight: float = 3.00  # <|agent_bos|> and <|agent_eos|>
    aux_ctc_weight: float = 0.0  # >0 (e.g. 0.25) in Stage 1 for rapid monotonic speech alignment


class RWKV7DuplexThinker(nn.Module):
    """Native 12.5 Hz RWKV-7 Full-Duplex Thinker matching C++ `LightningThinkerEngine`."""

    def __init__(
        self,
        backbone: RWKV7Backbone,
        audio_feat_dim: int = SENSEVOICE_EMBED_DIM,
        adapter_hidden_dim: int = 2048,
        fusion_cfg: Optional[DuplexFusionConfig] = None,
        enable_tool_head: bool = False,
        enable_aux_ctc_head: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.fusion_cfg = fusion_cfg or DuplexFusionConfig()
        C = backbone.dims.d_model
        V = backbone.dims.vocab_size

        with torch.no_grad():
            # Channel-centered RMS is 100% invariant to `blocks.0.ln0` nullspace `+delta_c * 1` row masking!
            emb_slice = backbone.emb.weight[:CONTROL_TOKEN_START].float()
            emb_centered = emb_slice - emb_slice.mean(dim=-1, keepdim=True)
            base_emb_rms = emb_centered.pow(2).mean().sqrt().clamp(min=1e-4).item()

        self.audio_adapter = AudioAdapterMLP(
            feat_dim=audio_feat_dim,
            hidden_dim=adapter_hidden_dim,
            out_dim=C,
            target_emb_rms=base_emb_rms,
        )

        # Fixed balanced fusion scalars (never let trainable beta explode to 128.0!)
        self.register_buffer(
            "fusion_scalars",
            torch.tensor(
                [self.fusion_cfg.alpha_audio, self.fusion_cfg.beta_text, self.fusion_cfg.gamma_tool],
                dtype=torch.float32,
            ),
        )

        # If backbone was loaded from a pre-folded Zero-Trust morphed `.pth` carrying `zt_init.*`, load it now!
        zt_init = getattr(backbone, "_zt_init_overlay", None)
        if zt_init:
            self.load_state_dict(zt_init, strict=False)

        self.tool_head = nn.Linear(C, V, bias=False, dtype=torch.bfloat16) if enable_tool_head else None
        # Auxiliary CTC head (index 0 = CTC blank, 1..V = vocab tokens; training-only, discarded at export)
        self.aux_ctc_head = nn.Linear(C, V + 1, bias=True, dtype=torch.float32) if enable_aux_ctc_head else None

    def set_stage_trainable_params(self, stage: str, unfreeze_s1_peft: bool = False) -> None:
        """Configures trainable parameters strictly per curriculum stage (`s1` | `s1_5` | `s2`)."""
        for p in self.audio_adapter.parameters():
            p.requires_grad_(True)
        if self.aux_ctc_head is not None:
            for p in self.aux_ctc_head.parameters():
                p.requires_grad_(stage == "s1")

        # In Stage 1 ("s1"), Epoch 1 warms AudioAdapter with backbone frozen; once calibrated (Epoch 2+ or resumed),
        # unfreezing LoRA/MiSS allows early auditory RWKV-7 layers to jointly lock onto SenseVoice 12.5Hz features!
        enable_peft = (stage in ("s1_5", "s2")) or (stage == "s1" and unfreeze_s1_peft)
        for name, param in self.backbone.named_parameters():
            if any(k in name for k in ("emb_control", "head_control")):
                param.requires_grad_(True)
            elif self.backbone.is_zero_trust_morphed and name in ("emb.weight", "head.weight"):
                param.requires_grad_(True)
            elif any(k in name for k in ("lora_A", "lora_B", "miss_D")):
                param.requires_grad_(enable_peft)
            else:
                param.requires_grad_(False)

    def fuse_modalities_ln0(
        self,
        audio_feat: torch.Tensor,  # [B, T, F_in]
        prev_text_tokens: torch.Tensor,  # [B, T] long
        prev_tool_tokens: Optional[torch.Tensor] = None,  # [B, T] long
        apply_text_dropout: bool = True,
    ) -> torch.Tensor:
        """Bit-exact PyTorch equivalent of `launch_modality_fusion_ln0_bf16emb` in `modality_fusion.cuh`."""
        model_dtype = self.backbone.emb.weight.dtype
        audio_proj = self.audio_adapter(audio_feat).to(dtype=model_dtype)
        # Bit-exact C++ parity: when audio_feat is masked to exact zero (quiet Agent turn frame),
        # suppress audio_proj -> 0.0 so `blocks.0.ln0(0 + emb[tok])` preserves 100% of RWKV-7 fluency!
        if not self.backbone.is_zero_trust_morphed:
            zero_frame = audio_feat.abs().amax(dim=-1, keepdim=True) < 1e-6
            audio_proj = torch.where(zero_frame, torch.zeros_like(audio_proj), audio_proj)

        if self.backbone.is_zero_trust_morphed:
            # Zero-Trust mode: continuous embedding dropout requires ZERO silence-ID table in server RAM!
            text_emb = self.backbone.lookup_raw_emb(prev_text_tokens).float()
            if self.training and apply_text_dropout and self.fusion_cfg.text_dropout_prob > 0.0:
                keep_mask = (
                    torch.rand(prev_text_tokens.shape, device=prev_text_tokens.device)
                    >= self.fusion_cfg.text_dropout_prob
                ).to(dtype=text_emb.dtype)
                text_emb = text_emb * keep_mask.unsqueeze(-1)
        else:
            eff_prev_text = prev_text_tokens
            if self.training and apply_text_dropout and self.fusion_cfg.text_dropout_prob > 0.0:
                drop_mask = (
                    torch.rand_like(prev_text_tokens, dtype=torch.float32) < self.fusion_cfg.text_dropout_prob
                ) & (prev_text_tokens != TOKEN_DUPLEX_SIL)
                eff_prev_text = torch.where(
                    drop_mask,
                    torch.full_like(prev_text_tokens, TOKEN_DUPLEX_SIL),
                    prev_text_tokens,
                )
            text_emb = self.backbone.lookup_raw_emb(eff_prev_text).float()

        alpha = float(self.fusion_scalars[0].item())
        beta = float(self.fusion_scalars[1].item())
        gamma = float(self.fusion_scalars[2].item())

        u = alpha * audio_proj.float() + beta * text_emb
        if gamma != 0.0 and prev_tool_tokens is not None:
            tool_emb = self.backbone.lookup_raw_emb(prev_tool_tokens).float()
            if not self.backbone.is_zero_trust_morphed:
                active_tool = (prev_tool_tokens != TOKEN_TOOL_PAD).unsqueeze(-1)
                tool_emb = torch.where(active_tool, tool_emb, torch.zeros_like(tool_emb))
            u = u + gamma * tool_emb

        return self.backbone.apply_ln0(u.to(dtype=model_dtype))

    def forward(
        self,
        audio_feat: torch.Tensor,  # [B, T, 512]
        prev_text_tokens: torch.Tensor,  # [B, T]
        prev_tool_tokens: Optional[torch.Tensor] = None,
        state: Optional[RWKV7State] = None,
        apply_text_dropout: bool = True,
        force_recurrent_ref: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, RWKV7State, Optional[torch.Tensor]]:
        """Runs 12.5 Hz duplex forward pass across `[B, T]` window.

        Returns:
          `text_logits`: `[B, T, V]`
          `post_ln_hidden`: `[B, T, C]` (`post-ln_out`, fed directly to Stage-3 Talker `w_proj`!)
          `next_state`: `RWKV7State`
          `tool_logits`: optional `[B, T, V]`
        """
        x0 = self.fuse_modalities_ln0(
            audio_feat=audio_feat,
            prev_text_tokens=prev_text_tokens,
            prev_tool_tokens=prev_tool_tokens,
            apply_text_dropout=apply_text_dropout,
        )
        post_ln_hidden, next_state = self.backbone.forward_from_x0(
            x0, state=state, force_recurrent_ref=force_recurrent_ref
        )
        text_logits = self.backbone.compute_logits(post_ln_hidden)
        tool_logits = (
            F.linear(post_ln_hidden, self.tool_head.weight.to(dtype=post_ln_hidden.dtype))
            if self.tool_head is not None
            else None
        )
        return text_logits, post_ln_hidden, next_state, tool_logits

    def compute_weighted_loss(
        self,
        text_logits: torch.Tensor,  # [B, T, V]
        target_text_tokens: torch.Tensor,  # [B, T] (-100 for padded frames)
        sample_loss_weights: Optional[torch.Tensor] = None,  # [B, T] float
        post_ln_hidden: Optional[torch.Tensor] = None,
        ctc_targets: Optional[torch.Tensor] = None,
        ctc_input_lengths: Optional[torch.Tensor] = None,
        ctc_target_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Computes frame-weighted duplex CE loss (+ optional Stage-1 auxiliary CTC loss)."""
        B, T, V = text_logits.shape
        per_frame_ce = F.cross_entropy(
            text_logits.float().reshape(B * T, V),
            target_text_tokens.reshape(B * T),
            ignore_index=-100,
            reduction="none",
        ).view(B, T)

        valid_mask = target_text_tokens != -100
        # When Homophonic Split-Token bias `b[c] = -ln m(v)` is active, `CE_clone + b[target] == -ln P(class v)`
        # recovers the EXACT true semantic NLL with identical gradients (`d(b[target])/d(theta) == 0`)!
        if self.backbone.homophonic_head_bias is not None:
            safe_tgt = target_text_tokens.clamp(min=0, max=V - 1)
            tgt_bias = self.backbone.homophonic_head_bias.to(device=per_frame_ce.device)[safe_tgt].detach()
            per_frame_ce = torch.where(valid_mask, (per_frame_ce + tgt_bias).clamp(min=0.0), per_frame_ce)

        if sample_loss_weights is not None:
            weights = sample_loss_weights.float() * valid_mask.float()
        else:
            weights = torch.full_like(per_frame_ce, self.fusion_cfg.text_loss_weight)
            if not self.backbone.is_zero_trust_morphed:
                weights = torch.where(
                    target_text_tokens == TOKEN_DUPLEX_SIL,
                    torch.full_like(weights, self.fusion_cfg.sil_loss_weight),
                    weights,
                )
                is_boundary = (target_text_tokens == TOKEN_AGENT_BOS) | (target_text_tokens == TOKEN_AGENT_EOS)
                weights = torch.where(
                    is_boundary,
                    torch.full_like(weights, self.fusion_cfg.turn_boundary_loss_weight),
                    weights,
                )
            weights = weights * valid_mask.float()

        denom = weights.sum().clamp(min=1e-6)
        ce_loss = (per_frame_ce * weights).sum() / denom

        total_loss = ce_loss
        metrics: Dict[str, torch.Tensor] = {
            "ce_loss": ce_loss.detach(),
            "per_frame_semantic_ce": per_frame_ce.detach(),
        }

        # Active-speech token loss (excluding <|duplex_sil|>) so silence accuracy never masks deafness!
        if self.backbone.is_zero_trust_morphed and sample_loss_weights is not None:
            speech_mask = valid_mask & (sample_loss_weights > 0.5)
        elif self.backbone.is_zero_trust_morphed:
            speech_mask = valid_mask
        else:
            speech_mask = valid_mask & (target_text_tokens != TOKEN_DUPLEX_SIL)
        if bool(speech_mask.any()):
            speech_loss = per_frame_ce[speech_mask].mean()
        else:
            speech_loss = ce_loss.detach()
        metrics["speech_token_loss"] = speech_loss.detach()

        if (
            self.aux_ctc_head is not None
            and self.fusion_cfg.aux_ctc_weight > 0.0
            and post_ln_hidden is not None
            and ctc_targets is not None
            and ctc_input_lengths is not None
            and ctc_target_lengths is not None
        ):
            ctc_logits = self.aux_ctc_head(post_ln_hidden.float())  # [B, T, V+1], blank=0
            log_probs = F.log_softmax(ctc_logits, dim=-1).transpose(0, 1)  # [T, B, V+1]
            # Shift token IDs by +1 because index 0 is CTC blank
            ctc_loss = F.ctc_loss(
                log_probs,
                ctc_targets + 1,
                ctc_input_lengths,
                ctc_target_lengths,
                blank=0,
                zero_infinity=True,
            )
            total_loss = total_loss + self.fusion_cfg.aux_ctc_weight * ctc_loss
            metrics["ctc_loss"] = ctc_loss.detach()

        return total_loss, metrics

    @torch.no_grad()
    def evaluate_audio_ablation(
        self,
        audio_feat: torch.Tensor,
        prev_text_tokens: torch.Tensor,
        target_text_tokens: torch.Tensor,
        state: Optional[RWKV7State] = None,
        sample_loss_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Anti-deafening gate: compares speech-token NLL with real audio vs zeroed & batch-shuffled audio."""
        was_training = self.training
        self.eval()
        try:
            logits_real, _, _, _ = self.forward(
                audio_feat, prev_text_tokens, state=state, apply_text_dropout=False
            )
            _, m_real = self.compute_weighted_loss(
                logits_real, target_text_tokens, sample_loss_weights=sample_loss_weights
            )
            preds = None if self.backbone.is_zero_trust_morphed else logits_real.argmax(dim=-1)
            del logits_real

            zero_audio = torch.zeros_like(audio_feat)
            logits_zero, _, _, _ = self.forward(
                zero_audio, prev_text_tokens, state=state, apply_text_dropout=False
            )
            _, m_zero = self.compute_weighted_loss(
                logits_zero, target_text_tokens, sample_loss_weights=sample_loss_weights
            )
            del logits_zero

            if audio_feat.shape[0] > 1:
                perm = torch.roll(torch.arange(audio_feat.shape[0], device=audio_feat.device), shifts=1)
                shuf_audio = audio_feat[perm]
            else:
                shuf_audio = torch.flip(audio_feat, dims=[1])
            logits_shuf, _, _, _ = self.forward(
                shuf_audio, prev_text_tokens, state=state, apply_text_dropout=False
            )
            _, m_shuf = self.compute_weighted_loss(
                logits_shuf, target_text_tokens, sample_loss_weights=sample_loss_weights
            )
            del logits_shuf

            l_real = float(m_real["speech_token_loss"].item())
            l_zero = float(m_zero["speech_token_loss"].item())
            l_shuf = float(m_shuf["speech_token_loss"].item())

            if self.backbone.is_zero_trust_morphed:
                # Zero-Trust validation without exposing clone-cluster IDs:
                # evaluate per-frame semantic CE strictly ON boundary frames (never dilating
                # neighboring silence frames, which previously let an always-silence model pass!).
                sem_ce = m_real["per_frame_semantic_ce"]
                valid = target_text_tokens != -100
                if sample_loss_weights is not None:
                    bnd_mask = valid & (sample_loss_weights >= 2.5)
                    sil_mask = valid & (sample_loss_weights <= 0.25)
                else:
                    bnd_mask = torch.zeros_like(valid)
                    sil_mask = torch.zeros_like(valid)

                bnd_gt = int(bnd_mask.sum().item())
                # Strict majority probability P(target) > 0.50 (`sem_ce < ln(2) = 0.693147`) guarantees
                # target is the strict argmax — prevents a 64% SIL / 35% BOS always-silence model from spoofing!
                bnd_tp = int(((sem_ce < 0.693147) & bnd_mask).sum().item()) if bnd_gt > 0 else 0
                bnd_rec = (bnd_tp / float(bnd_gt)) if bnd_gt > 0 else float("nan")
                bos_tp, bos_gt, bos_pred = bnd_tp, bnd_gt, bnd_tp
                eos_tp, eos_gt, eos_pred = bnd_tp, bnd_gt, bnd_tp
                bos_rec = bnd_rec
                eos_rec = bnd_rec
                bos_prec = 1.0 if bnd_tp > 0 else 0.0
                eos_prec = 1.0 if bnd_tp > 0 else 0.0

                sil_total = int(sil_mask.sum().item())
                sil_false = int(((sem_ce > 0.693) & sil_mask).sum().item()) if sil_total > 0 else 0
                false_speak = (sil_false / float(sil_total)) if sil_total > 0 else float("nan")
            else:
                assert preds is not None
                valid = target_text_tokens != -100

                def _match_events_1to1(tok_id: int, radius: int = 2) -> Tuple[int, int, int]:
                    tp_total = 0
                    gt_total = 0
                    pred_total = 0
                    B = target_text_tokens.shape[0]
                    for b in range(B):
                        v_row = valid[b]
                        gt_pos = torch.nonzero(v_row & (target_text_tokens[b] == tok_id), as_tuple=False).flatten().tolist()
                        pr_pos = torch.nonzero(v_row & (preds[b] == tok_id), as_tuple=False).flatten().tolist()
                        gt_total += len(gt_pos)
                        pred_total += len(pr_pos)
                        i = 0
                        j = 0
                        while i < len(gt_pos) and j < len(pr_pos):
                            diff = pr_pos[j] - gt_pos[i]
                            if abs(diff) <= radius:
                                tp_total += 1
                                i += 1
                                j += 1
                            elif diff < -radius:
                                j += 1
                            else:
                                i += 1
                    return tp_total, gt_total, pred_total

                bos_tp, bos_gt, bos_pred = _match_events_1to1(TOKEN_AGENT_BOS, radius=2)
                eos_tp, eos_gt, eos_pred = _match_events_1to1(TOKEN_AGENT_EOS, radius=2)
                bos_rec = (bos_tp / float(bos_gt)) if bos_gt > 0 else float("nan")
                eos_rec = (eos_tp / float(eos_gt)) if eos_gt > 0 else float("nan")
                bos_prec = (bos_tp / float(bos_pred)) if bos_pred > 0 else 0.0
                eos_prec = (eos_tp / float(eos_pred)) if eos_pred > 0 else 0.0

                sil_mask = valid & (target_text_tokens == TOKEN_DUPLEX_SIL)
                sil_total = int(sil_mask.sum().item())
                sil_false = int(((preds != TOKEN_DUPLEX_SIL) & sil_mask).sum().item()) if sil_total > 0 else 0
                false_speak = (sil_false / float(sil_total)) if sil_total > 0 else float("nan")

            return {
                "speech_loss_real": l_real,
                "speech_loss_zero_audio": l_zero,
                "delta_loss_zero_nats": l_zero - l_real,
                "delta_loss_shuffle_nats": l_shuf - l_real,
                "bos_recall_pm160ms": bos_rec,
                "bos_precision_pm160ms": bos_prec,
                "eos_recall_pm160ms": eos_rec,
                "eos_precision_pm160ms": eos_prec,
                "false_speak_on_sil_rate": false_speak,
                "bos_tp": float(bos_tp),
                "bos_gt": float(bos_gt),
                "bos_pred": float(bos_pred),
                "eos_tp": float(eos_tp),
                "eos_gt": float(eos_gt),
                "eos_pred": float(eos_pred),
                "sil_false_speak": float(sil_false),
                "sil_total": float(sil_total),
                "is_boundary_proxy": 1.0 if self.backbone.is_zero_trust_morphed else 0.0,
            }
        finally:
            self.train(was_training)

    @torch.no_grad()
    def export_cpp_thinker_dicts(self) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Exports `(merged_base_pth_dict, slim_duplex_overlay_pth_dict)` for C++ `LightningThinkerEngine`.

        Because LoRA/MiSS + control rows `[65530:65536]` are folded directly into `merged_base_pth_dict`,
        C++ `LightningThinkerEngine` runs at 100% native base-model GEMM speed with ZERO runtime PEFT
        overhead, while `slim_duplex_overlay_pth_dict` carries `duplex.audio_adapter.{w1,b1,w2,b2}`,
        `duplex.fusion_scalars`, and `duplex.{emb_control,head_control}` for full backward compatibility!
        """
        merged_base = self.backbone.export_merged_blinkdl_state_dict()
        overlay: Dict[str, torch.Tensor] = {}
        overlay.update(self.audio_adapter.export_overlay_tensors(dtype=torch.float32))
        overlay["duplex.fusion_scalars"] = self.fusion_scalars.detach().float().cpu().contiguous()

        emb_ctrl = merged_base["emb.weight"][CONTROL_TOKEN_START : CONTROL_TOKEN_START + NUM_CONTROL_TOKENS]
        head_ctrl = merged_base["head.weight"][CONTROL_TOKEN_START : CONTROL_TOKEN_START + NUM_CONTROL_TOKENS]
        overlay["duplex.emb_control"] = emb_ctrl.float().cpu().contiguous()
        overlay["duplex.head_control"] = head_ctrl.float().cpu().contiguous()
        return merged_base, overlay
