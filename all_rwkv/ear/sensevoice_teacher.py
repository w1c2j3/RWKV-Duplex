"""Online Multilingual SenseVoice-Small Teacher (`SenseVoiceTeacher`) in PyTorch BF16 on GPU.

Loads `models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors` (`enc0` + 49 `encoders`
+ `after_norm` + 20 `tp_encoders` + `tp_norm` + `ctc`) matching `cpp_v4/audio/sensevoice_hip.hip`
bit-for-bit, and optionally overrides `query_prefix[0]` with `embed.weight[0] * xscale` (`<|auto|>`
language-neutral prefix) from `SenseVoiceSmall/model.pt` so English, Chinese, and Code-Switching
utterances are encoded without Mandarin bias.

Returns `(sv_acoustic_512 [B, T, 512], sv_prefix_1024 [B, 1024], sv_ctc_logits [B, T, 25055])`
under `torch.no_grad()`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import safetensors
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from .frontend import LFR_DIM, SAMPLE_RATE, KaldiLfrFrontend

SV_PREFIX_TOKENS = 4
SV_HIDDEN_DIM = 512
SV_HEADS = 8
SV_HEAD_DIM = 64
SV_FFN_DIM = 2048
SV_FSMN_KERNEL = 11
SV_FSMN_PAD = 5
SV_LN_EPS = 1e-5


class _SanmBlock(nn.Module):
    """Single SenseVoice SAN-M (Self-Attention with FSMN Memory) encoder block."""

    def __init__(self, in_dim: int, has_residual: bool) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.has_residual = has_residual

        self.norm1_w = nn.Buffer(torch.ones(in_dim, dtype=torch.float32))
        self.norm1_b = nn.Buffer(torch.zeros(in_dim, dtype=torch.float32))
        self.qkv_w = nn.Buffer(torch.empty((3 * SV_HIDDEN_DIM, in_dim), dtype=torch.bfloat16))
        self.qkv_b = nn.Buffer(torch.zeros(3 * SV_HIDDEN_DIM, dtype=torch.float32))
        self.fsmn_w = nn.Buffer(torch.zeros((SV_HIDDEN_DIM, 1, SV_FSMN_KERNEL), dtype=torch.float32))
        self.out_w = nn.Buffer(torch.empty((SV_HIDDEN_DIM, SV_HIDDEN_DIM), dtype=torch.bfloat16))
        self.out_b = nn.Buffer(torch.zeros(SV_HIDDEN_DIM, dtype=torch.float32))

        self.norm2_w = nn.Buffer(torch.ones(SV_HIDDEN_DIM, dtype=torch.float32))
        self.norm2_b = nn.Buffer(torch.zeros(SV_HIDDEN_DIM, dtype=torch.float32))
        self.ffn_w1 = nn.Buffer(torch.empty((SV_FFN_DIM, SV_HIDDEN_DIM), dtype=torch.bfloat16))
        self.ffn_b1 = nn.Buffer(torch.zeros(SV_FFN_DIM, dtype=torch.float32))
        self.ffn_w2 = nn.Buffer(torch.empty((SV_HIDDEN_DIM, SV_FFN_DIM), dtype=torch.bfloat16))
        self.ffn_b2 = nn.Buffer(torch.zeros(SV_HIDDEN_DIM, dtype=torch.float32))

    def load_from_reader(self, f, prefix: str, keys: set[str], dtype: torch.dtype) -> None:
        self.norm1_w.data = f.get_tensor(prefix + "norm1.weight").to(torch.float32)
        self.norm1_b.data = f.get_tensor(prefix + "norm1.bias").to(torch.float32)
        self.qkv_w.data = f.get_tensor(prefix + "self_attn.linear_q_k_v.weight").to(dtype)
        self.qkv_b.data = f.get_tensor(prefix + "self_attn.linear_q_k_v.bias").to(torch.float32)
        self.fsmn_w.data = (
            f.get_tensor(prefix + "self_attn.fsmn_block.weight").to(torch.float32).reshape(SV_HIDDEN_DIM, 1, SV_FSMN_KERNEL)
        )
        self.out_w.data = f.get_tensor(prefix + "self_attn.linear_out.weight").to(dtype)
        self.out_b.data = f.get_tensor(prefix + "self_attn.linear_out.bias").to(torch.float32)

        self.norm2_w.data = f.get_tensor(prefix + "norm2.weight").to(torch.float32)
        self.norm2_b.data = f.get_tensor(prefix + "norm2.bias").to(torch.float32)
        self.ffn_w1.data = f.get_tensor(prefix + "feed_forward.w_1.weight").to(dtype)
        self.ffn_b1.data = f.get_tensor(prefix + "feed_forward.w_1.bias").to(torch.float32)
        self.ffn_w2.data = f.get_tensor(prefix + "feed_forward.w_2.weight").to(dtype)
        b2_key = (prefix + "feed_forward.w_2.bias") if (prefix + "feed_forward.w_2.bias") in keys else (prefix + "feed_forward.bias")
        self.ffn_b2.data = f.get_tensor(b2_key).to(torch.float32)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        sdpa_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, L, _ = x.shape
        dt = self.qkv_w.dtype

        xn = F.layer_norm(x.to(torch.float32), (self.in_dim,), self.norm1_w, self.norm1_b, eps=SV_LN_EPS).to(dt)
        qkv = F.linear(xn, self.qkv_w)
        qkv = (qkv.to(torch.float32) + self.qkv_b).to(dt)
        q, k, v = qkv.chunk(3, dim=-1)  # each [B, L, 512]

        if valid_mask is not None:
            v_masked = v * valid_mask.unsqueeze(-1).to(dt)
        else:
            v_masked = v

        # Depthwise 1D FSMN conv (kernel=11, pad=5, groups=512) + skip connection in FP32 -> dt
        vm_t = v_masked.to(torch.float32).transpose(1, 2)  # [B, 512, L]
        fsmn_conv = F.conv1d(vm_t, self.fsmn_w, padding=SV_FSMN_PAD, groups=SV_HIDDEN_DIM).transpose(1, 2)
        fsmn_out = (v_masked.to(torch.float32) + fsmn_conv).to(dt)

        qh = q.view(B, L, SV_HEADS, SV_HEAD_DIM).transpose(1, 2)
        kh = k.view(B, L, SV_HEADS, SV_HEAD_DIM).transpose(1, 2)
        vh = v.view(B, L, SV_HEADS, SV_HEAD_DIM).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=sdpa_mask)
        ctx = ctx.transpose(1, 2).contiguous().view(B, L, SV_HIDDEN_DIM)

        proj = (F.linear(ctx, self.out_w).to(torch.float32) + self.out_b + fsmn_out.to(torch.float32))
        if self.has_residual:
            proj = proj + x.to(torch.float32)
        x_out = proj.to(dt)

        xn2 = F.layer_norm(x_out.to(torch.float32), (SV_HIDDEN_DIM,), self.norm2_w, self.norm2_b, eps=SV_LN_EPS).to(dt)
        ffn = F.relu(F.linear(xn2, self.ffn_w1).to(torch.float32) + self.ffn_b1).to(dt)
        ffn2 = F.linear(ffn, self.ffn_w2).to(torch.float32) + self.ffn_b2
        return (x_out.to(torch.float32) + ffn2).to(dt)


class SenseVoiceTeacher(nn.Module):
    """Frozen PyTorch BF16 SenseVoice-Small Multilingual Teacher (`70` SAN-M layers + `25,055`-vocab CTC)."""

    def __init__(
        self,
        safetensors_path: str | Path,
        sensevoice_small_pt_path: Optional[str | Path] = None,
        device: str | torch.device = "cuda" if torch.cuda.is_available() else "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        st_p = Path(safetensors_path)
        if st_p.is_dir():
            st_p = st_p / "sensevoice_encoder_512.safetensors"
        if not st_p.is_file():
            raise FileNotFoundError(f"SenseVoice safetensors not found: {st_p}")

        self.work_dtype = dtype
        self.used_auto_lang_prefix = False

        with safetensors.safe_open(str(st_p), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            meta = f.get_tensor("frontend.meta").to(torch.float32)
            self.xscale = float(meta[0].item()) if meta.numel() >= 1 else 22.627417
            num_enc = int(round(float(meta[3].item()))) if meta.numel() >= 4 else 49
            num_tp = int(round(float(meta[4].item()))) if meta.numel() >= 5 else 20

            self.frontend = KaldiLfrFrontend(
                window=f.get_tensor("frontend.window").float(),
                mel_banks=f.get_tensor("frontend.mel_banks").float(),
                cmvn_neg_mean=f.get_tensor("frontend.cmvn_neg_mean").float(),
                cmvn_inv_std=f.get_tensor("frontend.cmvn_inv_std").float(),
            )

            # query_prefix stored pre-scaled by xscale ([4, 560]) matching C++ `src_row * xscale + pe_row`
            raw_qp = f.get_tensor("frontend.query_prefix").to(torch.float32)
            if raw_qp.shape != (SV_PREFIX_TOKENS, LFR_DIM):
                raise ValueError(f"Unexpected frontend.query_prefix shape: {tuple(raw_qp.shape)}")
            qp_scaled = raw_qp * self.xscale
            self.query_prefix = nn.Buffer(qp_scaled)
            self.sinusoidal_pe = nn.Buffer(f.get_tensor("frontend.sinusoidal_pe").to(torch.float32))

            self.enc0 = _SanmBlock(in_dim=LFR_DIM, has_residual=False)
            self.enc0.load_from_reader(f, "encoder.encoders0.0.", keys, dtype)

            self.encoders = nn.ModuleList([_SanmBlock(SV_HIDDEN_DIM, True) for _ in range(num_enc)])
            for i, blk in enumerate(self.encoders):
                blk.load_from_reader(f, f"encoder.encoders.{i}.", keys, dtype)

            self.after_norm_w = nn.Buffer(f.get_tensor("encoder.after_norm.weight").to(torch.float32))
            self.after_norm_b = nn.Buffer(f.get_tensor("encoder.after_norm.bias").to(torch.float32))

            self.tp_encoders = nn.ModuleList([_SanmBlock(SV_HIDDEN_DIM, True) for _ in range(num_tp)])
            for i, blk in enumerate(self.tp_encoders):
                blk.load_from_reader(f, f"encoder.tp_encoders.{i}.", keys, dtype)

            self.tp_norm_w = nn.Buffer(f.get_tensor("encoder.tp_norm.weight").to(torch.float32))
            self.tp_norm_b = nn.Buffer(f.get_tensor("encoder.tp_norm.bias").to(torch.float32))

            self.ctc_w = nn.Buffer(f.get_tensor("ctc.weight").to(dtype))
            self.ctc_b = nn.Buffer(f.get_tensor("ctc.bias").to(torch.float32))

        if sensevoice_small_pt_path is not None and Path(sensevoice_small_pt_path).exists():
            self.override_auto_language_prefix(sensevoice_small_pt_path)

        self.eval()
        self.requires_grad_(False)
        self.to(device)

    @torch.no_grad()
    def override_auto_language_prefix(self, sensevoice_small_pt_path: str | Path) -> None:
        """Override `query_prefix[0]` with `embed.weight[0] * xscale` (`<|auto|>` language-neutral query)."""
        pt_p = Path(sensevoice_small_pt_path)
        if pt_p.is_dir():
            pt_p = pt_p / "model.pt"
        raw = torch.load(str(pt_p), map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and "embed.weight" not in raw:
            for sub_k in ("state_dict", "model"):
                if sub_k in raw and isinstance(raw[sub_k], dict) and "embed.weight" in raw[sub_k]:
                    raw = raw[sub_k]
                    break
        if not isinstance(raw, dict) or "embed.weight" not in raw:
            raise KeyError(f"Could not find 'embed.weight' in {pt_p}")

        emb_w = raw["embed.weight"].to(torch.float32)
        if emb_w.dim() != 2 or emb_w.shape[1] != LFR_DIM:
            raise ValueError(f"Unexpected SenseVoiceSmall embed.weight shape {tuple(emb_w.shape)}")
        self.query_prefix.data[0].copy_(
            (emb_w[0] * self.xscale).to(device=self.query_prefix.device, dtype=self.query_prefix.dtype)
        )
        self.used_auto_lang_prefix = True

    def _positional_encoding(self, seq_len: int, device: torch.device) -> torch.Tensor:
        max_pe = self.sinusoidal_pe.shape[0]
        if seq_len <= max_pe:
            return self.sinusoidal_pe[:seq_len].to(device)
        idx = torch.arange(seq_len, device=device).clamp(max=max_pe - 1)
        return self.sinusoidal_pe[idx]

    @torch.no_grad()
    def extract_lfr(
        self,
        pcm_16k: torch.Tensor,
        pcm_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self.frontend(pcm_16k, pcm_lengths=pcm_lengths)

    @torch.no_grad()
    def forward(
        self,
        lfr_560: torch.Tensor,
        lfr_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode Kaldi LFR(7, 6) + CMVN features `[B, T, 560]`.

        Returns:
            `sv_acoustic_512`: `[B, T, 512]` (1-to-1 with LFR frames `0..T-1` = SenseVoice `x[4..4+T-1]`)
            `sv_prefix_1024`:  `[B, 1024]` (`concat(x[1] emotion, x[2] acoustic_event)`)
            `sv_ctc_logits`:   `[B, T, 25055]` (25,055-vocab multilingual CTC logits)
        """
        if lfr_560.dim() != 3 or lfr_560.shape[-1] != LFR_DIM:
            raise ValueError(f"Expected lfr_560 [B, T, {LFR_DIM}], got {tuple(lfr_560.shape)}")

        device = self.ctc_w.device
        dt = self.work_dtype
        B, T, _ = lfr_560.shape
        if T == 0:
            return (
                torch.zeros((B, 0, SV_HIDDEN_DIM), dtype=dt, device=device),
                torch.zeros((B, 2 * SV_HIDDEN_DIM), dtype=dt, device=device),
                torch.zeros((B, 0, self.ctc_w.shape[0]), dtype=dt, device=device),
            )

        L = SV_PREFIX_TOKENS + T
        pe = self._positional_encoding(L, device)  # [L, 560] fp32
        prefix_in = self.query_prefix.unsqueeze(0).expand(B, -1, -1)  # [B, 4, 560] fp32 (already * xscale)
        ac_in = lfr_560.to(device=device, dtype=torch.float32) * self.xscale
        h_in = (torch.cat([prefix_in, ac_in], dim=1) + pe.unsqueeze(0)).to(dt)

        valid_mask: Optional[torch.Tensor] = None
        sdpa_mask: Optional[torch.Tensor] = None
        if lfr_lengths is not None:
            full_lens = (lfr_lengths.to(device=device, dtype=torch.long).clamp(min=0, max=T) + SV_PREFIX_TOKENS)
            if not bool((full_lens == L).all()):
                valid_mask = torch.arange(L, device=device).unsqueeze(0) < full_lens.unsqueeze(1)  # [B, L] bool
                h_in = h_in * valid_mask.unsqueeze(-1).to(dt)
                # SDPA mask [B, 1, 1, L] bool (True = valid key allowed to attend)
                sdpa_mask = valid_mask[:, None, None, :]

        x = self.enc0(h_in, valid_mask, sdpa_mask)
        for blk in self.encoders:
            x = blk(x, valid_mask, sdpa_mask)
        x = F.layer_norm(x.to(torch.float32), (SV_HIDDEN_DIM,), self.after_norm_w, self.after_norm_b, eps=SV_LN_EPS).to(dt)

        for blk in self.tp_encoders:
            x = blk(x, valid_mask, sdpa_mask)
        x = F.layer_norm(x.to(torch.float32), (SV_HIDDEN_DIM,), self.tp_norm_w, self.tp_norm_b, eps=SV_LN_EPS).to(dt)

        sv_prefix_1024 = torch.cat([x[:, 1, :], x[:, 2, :]], dim=-1)  # [B, 1024]
        sv_acoustic_512 = x[:, SV_PREFIX_TOKENS:, :]                  # [B, T, 512]
        sv_ctc_logits = (
            F.linear(sv_acoustic_512, self.ctc_w).to(torch.float32) + self.ctc_b
        ).to(dt)

        if lfr_lengths is not None:
            ac_mask = (torch.arange(T, device=device).unsqueeze(0) < lfr_lengths.to(device).unsqueeze(1)).unsqueeze(-1)
            sv_acoustic_512 = sv_acoustic_512 * ac_mask.to(dt)

        return sv_acoustic_512, sv_prefix_1024, sv_ctc_logits

    @staticmethod
    def collapse_ctc_ids(ctc_logits: torch.Tensor, lengths: Optional[torch.Tensor] = None) -> List[List[int]]:
        """Collapse greedy CTC token sequences (blank_id = 0) matching C++ `decode_full_lfr_ctc_ids`."""
        raw_ids = ctc_logits.argmax(dim=-1).detach().cpu()  # [B, T]
        B, T = raw_ids.shape
        lens = [T] * B if lengths is None else [min(T, max(0, int(v))) for v in lengths.detach().cpu().tolist()]
        out: List[List[int]] = []
        for b in range(B):
            seq: List[int] = []
            prev = 0
            for t in range(lens[b]):
                tid = int(raw_ids[b, t].item())
                if tid != 0 and tid != prev:
                    seq.append(tid)
                prev = tid
            out.append(seq)
        return out

    @torch.no_grad()
    def encode_wav(
        self,
        wav_path: str | Path,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load `.wav`, resample to 16 kHz mono, extract LFR `[1, T, 560]`, and run teacher forward."""
        data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
        pcm = torch.from_numpy(data.mean(axis=1))  # mono [N]
        if sr != SAMPLE_RATE:
            pcm = torchaudio.functional.resample(pcm, orig_freq=sr, new_freq=SAMPLE_RATE)
        lfr = self.frontend.extract_lfr(pcm.to(self.ctc_w.device)).unsqueeze(0)  # [1, T, 560]
        ac, pref, ctc = self.forward(lfr)
        return lfr, ac, pref, ctc
