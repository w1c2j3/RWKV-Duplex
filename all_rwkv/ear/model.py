"""Stage 0 Bilingual Causal RWKV-7 Ear (`RwkvCausalEar`, contract `rwkv7_causal_ear_v1`).

Exact architecture matching C++ CUDA backend bit-for-bit:
  1. Kaldi 80-bin Log-Mel + LFR(7, 6) + CMVN (`60 ms` = `16.67 Hz`, `[B, T, 560]`)
  2. Causal 3-Frame Stem (`u_cat[t] = concat(lfr[t-2], lfr[t-1], lfr[t])` in `R^1680`, zero future leakage):
       `h = silu(fc1(u_cat))` -> `x = fc2(h)` -> `x = blocks.0.ln0(x)` (`eps=1e-5`)
  3. 12-Layer Causal RWKV-7 Backbone (`L=12, C=768, H=12, N=64, FFN=3072`) warm-started 1-to-1 from
     `rwkv7-g1d-0.1b-20260129-ctx8192.pth`
  4. Output Heads:
       `h_out        = ln_out(x)` (`eps=1e-5`)
       `acoustic_512 = head_acoustic(h_out)` (`[B, T, 512]`)
       `prefix_1024  = head_prefix(h_out)`   (`[B, T, 1024]`: `[:512]` emotion, `[512:]` event)
       `ctc_logits   = aux_ctc_head(acoustic_512)` (`[B, T, 25055]`, optional training/ASR CTC head)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import safetensors
import torch
import torch.nn as nn
import torch.nn.functional as F

from .frontend import LFR_DIM, KaldiLfrFrontend
from .wkv7_cuda import wkv7_cuda

LN_EPS = 1e-5
GN_EPS = 64e-5


@dataclass
class EarConfig:
    arch_version: Tuple[float, float, float, float] = (1.0, 12.0, 768.0, 64.0)
    lfr_dim: int = LFR_DIM  # 560
    stem_frames: int = 3    # 3 * 560 = 1680
    n_layer: int = 12
    n_embd: int = 768
    head_size: int = 64
    d_ffn: int = 3072
    d_decay: int = 64
    d_iclr: int = 64
    d_val: int = 32
    d_gate: int = 128
    acoustic_dim: int = 512
    prefix_dim: int = 1024
    ctc_vocab_size: int = 25055
    with_ctc_head: bool = True

    @property
    def n_head(self) -> int:
        return self.n_embd // self.head_size

    @property
    def stem_in_dim(self) -> int:
        return self.lfr_dim * self.stem_frames

    @classmethod
    def from_rwkv7_pth(cls, pth_path: str | Path, with_ctc_head: bool = True) -> "EarConfig":
        """Auto-detect exact RWKV-7 architecture (`0.1B` 12L-768D, `0.4B` 24L-1024D, etc.) from `.pth`."""
        sd = torch.load(str(pth_path), map_location="cpu", weights_only=True)
        n_layer = max(int(k.split(".")[1]) for k in sd if k.startswith("blocks.")) + 1
        n_embd = int(sd["blocks.0.ln1.weight"].shape[0])
        head_size = int(sd["blocks.0.att.r_k"].shape[1])
        d_ffn = int(sd["blocks.0.ffn.key.weight"].shape[0])
        d_decay = int(sd["blocks.0.att.w1"].shape[1])
        d_iclr = int(sd["blocks.0.att.a1"].shape[1])
        d_val = int(sd["blocks.1.att.v1"].shape[1]) if n_layer > 1 else 32
        d_gate = int(sd["blocks.0.att.g1"].shape[1])
        return cls(
            arch_version=(1.0, float(n_layer), float(n_embd), float(head_size)),
            n_layer=n_layer,
            n_embd=n_embd,
            head_size=head_size,
            d_ffn=d_ffn,
            d_decay=d_decay,
            d_iclr=d_iclr,
            d_val=d_val,
            d_gate=d_gate,
            with_ctc_head=with_ctc_head,
        )


@dataclass
class EarStreamState:
    """Complete causal streaming state for `RwkvCausalEar` across arbitrary LFR chunks (`hop >= 1`)."""

    stem_prev2: torch.Tensor       # [B, 2, 560]
    att_shift_prev: torch.Tensor   # [L, B, 768]
    wkv_state: torch.Tensor        # [L, B, H, 64, 64] float32
    ffn_shift_prev: torch.Tensor   # [L, B, 768]

    @classmethod
    def zeros(
        cls,
        batch_size: int,
        cfg: EarConfig,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> "EarStreamState":
        return cls(
            stem_prev2=torch.zeros((batch_size, cfg.stem_frames - 1, cfg.lfr_dim), dtype=dtype, device=device),
            att_shift_prev=torch.zeros((cfg.n_layer, batch_size, cfg.n_embd), dtype=dtype, device=device),
            wkv_state=torch.zeros(
                (cfg.n_layer, batch_size, cfg.n_head, cfg.head_size, cfg.head_size),
                dtype=torch.float32,
                device=device,
            ),
            ffn_shift_prev=torch.zeros((cfg.n_layer, batch_size, cfg.n_embd), dtype=dtype, device=device),
        )

    def detach(self) -> "EarStreamState":
        return EarStreamState(
            stem_prev2=self.stem_prev2.detach(),
            att_shift_prev=self.att_shift_prev.detach(),
            wkv_state=self.wkv_state.detach(),
            ffn_shift_prev=self.ffn_shift_prev.detach(),
        )


def _active_compute_dtype(x: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if torch.is_autocast_enabled():
        return torch.get_autocast_gpu_dtype() if x.is_cuda else torch.get_autocast_cpu_dtype()
    if weight.dtype in (torch.bfloat16, torch.float16) and x.dtype in (torch.bfloat16, torch.float16):
        return weight.dtype
    return weight.dtype if x.dtype != torch.float32 else weight.dtype


def _layer_norm_fp32(x: torch.Tensor, ln: nn.LayerNorm, out_dtype: torch.dtype) -> torch.Tensor:
    return F.layer_norm(
        x.to(torch.float32),
        ln.normalized_shape,
        ln.weight.to(torch.float32),
        ln.bias.to(torch.float32),
        eps=ln.eps,
    ).to(out_dtype)


class CausalEarStem(nn.Module):
    """Causal 3-Frame Stem (`1680 -> 768` SiLU -> `768`, strictly zero future leakage)."""

    def __init__(self, lfr_dim: int = 560, hidden_dim: int = 768, stem_frames: int = 3) -> None:
        super().__init__()
        self.lfr_dim = lfr_dim
        self.stem_frames = stem_frames
        in_dim = lfr_dim * stem_frames
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(
        self,
        lfr: torch.Tensor,
        stem_prev2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Map `[B, T, 560]` -> `([B, T, 768], next_stem_prev2 [B, 2, 560])`."""
        B, T, D = lfr.shape
        if D != self.lfr_dim:
            raise ValueError(f"Expected LFR dim {self.lfr_dim}, got {D}")

        work_dtype = _active_compute_dtype(lfr, self.fc1.weight)
        lfr_w = lfr.to(work_dtype)
        if stem_prev2 is None:
            prev2 = torch.zeros((B, 2, D), dtype=work_dtype, device=lfr.device)
        else:
            prev2 = stem_prev2.to(device=lfr.device, dtype=work_dtype)

        if T == 0:
            return torch.empty((B, 0, self.fc2.out_features), dtype=work_dtype, device=lfr.device), prev2

        padded = torch.cat([prev2, lfr_w], dim=1)  # [B, T + 2, 560]
        u_cat = torch.cat([padded[:, :-2, :], padded[:, 1:-1, :], padded[:, 2:, :]], dim=-1)  # [B, T, 1680]
        next_prev2 = padded[:, -2:, :]

        h = F.silu(
            F.linear(
                u_cat,
                self.fc1.weight.to(work_dtype),
                self.fc1.bias.to(work_dtype),
            )
        )
        x = F.linear(
            h,
            self.fc2.weight.to(work_dtype),
            self.fc2.bias.to(work_dtype),
        )
        return x, next_prev2


class EarRWKV7TimeMix(nn.Module):
    """Exact RWKV-7 TimeMix (`att`) matching `rwkv7-g1d-0.1b-20260129-ctx8192.pth` and C++ CUDA backend."""

    def __init__(self, layer_id: int, cfg: EarConfig) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.n_embd = cfg.n_embd
        self.head_size = cfg.head_size
        self.n_head = cfg.n_head
        C = cfg.n_embd

        # 1D vector parameters stored as [768] matching safetensors contract
        self.x_r = nn.Parameter(torch.zeros(C))
        self.x_w = nn.Parameter(torch.zeros(C))
        self.x_k = nn.Parameter(torch.zeros(C))
        self.x_v = nn.Parameter(torch.zeros(C))
        self.x_a = nn.Parameter(torch.zeros(C))
        self.x_g = nn.Parameter(torch.zeros(C))

        self.w0 = nn.Parameter(torch.zeros(C))
        self.w1 = nn.Parameter(torch.zeros(C, cfg.d_decay))
        self.w2 = nn.Parameter(torch.zeros(cfg.d_decay, C))

        self.a0 = nn.Parameter(torch.zeros(C))
        self.a1 = nn.Parameter(torch.zeros(C, cfg.d_iclr))
        self.a2 = nn.Parameter(torch.zeros(cfg.d_iclr, C))

        if layer_id > 0:
            self.v0 = nn.Parameter(torch.zeros(C))
            self.v1 = nn.Parameter(torch.zeros(C, cfg.d_val))
            self.v2 = nn.Parameter(torch.zeros(cfg.d_val, C))

        self.g1 = nn.Parameter(torch.zeros(C, cfg.d_gate))
        self.g2 = nn.Parameter(torch.zeros(cfg.d_gate, C))

        self.k_k = nn.Parameter(torch.zeros(C))
        self.k_a = nn.Parameter(torch.zeros(C))
        self.r_k = nn.Parameter(torch.zeros(self.n_head, self.head_size))

        self.receptance = nn.Linear(C, C, bias=False)
        self.key = nn.Linear(C, C, bias=False)
        self.value = nn.Linear(C, C, bias=False)
        self.output = nn.Linear(C, C, bias=False)
        self.ln_x = nn.GroupNorm(self.n_head, C, eps=GN_EPS)

    def forward(
        self,
        x_norm: torch.Tensor,
        v_first: Optional[torch.Tensor],
        att_shift_prev: Optional[torch.Tensor] = None,
        wkv_state: Optional[torch.Tensor] = None,
        use_cuda_wkv: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, C = x_norm.shape
        H, N = self.n_head, self.head_size
        work_dtype = _active_compute_dtype(x_norm, self.receptance.weight)
        xn = x_norm.to(work_dtype)

        if T == 0:
            prev = torch.zeros((B, C), dtype=work_dtype, device=xn.device) if att_shift_prev is None else att_shift_prev.to(work_dtype)
            st = torch.zeros((B, H, N, N), dtype=torch.float32, device=xn.device) if wkv_state is None else wkv_state.to(torch.float32)
            vf = xn if v_first is None else v_first
            return xn, vf, prev, st

        if att_shift_prev is None:
            x_shift = F.pad(xn[:, :-1, :], (0, 0, 1, 0))
        else:
            x_shift = torch.cat([att_shift_prev.to(work_dtype).unsqueeze(1), xn[:, :-1, :]], dim=1)
        next_shift_prev = xn[:, -1, :]
        xx = x_shift - xn

        xr = xn + xx * self.x_r.to(work_dtype)
        xw = xn + xx * self.x_w.to(work_dtype)
        xk = xn + xx * self.x_k.to(work_dtype)
        xv = xn + xx * self.x_v.to(work_dtype)
        xa = xn + xx * self.x_a.to(work_dtype)
        xg = xn + xx * self.x_g.to(work_dtype)

        r = F.linear(xr, self.receptance.weight.to(work_dtype))
        w_lora = torch.tanh(xw @ self.w1.to(work_dtype)) @ self.w2.to(work_dtype)
        w_raw = self.w0.to(torch.float32) + w_lora.to(torch.float32)
        w_log = (-F.softplus(-w_raw) - 0.5).to(work_dtype)

        k = F.linear(xk, self.key.weight.to(work_dtype))
        v = F.linear(xv, self.value.weight.to(work_dtype))
        if self.layer_id == 0:
            v_first = v
        else:
            assert v_first is not None
            v_lora = (xv @ self.v1.to(work_dtype)) @ self.v2.to(work_dtype)
            v_gate = torch.sigmoid(self.v0.to(torch.float32) + v_lora.to(torch.float32)).to(work_dtype)
            v = v + (v_first.to(work_dtype) - v) * v_gate

        a_lora = (xa @ self.a1.to(work_dtype)) @ self.a2.to(work_dtype)
        a = torch.sigmoid(self.a0.to(torch.float32) + a_lora.to(torch.float32)).to(work_dtype)
        g = torch.sigmoid(xg @ self.g1.to(work_dtype)) @ self.g2.to(work_dtype)

        # Normalized removal direction kk and replacement-modulated key k_mod
        kk = F.normalize(
            (k.to(torch.float32) * self.k_k.to(torch.float32)).view(B, T, H, N),
            dim=-1,
            p=2.0,
            eps=1e-12,
        ).to(work_dtype)
        k_mod = (
            k.to(torch.float32) * (1.0 + (a.to(torch.float32) - 1.0) * self.k_a.to(torch.float32))
        ).to(work_dtype).view(B, T, H, N)

        r4 = r.view(B, T, H, N)
        w_log4 = w_log.view(B, T, H, N)
        v4 = v.view(B, T, H, N)
        a_vec = -kk
        b_vec = kk * a.view(B, T, H, N)

        y4, next_wkv_state = wkv7_cuda(
            r4, w_log4, k_mod, v4, a_vec, b_vec, s0=wkv_state, use_cuda=use_cuda_wkv
        )

        y_gn = F.group_norm(
            y4.reshape(B * T, C).to(torch.float32),
            H,
            self.ln_x.weight.to(torch.float32),
            self.ln_x.bias.to(torch.float32),
            eps=GN_EPS,
        ).to(work_dtype).view(B, T, C)

        rk_bonus = (
            (r4.to(torch.float32) * k_mod.to(torch.float32) * self.r_k.to(torch.float32).view(1, 1, H, N))
            .sum(dim=-1, keepdim=True)
            * v4.to(torch.float32)
        ).to(work_dtype).view(B, T, C)

        out = F.linear((y_gn + rk_bonus) * g, self.output.weight.to(work_dtype))
        return out, v_first, next_shift_prev, next_wkv_state


class EarRWKV7ChannelMix(nn.Module):
    """Exact RWKV-7 ChannelMix (`ffn`) with ReLU^2 activation."""

    def __init__(self, n_embd: int, d_ffn: int) -> None:
        super().__init__()
        self.x_k = nn.Parameter(torch.zeros(n_embd))
        self.key = nn.Linear(n_embd, d_ffn, bias=False)
        self.value = nn.Linear(d_ffn, n_embd, bias=False)

    def forward(
        self,
        x_fn: torch.Tensor,
        ffn_shift_prev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x_fn.shape
        work_dtype = _active_compute_dtype(x_fn, self.key.weight)
        xf = x_fn.to(work_dtype)
        if T == 0:
            prev = torch.zeros((B, C), dtype=work_dtype, device=xf.device) if ffn_shift_prev is None else ffn_shift_prev.to(work_dtype)
            return xf, prev

        if ffn_shift_prev is None:
            x_shift = F.pad(xf[:, :-1, :], (0, 0, 1, 0))
        else:
            x_shift = torch.cat([ffn_shift_prev.to(work_dtype).unsqueeze(1), xf[:, :-1, :]], dim=1)
        next_shift_prev = xf[:, -1, :]

        xk_fn = xf + (x_shift - xf) * self.x_k.to(work_dtype)
        h = F.relu(F.linear(xk_fn, self.key.weight.to(work_dtype))).square()
        out = F.linear(h, self.value.weight.to(work_dtype))
        return out, next_shift_prev


class EarRWKV7Block(nn.Module):
    """Single RWKV-7 Transformer-free recurrent block (`ln0` on layer 0, `ln1 -> att`, `ln2 -> ffn`)."""

    def __init__(self, layer_id: int, cfg: EarConfig) -> None:
        super().__init__()
        self.layer_id = layer_id
        if layer_id == 0:
            self.ln0 = nn.LayerNorm(cfg.n_embd, eps=LN_EPS)
        self.ln1 = nn.LayerNorm(cfg.n_embd, eps=LN_EPS)
        self.ln2 = nn.LayerNorm(cfg.n_embd, eps=LN_EPS)
        self.att = EarRWKV7TimeMix(layer_id, cfg)
        self.ffn = EarRWKV7ChannelMix(cfg.n_embd, cfg.d_ffn)

    def forward(
        self,
        x: torch.Tensor,
        v_first: Optional[torch.Tensor],
        att_shift_prev: Optional[torch.Tensor] = None,
        wkv_state: Optional[torch.Tensor] = None,
        ffn_shift_prev: Optional[torch.Tensor] = None,
        use_cuda_wkv: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        work_dtype = _active_compute_dtype(x, self.att.receptance.weight)
        x = x.to(work_dtype)
        if self.layer_id == 0:
            x = _layer_norm_fp32(x, self.ln0, work_dtype)

        x_norm1 = _layer_norm_fp32(x, self.ln1, work_dtype)
        dx_att, v_first, next_att_prev, next_wkv = self.att(
            x_norm1,
            v_first,
            att_shift_prev=att_shift_prev,
            wkv_state=wkv_state,
            use_cuda_wkv=use_cuda_wkv,
        )
        x = x + dx_att

        x_norm2 = _layer_norm_fp32(x, self.ln2, work_dtype)
        dx_ffn, next_ffn_prev = self.ffn(x_norm2, ffn_shift_prev=ffn_shift_prev)
        x = x + dx_ffn
        return x, v_first, next_att_prev, next_wkv, next_ffn_prev


class RwkvCausalEar(nn.Module):
    """Stage 0 Bilingual Causal RWKV-7 Ear (`rwkv7_causal_ear_v1`)."""

    def __init__(
        self,
        cfg: Optional[EarConfig] = None,
        frontend: Optional[KaldiLfrFrontend] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or EarConfig()
        self.frontend = frontend if frontend is not None else KaldiLfrFrontend()
        self.stem = CausalEarStem(
            lfr_dim=self.cfg.lfr_dim,
            hidden_dim=self.cfg.n_embd,
            stem_frames=self.cfg.stem_frames,
        )
        self.blocks = nn.ModuleList([EarRWKV7Block(i, self.cfg) for i in range(self.cfg.n_layer)])
        self.ln_out = nn.LayerNorm(self.cfg.n_embd, eps=LN_EPS)
        self.head_acoustic = nn.Linear(self.cfg.n_embd, self.cfg.acoustic_dim, bias=True)
        self.head_prefix = nn.Linear(self.cfg.n_embd, self.cfg.prefix_dim, bias=True)
        self.aux_ctc_head: Optional[nn.Linear] = (
            nn.Linear(self.cfg.acoustic_dim, self.cfg.ctc_vocab_size, bias=True)
            if self.cfg.with_ctc_head
            else None
        )
        self._init_stem_and_heads()

    def _init_stem_and_heads(self) -> None:
        with torch.no_grad():
            for lin in (self.stem.fc1, self.stem.fc2, self.head_acoustic, self.head_prefix):
                nn.init.normal_(lin.weight, mean=0.0, std=0.02)
                nn.init.zeros_(lin.bias)
            if self.aux_ctc_head is not None:
                nn.init.normal_(self.aux_ctc_head.weight, mean=0.0, std=0.02)
                nn.init.zeros_(self.aux_ctc_head.bias)

    @torch.no_grad()
    def init_frontend_and_ctc_from_sensevoice(self, sv_safetensors_path: str | Path) -> None:
        """Load exact Kaldi frontend buffers and 25,055-vocab CTC head weights from SenseVoice safetensors."""
        p = Path(sv_safetensors_path)
        if p.is_dir():
            p = p / "sensevoice_encoder_512.safetensors"
        fe = KaldiLfrFrontend.from_safetensors(p)
        self.frontend.window.copy_(fe.window.to(self.frontend.window.device))
        self.frontend.mel_banks.copy_(fe.mel_banks.to(self.frontend.mel_banks.device))
        self.frontend.cmvn_neg_mean.copy_(fe.cmvn_neg_mean.to(self.frontend.cmvn_neg_mean.device))
        self.frontend.cmvn_inv_std.copy_(fe.cmvn_inv_std.to(self.frontend.cmvn_inv_std.device))

        if self.aux_ctc_head is not None:
            with safetensors.safe_open(str(p), framework="pt", device="cpu") as f:
                keys = set(f.keys())
                if "ctc.weight" in keys and "ctc.bias" in keys:
                    cw = f.get_tensor("ctc.weight").to(
                        device=self.aux_ctc_head.weight.device,
                        dtype=self.aux_ctc_head.weight.dtype,
                    )
                    cb = f.get_tensor("ctc.bias").to(
                        device=self.aux_ctc_head.bias.device,
                        dtype=self.aux_ctc_head.bias.dtype,
                    )
                    self.aux_ctc_head.weight.copy_(cw)
                    self.aux_ctc_head.bias.copy_(cb)

    @torch.no_grad()
    def warm_start_from_rwkv7_pth(
        self,
        pth_path: str | Path,
        sensevoice_safetensors_path: Optional[str | Path] = None,
    ) -> Dict[str, int]:
        """Warm-start all 12 RWKV-7 layers (`blocks.0.ln0.*`, `blocks.0..11.*`, `ln_out.*`) 1-to-1."""
        sd = torch.load(str(pth_path), map_location="cpu", weights_only=True)
        skip_exact = {"emb.weight", "head.weight", "blocks.0.att.v0", "blocks.0.att.v1", "blocks.0.att.v2"}

        own_params = dict(self.named_parameters())
        copied = 0
        unexpected: List[str] = []

        for k, v in sd.items():
            if k in skip_exact:
                continue
            if k not in own_params:
                unexpected.append(k)
                continue
            dst = own_params[k]
            v_reshaped = v.reshape(dst.shape) if v.numel() == dst.numel() and v.shape != dst.shape else v
            if v_reshaped.shape != dst.shape:
                raise ValueError(f"Shape mismatch on {k}: ckpt {tuple(v.shape)} vs model {tuple(dst.shape)}")
            dst.copy_(v_reshaped.to(device=dst.device, dtype=dst.dtype))
            copied += 1

        # Verify every RWKV-7 backbone parameter (`blocks.*` and `ln_out.*`) was loaded!
        expected_backbone = [k for k in own_params if k.startswith("blocks.") or k.startswith("ln_out.")]
        if copied != len(expected_backbone) or unexpected:
            raise RuntimeError(
                f"RWKV-7 warm-start mismatch: copied={copied}, expected={len(expected_backbone)}, unexpected={unexpected}"
            )

        if sensevoice_safetensors_path is not None:
            self.init_frontend_and_ctc_from_sensevoice(sensevoice_safetensors_path)

        return {"copied_backbone_tensors": copied, "total_backbone_tensors": len(expected_backbone)}

    @classmethod
    def from_pretrained_warm_start(
        cls,
        rwkv7_pth_path: str | Path,
        sensevoice_safetensors_path: Optional[str | Path] = None,
        with_ctc_head: bool = True,
        dtype: torch.dtype = torch.float32,
    ) -> "RwkvCausalEar":
        cfg = EarConfig.from_rwkv7_pth(rwkv7_pth_path, with_ctc_head=with_ctc_head)
        ear = cls(cfg=cfg)
        if dtype != torch.float32:
            ear = ear.to(dtype=dtype)
            # Keep frontend buffers FP32
            ear.frontend = ear.frontend.to(dtype=torch.float32)
        ear.warm_start_from_rwkv7_pth(rwkv7_pth_path, sensevoice_safetensors_path=sensevoice_safetensors_path)
        return ear

    @classmethod
    def from_safetensors(
        cls,
        safetensors_path: str | Path,
        device: str | torch.device = "cpu",
        with_ctc_head: Optional[bool] = None,
    ) -> "RwkvCausalEar":
        """Load exported `rwkv7_ear_bilingual.safetensors` preserving exact exported F32/BF16 dtypes."""
        p = Path(safetensors_path)
        with safetensors.safe_open(str(p), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            if "ear.arch_version" not in keys:
                raise ValueError(f"{p} missing ear.arch_version")
            arch = f.get_tensor("ear.arch_version").float().tolist()
            if len(arch) != 4 or int(round(arch[0])) != 1:
                raise ValueError(f"Unsupported ear.arch_version: {arch}")
            n_layer = int(round(arch[1]))
            n_embd = int(round(arch[2]))
            head_size = int(round(arch[3]))
            d_ffn = int(f.get_tensor("blocks.0.ffn.key.weight").shape[0])
            d_decay = int(f.get_tensor("blocks.0.att.w1").shape[1])
            d_iclr = int(f.get_tensor("blocks.0.att.a1").shape[1])
            d_val = int(f.get_tensor("blocks.1.att.v1").shape[1]) if n_layer > 1 else 32
            d_gate = int(f.get_tensor("blocks.0.att.g1").shape[1])
            has_ctc = ("ctc.weight" in keys and "ctc.bias" in keys) if with_ctc_head is None else bool(with_ctc_head)

            cfg = EarConfig(
                arch_version=(float(arch[0]), float(arch[1]), float(arch[2]), float(arch[3])),
                n_layer=n_layer,
                n_embd=n_embd,
                head_size=head_size,
                d_ffn=d_ffn,
                d_decay=d_decay,
                d_iclr=d_iclr,
                d_val=d_val,
                d_gate=d_gate,
                with_ctc_head=has_ctc,
            )
            fe = KaldiLfrFrontend(
                window=f.get_tensor("frontend.window").float(),
                mel_banks=f.get_tensor("frontend.mel_banks").float(),
                cmvn_neg_mean=f.get_tensor("frontend.cmvn_neg_mean").float(),
                cmvn_inv_std=f.get_tensor("frontend.cmvn_inv_std").float(),
            )
            ear = cls(cfg=cfg, frontend=fe)

            with torch.no_grad():
                for name, param in ear.named_parameters():
                    st_key = name
                    if name == "aux_ctc_head.weight":
                        st_key = "ctc.weight"
                    elif name == "aux_ctc_head.bias":
                        st_key = "ctc.bias"
                    if st_key not in keys:
                        if name.startswith("aux_ctc_head.") and not ("ctc.weight" in keys):
                            continue
                        raise KeyError(f"Missing tensor {st_key} in {p}")
                    t = f.get_tensor(st_key)
                    if t.numel() == param.numel() and t.shape != param.shape:
                        t = t.reshape(param.shape)
                    if t.shape != param.shape:
                        raise ValueError(f"Shape mismatch for {st_key}: {tuple(t.shape)} vs {tuple(param.shape)}")
                    param.data = t.to(device=device).contiguous()

            ear.frontend = ear.frontend.to(device=device)
        return ear

    def init_state(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> EarStreamState:
        dev = device if device is not None else self.stem.fc1.weight.device
        dt = dtype if dtype is not None else self.stem.fc1.weight.dtype
        return EarStreamState.zeros(batch_size, self.cfg, device=dev, dtype=dt)

    def forward(
        self,
        lfr_560: torch.Tensor,
        state: Optional[EarStreamState] = None,
        return_state: bool = False,
        return_ctc: bool = False,
        use_cuda_wkv: bool = True,
        grad_checkpoint: bool = False,
    ):
        """Causal forward over LFR frames `[B, T, 560]`.

        Returns:
            Default (`return_state=False, return_ctc=False`):
                `(acoustic_512 [B, T, 512], prefix_1024 [B, T, 1024])`
            If `return_ctc=True` and `return_state=False`:
                `(acoustic_512, prefix_1024, ctc_logits [B, T, 25055])`
            If `return_state=True` and `return_ctc=False`:
                `(acoustic_512, prefix_1024, next_state)`
            If `return_state=True` and `return_ctc=True`:
                `(acoustic_512, prefix_1024, ctc_logits, next_state)`
        """
        if lfr_560.dim() != 3 or lfr_560.shape[-1] != self.cfg.lfr_dim:
            raise ValueError(f"Expected lfr_560 [B, T, {self.cfg.lfr_dim}], got {tuple(lfr_560.shape)}")

        x, next_stem_prev2 = self.stem(
            lfr_560,
            stem_prev2=state.stem_prev2 if state is not None else None,
        )

        v_first: Optional[torch.Tensor] = None
        next_att_list: List[torch.Tensor] = []
        next_wkv_list: List[torch.Tensor] = []
        next_ffn_list: List[torch.Tensor] = []

        for l_idx, blk in enumerate(self.blocks):
            att_prev = state.att_shift_prev[l_idx] if state is not None else None
            wkv_prev = state.wkv_state[l_idx] if state is not None else None
            ffn_prev = state.ffn_shift_prev[l_idx] if state is not None else None

            if grad_checkpoint and self.training and state is None:
                def _ckpt_fn(inp: torch.Tensor, vf: Optional[torch.Tensor], b: EarRWKV7Block = blk):
                    out_x, out_vf, ap, ws, fp = b(inp, vf, None, None, None, use_cuda_wkv=use_cuda_wkv)
                    return out_x, out_vf, ap, ws, fp

                x, v_first, n_att, n_wkv, n_ffn = torch.utils.checkpoint.checkpoint(
                    _ckpt_fn, x, v_first, use_reentrant=False
                )
            else:
                x, v_first, n_att, n_wkv, n_ffn = blk(
                    x,
                    v_first,
                    att_shift_prev=att_prev,
                    wkv_state=wkv_prev,
                    ffn_shift_prev=ffn_prev,
                    use_cuda_wkv=use_cuda_wkv,
                )

            if return_state:
                next_att_list.append(n_att)
                next_wkv_list.append(n_wkv)
                next_ffn_list.append(n_ffn)

        head_dtype = _active_compute_dtype(x, self.head_acoustic.weight)
        h_out = _layer_norm_fp32(x, self.ln_out, head_dtype)
        acoustic_512 = F.linear(
            h_out,
            self.head_acoustic.weight.to(head_dtype),
            self.head_acoustic.bias.to(head_dtype),
        )
        prefix_1024 = F.linear(
            h_out,
            self.head_prefix.weight.to(head_dtype),
            self.head_prefix.bias.to(head_dtype),
        )

        ctc_logits: Optional[torch.Tensor] = None
        if return_ctc:
            if self.aux_ctc_head is None:
                raise RuntimeError("return_ctc=True requested, but RwkvCausalEar was built with with_ctc_head=False")
            ctc_dtype = _active_compute_dtype(acoustic_512, self.aux_ctc_head.weight)
            ctc_logits = F.linear(
                acoustic_512.to(ctc_dtype),
                self.aux_ctc_head.weight.to(ctc_dtype),
                self.aux_ctc_head.bias.to(ctc_dtype),
            )

        next_state: Optional[EarStreamState] = None
        if return_state:
            next_state = EarStreamState(
                stem_prev2=next_stem_prev2,
                att_shift_prev=torch.stack(next_att_list, dim=0),
                wkv_state=torch.stack(next_wkv_list, dim=0),
                ffn_shift_prev=torch.stack(next_ffn_list, dim=0),
            )

        if return_ctc and return_state:
            return acoustic_512, prefix_1024, ctc_logits, next_state
        if return_ctc:
            return acoustic_512, prefix_1024, ctc_logits
        if return_state:
            return acoustic_512, prefix_1024, next_state
        return acoustic_512, prefix_1024
