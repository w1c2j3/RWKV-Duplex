"""100% Pure RWKV-7 Segmental Pitch-Conditioned Flow-Matching Mel TTS (`Rwkv7MelFlowTTS` V7).

Zero Self-Attention, Zero Cross-Attention, Zero Discrete-RVQ Fine-Codebook Jitter,
Zero Early-EOS Truncation, Zero Borrowed External Weights, Zero `qwen_tts`/`transformers` Imports:
  1. `text_to_segmental_phonemes` (V7): True time-occupying acoustic segments `(seg_ids, tone_mods, wb_flags)`
     with simultaneous Mandarin lexical tone + apical vowel distinction (`[ɿ]` vs `[ʅ]` vs `[i]`),
     ZERO mid-vowel `T_*` MAS split, ZERO dummy `I_zero` segments, and ZERO `<wb>` English inter-word gaps!
  2. `PureRwkvDurationPredictor` + `PureRwkvPitchEnergyPredictor` (Bidirectional Pure `RWKV-7`, `0` Attention):
     Predicts natural phoneme durations (including real breath pauses) and continuous frame-level
     `log-F0 + Voiced/Unvoiced + Log-Energy` contours with explicit F0 slope/velocity supervision!
  3. `PureRwkvFramePriorRefiner` (2L Bidirectional Pure `RWKV-7 + ConvNeXt1d`):
     Produces smooth, coarticulated, pitch-tracking frame-level Mel priors `mu_frame [B, T, 100]`
     with ZERO phoneme-boundary step-function staircasing!
  4. `PureRwkvFlowUNet` (12L AdaLN-Zero Bidirectional Pure `RWKV-7` + 2D Axial Frequency-Time `Conv2d(3, 7)`):
     Standard Gaussian-Source OT-CFM (`x_0 ~ N(0, I)`) with True Full-Conditioning Classifier-Free Guidance
     and Frequency-Gradient Harmonic Comb Valley Loss (`|∇_f x1_hat - ∇_f y_mel|`).
  5. Retains full backward compatibility with legacy V6 checkpoints (`cfg.version == 6`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from all_rwkv.talker.g2p_bilingual import (
    ID2TOK,
    N_TONE_STRESS_MODS,
    VOCAB_SIZE as BILINGUAL_PHONEME_VOCAB_SIZE,
    text_to_phoneme_ids,
    text_to_segmental_phonemes,
)
from all_rwkv.talker.pure_rwkv_talker import PureRWKV7ChannelMix, PureRWKV7TimeMix, SPEAKER_IDS
from all_rwkv.talker.pure_rwkv_vocos import (
    F0_LOG_MEAN,
    F0_LOG_STD,
    PureBiRWKV7SpectralBlock,
    flip_valid_lengths,
)

_EMO_PREFIX_RE = re.compile(r"^\s*(?:\[[^\]\n]{1,12}\]|【[^】\n]{1,12}】)\s*")
_NON_SPEAKABLE_SYM_RE = re.compile(
    r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe00-\ufe0f\u200b-\u200f\u2028-\u202f`*_#~^|\\<>\"“”„‟「」『』《》〈〉]+"
)
_MULTI_PUNCT_RE = re.compile(r"([。！？!?.,，；;：:…])\1+")
_LEAD_PUNCT_RE = re.compile(r"^[\s。！？!?.,，、；;：:…]+")
_CJK_CHECK_RE = re.compile(r"[\u4e00-\u9fff]")

ENERGY_MEAN: float = -3.2
ENERGY_STD: float = 1.6


def _build_tok_mas_kind() -> torch.Tensor:
    """0 = vowel/syllable nucleus, 1 = consonant, 2 = pause/boundary token."""
    kinds = torch.zeros((BILINGUAL_PHONEME_VOCAB_SIZE,), dtype=torch.long)
    pause_toks = {"<pad>", "<bos>", "<eos>", "<sep>", "<wb>", ",", ".", "!", "?", ";", ":", "…", "-", " "}
    for idx in range(BILINGUAL_PHONEME_VOCAB_SIZE):
        tk = ID2TOK.get(idx, "")
        if tk in pause_toks or tk.startswith("<pause") or tk == "<breath>":
            kinds[idx] = 2
        elif tk.startswith("I_") or (tk.startswith("E_") and not tk[-1:].isdigit()):
            kinds[idx] = 1
        else:
            kinds[idx] = 0
    return kinds


def sanitize_tts_text(text: str) -> str:
    """Cleans emojis, quotes, Markdown, and non-speakable symbols so every token maps cleanly to speech."""
    s = str(text or "").strip()
    while True:
        ns = _EMO_PREFIX_RE.sub("", s)
        if ns == s:
            break
        s = ns
    s = s.replace("...", "，").replace("……", "，")
    s = s.replace("～", "。").replace("~", ". ").replace("—", "，").replace("–", ", ")
    s = _NON_SPEAKABLE_SYM_RE.sub("", s)
    s = re.sub(r"(?<![A-Za-z])['‘’]|['‘’](?![A-Za-z])", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = _MULTI_PUNCT_RE.sub(r"\1", s)
    s = re.sub(r"([！？!?。.;；:：])[。.,，、；;：:…]+", r"\1", s)
    s = re.sub(r"[，,、]+[。！？!?.]", lambda m: m.group(0)[-1], s)
    s = _LEAD_PUNCT_RE.sub("", s).strip()
    if not s:
        return ""
    if s[-1] not in "。！？!?.":
        if s[-1] in "，,、；;：:…":
            s = s[:-1].strip()
        if not s:
            return ""
        s = s + ("。" if _CJK_CHECK_RE.search(s) else ".")
    return s


# ---------------------------------------------------------------------------
# 1. Exact C++ OpenMP Monotonic Alignment Search (`MAS`) + Vectorized Expansion
# ---------------------------------------------------------------------------

_MAS_EXT: Optional[Any] = None

_MAS_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>
#include <algorithm>
#include <cmath>

torch::Tensor mas_durations_cpu(
    torch::Tensor log_p_in,
    torch::Tensor l_lens_in,
    torch::Tensor t_lens_in
) {
    auto log_p = log_p_in.contiguous().to(torch::kCPU, torch::kFloat32);
    auto l_lens = l_lens_in.contiguous().to(torch::kCPU, torch::kInt64);
    auto t_lens = t_lens_in.contiguous().to(torch::kCPU, torch::kInt64);

    const int64_t B = log_p.size(0);
    const int64_t L_max = log_p.size(1);
    const int64_t T_max = log_p.size(2);

    auto durs = torch::zeros({B, L_max}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    const float* lp_ptr = log_p.data_ptr<float>();
    const int64_t* ll_ptr = l_lens.data_ptr<int64_t>();
    const int64_t* tl_ptr = t_lens.data_ptr<int64_t>();
    int64_t* dur_ptr = durs.data_ptr<int64_t>();

    #pragma omp parallel for schedule(dynamic)
    for (int64_t b = 0; b < B; ++b) {
        int64_t L = std::max<int64_t>(1, std::min<int64_t>(ll_ptr[b], L_max));
        int64_t T = std::max<int64_t>(1, std::min<int64_t>(tl_ptr[b], T_max));
        int64_t* out_b = dur_ptr + b * L_max;

        if (L == 1) {
            out_b[0] = T;
            continue;
        }
        if (T <= L) {
            for (int64_t i = 0; i < std::min(L, T); ++i) out_b[i] = 1;
            continue;
        }

        const float NEG_INF = -1.0e30f;
        std::vector<float> q_prev(L, NEG_INF);
        std::vector<float> q_curr(L, NEG_INF);
        std::vector<uint8_t> back(T * L, 0);
        const float* lp_b = lp_ptr + b * (L_max * T_max);

        q_prev[0] = lp_b[0 * T_max + 0];
        for (int64_t t = 1; t < T; ++t) {
            const int64_t i_min = std::max<int64_t>(0, L - (T - t));
            const int64_t i_max = std::min<int64_t>(L - 1, t);
            std::fill(q_curr.begin(), q_curr.end(), NEG_INF);
            for (int64_t i = i_min; i <= i_max; ++i) {
                const float emit = lp_b[i * T_max + t];
                if (i == 0) {
                    q_curr[0] = q_prev[0] + emit;
                    back[t * L + 0] = 0;
                } else {
                    const float stay = q_prev[i];
                    const float step = q_prev[i - 1];
                    if (step >= stay) {
                        q_curr[i] = step + emit;
                        back[t * L + i] = 1;
                    } else {
                        q_curr[i] = stay + emit;
                        back[t * L + i] = 0;
                    }
                }
            }
            q_prev.swap(q_curr);
        }

        int64_t cur_i = L - 1;
        for (int64_t t = T - 1; t >= 0; --t) {
            out_b[cur_i] += 1;
            if (t > 0 && back[t * L + cur_i] == 1 && cur_i > 0) {
                cur_i -= 1;
            }
        }
    }
    return durs;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mas_durations_cpu", &mas_durations_cpu, "Exact Monotonic Alignment Search Durations (OpenMP)");
}
"""


def _get_mas_ext():
    global _MAS_EXT
    if _MAS_EXT is not None:
        return _MAS_EXT
    try:
        from torch.utils.cpp_extension import load_inline

        _MAS_EXT = load_inline(
            name="rwkv_mas_openmp_v1",
            cpp_sources=[_MAS_CPP_SRC],
            extra_cflags=["-O3", "-fopenmp"],
            extra_ldflags=["-fopenmp"],
            verbose=False,
        )
    except Exception:
        _MAS_EXT = False
    return _MAS_EXT


@torch.no_grad()
def monotonic_align_durations(log_p: torch.Tensor, l_lens: torch.Tensor, t_lens: torch.Tensor) -> torch.Tensor:
    """`log_p`: `[B, L, T]`, `l_lens`: `[B]`, `t_lens`: `[B]` -> exact integer `dur [B, L]` on `log_p.device`."""
    ext = _get_mas_ext()
    if ext:
        durs_cpu = ext.mas_durations_cpu(log_p.detach().float().cpu(), l_lens.detach().cpu(), t_lens.detach().cpu())
        return durs_cpu.to(device=log_p.device, dtype=torch.long)

    lp = log_p.detach().float().cpu()
    B, L_max, T_max = lp.shape
    durs = torch.zeros((B, L_max), dtype=torch.long)
    for b in range(B):
        L = max(1, min(int(l_lens[b].item()), L_max))
        T = max(1, min(int(t_lens[b].item()), T_max))
        if L == 1:
            durs[b, 0] = T
            continue
        if T <= L:
            durs[b, : min(L, T)] = 1
            continue
        q_prev = torch.full((L,), -1e30)
        q_prev[0] = lp[b, 0, 0]
        back = torch.zeros((T, L), dtype=torch.uint8)
        for t in range(1, T):
            q_curr = torch.full((L,), -1e30)
            i_min = max(0, L - (T - t))
            i_max = min(L - 1, t)
            for i in range(i_min, i_max + 1):
                emit = lp[b, i, t]
                if i == 0:
                    q_curr[0] = q_prev[0] + emit
                else:
                    stay, step = q_prev[i], q_prev[i - 1]
                    if step >= stay:
                        q_curr[i] = step + emit
                        back[t, i] = 1
                    else:
                        q_curr[i] = stay + emit
            q_prev = q_curr
        cur_i = L - 1
        for t in range(T - 1, -1, -1):
            durs[b, cur_i] += 1
            if t > 0 and int(back[t, cur_i].item()) == 1 and cur_i > 0:
                cur_i -= 1
    return durs.to(device=log_p.device)


def expand_durations_to_frames(
    h_ph: torch.Tensor,
    mu_ph: torch.Tensor,
    dur: torch.Tensor,
    t_max: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized `O(B * T)` GPU frame expansion (`0` loops, preserves backward grad into `h_ph` and `mu_ph`)."""
    B, L, D = h_ph.shape
    M = mu_ph.shape[-1]
    dev = h_ph.device
    dt = h_ph.dtype

    cum_end = torch.cumsum(dur, dim=1)  # [B, L]
    tot_t = cum_end[:, -1]              # [B]
    t_grid = torch.arange(t_max, device=dev).unsqueeze(0).expand(B, t_max)
    ph_idx = torch.searchsorted(cum_end.contiguous(), t_grid.contiguous(), right=True).clamp(max=max(0, L - 1))

    cum_start = cum_end - dur
    st_t = torch.gather(cum_start, 1, ph_idx)
    d_t = torch.gather(dur, 1, ph_idx).clamp(min=1).float()
    off_t = (t_grid - st_t).clamp(min=0).float()

    rel_pos = off_t / d_t
    rem_pos = (1.0 - (off_t + 1.0) / d_t).clamp(min=0.0)
    log_d = torch.log1p(d_t) * 0.25
    is_onset = (off_t < 0.5).float()

    frame_mask = (t_grid < tot_t.unsqueeze(1)).unsqueeze(-1).to(dt)
    pos_feat = torch.stack([rel_pos, rem_pos, log_d, is_onset], dim=-1).to(dt) * frame_mask

    h_aligned = torch.gather(h_ph, 1, ph_idx.unsqueeze(-1).expand(B, t_max, D)) * frame_mask
    mu_aligned = torch.gather(mu_ph, 1, ph_idx.unsqueeze(-1).expand(B, t_max, M)) * frame_mask
    return h_aligned, mu_aligned, pos_feat, frame_mask


# ---------------------------------------------------------------------------
# 2. Pure RWKV-7 Duration, Pitch/Energy, Smooth Frame Prior & 2D Flow U-Net
# ---------------------------------------------------------------------------

class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 256) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half - 1))
        args = t.float().unsqueeze(-1) * 1000.0 * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class PureRwkvDurationPredictor(nn.Module):
    """3-Layer Bidirectional Pure RWKV-7 Phoneme Duration Predictor (`0` Attention layers)."""

    def __init__(self, in_dim: int = 512, dur_dim: int = 384, n_layers: int = 3) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, dur_dim)
        self.blocks = nn.ModuleList([
            PureBiRWKV7SpectralBlock(i, dim=dur_dim, head_size=64)
            for i in range(n_layers)
        ])
        self.out_ln = nn.LayerNorm(dur_dim)
        self.out_head = nn.Sequential(
            nn.Linear(dur_dim, dur_dim // 2),
            nn.GELU(),
            nn.Linear(dur_dim // 2, 1),
        )
        for blk in self.blocks:
            blk.init_from_scratch(n_layers)
        nn.init.normal_(self.out_head[2].weight, 0.0, 0.02)
        nn.init.constant_(self.out_head[2].bias, 1.8)

    def forward(self, h_cond: torch.Tensor, l_lens: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, L, _ = h_cond.shape
        mask_bt1 = None
        if l_lens is not None:
            ar = torch.arange(L, device=h_cond.device).unsqueeze(0)
            mask_bt1 = (ar < l_lens.unsqueeze(1)).unsqueeze(-1).to(h_cond.dtype)
        x = self.in_proj(h_cond)
        v_f, v_b = None, None
        for blk in self.blocks:
            x, v_f, v_b = blk(x, v_f, v_b, lengths=l_lens, mask_bt1=mask_bt1)
        out = self.out_head(self.out_ln(x)).squeeze(-1)
        if mask_bt1 is not None:
            out = out * mask_bt1.squeeze(-1)
        return out


class PureRwkvPitchEnergyPredictor(nn.Module):
    """3-Layer Frame-Level Bidirectional Pure RWKV-7 Continuous `log-F0 + UV + Energy` Predictor (`0` Attention)."""

    def __init__(self, in_dim: int = 512, pe_dim: int = 384, n_layers: int = 3) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim + 4, pe_dim)
        self.spk_proj = nn.Linear(in_dim, pe_dim)
        self.blocks = nn.ModuleList([
            PureBiRWKV7SpectralBlock(i, dim=pe_dim, head_size=64, conv_mult=2)
            for i in range(n_layers)
        ])
        self.out_ln = nn.LayerNorm(pe_dim)
        self.out_head = nn.Linear(pe_dim, 3)  # [log_f0_norm, uv_logit, energy_norm]
        for blk in self.blocks:
            blk.init_from_scratch(n_layers)
        nn.init.normal_(self.out_head.weight, 0.0, 0.015)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        h_aligned: torch.Tensor,
        pos_feat: torch.Tensor,
        spk_e: torch.Tensor,
        t_lens: Optional[torch.Tensor] = None,
        mask_bt1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.in_proj(torch.cat([h_aligned, pos_feat], dim=-1)) + self.spk_proj(spk_e).unsqueeze(1)
        vf, vb = None, None
        for blk in self.blocks:
            x, vf, vb = blk(x, vf, vb, lengths=t_lens, mask_bt1=mask_bt1)
        with torch.amp.autocast("cuda", enabled=False):
            h_f = F.layer_norm(x.float(), (x.shape[-1],), self.out_ln.weight.float(), self.out_ln.bias.float(), self.out_ln.eps)
            out = F.linear(h_f, self.out_head.weight.float(), self.out_head.bias.float())
            log_f0_n = out[..., 0].clamp(-4.5, 4.5)
            uv_logit = out[..., 1].clamp(-12.0, 12.0)
            energy_n = out[..., 2].clamp(-4.5, 4.5)
            if mask_bt1 is not None:
                m2 = mask_bt1.squeeze(-1).float()
                log_f0_n = log_f0_n * m2
                energy_n = energy_n * m2
        return log_f0_n, uv_logit, energy_n


class PureRwkvFramePriorRefiner(nn.Module):
    """2-Layer Smooth Coarticulated Frame-Level Mel Prior Refiner (`0` Attention, eliminates step-function staircasing!)."""

    def __init__(self, in_dim: int = 512, ref_dim: int = 384, n_mels: int = 100, n_layers: int = 2) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim + n_mels + 4, ref_dim)
        self.pe_proj = nn.Linear(in_dim, ref_dim)
        self.spk_proj = nn.Linear(in_dim, ref_dim)
        self.blocks = nn.ModuleList([
            PureBiRWKV7SpectralBlock(i, dim=ref_dim, head_size=64, conv_mult=2)
            for i in range(n_layers)
        ])
        self.out_ln = nn.LayerNorm(ref_dim)
        self.out_head = nn.Linear(ref_dim, n_mels)
        for blk in self.blocks:
            blk.init_from_scratch(n_layers)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

    def forward(
        self,
        mu_step: torch.Tensor,
        h_aligned: torch.Tensor,
        pe_emb: torch.Tensor,
        pos_feat: torch.Tensor,
        spk_e: torch.Tensor,
        t_lens: Optional[torch.Tensor] = None,
        mask_bt1: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = (
            self.in_proj(torch.cat([h_aligned, mu_step, pos_feat], dim=-1))
            + self.pe_proj(pe_emb)
            + self.spk_proj(spk_e).unsqueeze(1)
        )
        vf, vb = None, None
        for blk in self.blocks:
            x, vf, vb = blk(x, vf, vb, lengths=t_lens, mask_bt1=mask_bt1)
        delta_mu = self.out_head(self.out_ln(x))
        mu_smooth = mu_step + delta_mu
        if mask_bt1 is not None:
            mu_smooth = mu_smooth * mask_bt1
        return mu_smooth


class PureRwkvAdaFlowBlock(nn.Module):
    """AdaLN-Modulated Bidirectional Pure RWKV-7 + ConvNeXt1d + Optional 2D Spectral-Temporal Conv2d Block."""

    def __init__(self, layer_id: int, dim: int = 512, head_size: int = 64, use_2d_freq_conv: bool = False) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.dim = dim
        self.use_2d_freq_conv = use_2d_freq_conv
        self.ln1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.att_fwd = PureRWKV7TimeMix(layer_id, dim, head_size=head_size)
        self.att_bwd = PureRWKV7TimeMix(layer_id, dim, head_size=head_size)

        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.cn_norm = nn.LayerNorm(dim)
        self.cn_pw1 = nn.Linear(dim, dim * 2)
        self.cn_pw2 = nn.Linear(dim * 2, dim)
        self.cn_gamma = nn.Parameter(torch.full((dim,), 0.1))

        if use_2d_freq_conv:
            # Reshape `[B, T, 512] -> [B, 16, T, 32]` so `k_f=7` slides directly across log-frequency bins!
            self.f2d_ch = 16
            self.f2d_bins = dim // self.f2d_ch
            self.f2d_dw = nn.Conv2d(self.f2d_ch, self.f2d_ch, kernel_size=(3, 7), padding=(1, 3), groups=self.f2d_ch)
            self.f2d_pw = nn.Conv2d(self.f2d_ch, self.f2d_ch, kernel_size=1)
            self.f2d_gamma = nn.Parameter(torch.full((dim,), 0.08))

        self.ln2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.ffn = PureRWKV7ChannelMix(layer_id, dim, dim * 3)

        self.ada_lin = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, dim * 6),
        )

    def init_from_scratch(self, n_layers: int) -> None:
        self.att_fwd.init_from_scratch(n_layers)
        self.att_bwd.init_from_scratch(n_layers)
        self.ffn.init_from_scratch(n_layers)
        nn.init.normal_(self.dwconv.weight, 0.0, 0.02)
        nn.init.zeros_(self.dwconv.bias)
        nn.init.normal_(self.cn_pw1.weight, 0.0, 0.02)
        nn.init.zeros_(self.cn_pw1.bias)
        nn.init.normal_(self.cn_pw2.weight, 0.0, 0.01)
        nn.init.zeros_(self.cn_pw2.bias)
        if self.use_2d_freq_conv:
            nn.init.normal_(self.f2d_dw.weight, 0.0, 0.02)
            nn.init.zeros_(self.f2d_dw.bias)
            nn.init.normal_(self.f2d_pw.weight, 0.0, 0.01)
            nn.init.zeros_(self.f2d_pw.bias)
        nn.init.zeros_(self.ada_lin[1].weight)
        nn.init.zeros_(self.ada_lin[1].bias)
        with torch.no_grad():
            d = self.dim
            self.ada_lin[1].bias[2 * d : 3 * d].fill_(1.0)
            self.ada_lin[1].bias[5 * d : 6 * d].fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        v_fwd: Optional[torch.Tensor],
        v_bwd: Optional[torch.Tensor],
        lengths: Optional[torch.Tensor] = None,
        mask_bt1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask_bt1 is not None:
            x = x * mask_bt1
        sh1, sc1, g1, sh2, sc2, g2 = self.ada_lin(cond_vec).unsqueeze(1).chunk(6, dim=-1)

        h1 = self.ln1(x) * (1.0 + sc1) + sh1
        dx_f, v_fwd, _, _ = self.att_fwd(h1, v_fwd)
        dx_b_rev, v_bwd, _, _ = self.att_bwd(flip_valid_lengths(h1, lengths), v_bwd)
        dx_b = flip_valid_lengths(dx_b_rev, lengths)
        x = x + g1 * (0.5 * (dx_f + dx_b))
        if mask_bt1 is not None:
            x = x * mask_bt1

        y = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        y = self.cn_pw2(F.gelu(self.cn_pw1(self.cn_norm(y))))
        x = x + y * self.cn_gamma.to(y.dtype)

        if self.use_2d_freq_conv:
            B, T, _ = x.shape
            z2 = x.view(B, T, self.f2d_ch, self.f2d_bins).permute(0, 2, 1, 3).contiguous()
            z2 = self.f2d_pw(F.gelu(self.f2d_dw(z2)))
            z_flat = z2.permute(0, 2, 1, 3).contiguous().view(B, T, self.dim)
            x = x + z_flat * self.f2d_gamma.to(z_flat.dtype)

        if mask_bt1 is not None:
            x = x * mask_bt1

        h2 = self.ln2(x) * (1.0 + sc2) + sh2
        df, _ = self.ffn(h2)
        x = x + g2 * df
        if mask_bt1 is not None:
            x = x * mask_bt1
        return x, v_fwd, v_bwd


@dataclass
class PureMelFlowConfig:
    version: int = 7
    phoneme_vocab_size: int = BILINGUAL_PHONEME_VOCAB_SIZE
    n_tone_mods: int = N_TONE_STRESS_MODS
    n_wb_flags: int = 3
    n_mels: int = 100
    n_anime_speakers: int = 8
    enc_dim: int = 512
    enc_layers: int = 6
    dur_dim: int = 384
    dur_layers: int = 3
    pe_dim: int = 384
    pe_layers: int = 3
    prior_ref_dim: int = 384
    prior_ref_layers: int = 2
    flow_dim: int = 512
    flow_layers: int = 12
    head_size: int = 64
    sigma_min: float = 1.0e-4
    cfg_drop_prob: float = 0.12
    use_segmental_g2p: bool = True
    use_pitch_energy: bool = True
    use_frame_prior_refiner: bool = True
    use_2d_freq_conv: bool = True
    gaussian_source_cfg: bool = False
    use_grad_ckpt: bool = False


class Rwkv7MelFlowTTS(nn.Module):
    """100% Pure RWKV-7 Monotonic Duration & Pitch-Aligned Flow-Matching Mel Acoustic Model (`0` Attention)."""

    def __init__(self, cfg: PureMelFlowConfig = PureMelFlowConfig()) -> None:
        super().__init__()
        assert cfg.flow_layers % 2 == 0
        self.cfg = cfg
        D = cfg.enc_dim
        F_D = cfg.flow_dim
        M = cfg.n_mels

        # 1. Phoneme + Simultaneous Tone/Stress/Apical + Word-Boundary Encoder
        self.ph_emb = nn.Embedding(cfg.phoneme_vocab_size, D, padding_idx=0)
        if cfg.use_segmental_g2p:
            self.tone_emb = nn.Embedding(cfg.n_tone_mods, D)
            self.wb_emb = nn.Embedding(cfg.n_wb_flags, D)
        self.enc_blocks = nn.ModuleList([
            PureBiRWKV7SpectralBlock(i, dim=D, head_size=cfg.head_size)
            for i in range(cfg.enc_layers)
        ])
        self.enc_ln = nn.LayerNorm(D)

        # 2. Speaker Projection (1024-d ECAPA + 8-character studio delta)
        self.spk_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, D),
            nn.GELU(),
            nn.Linear(D, D),
            nn.LayerNorm(D),
        )
        self.anime_spk_delta = nn.Embedding(cfg.n_anime_speakers + 1, D, padding_idx=0)

        # 3. Phoneme-Level MAS Anchor Prior & Duration Predictor
        self.prior_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, M),
        )
        self.dur_predictor = PureRwkvDurationPredictor(in_dim=D, dur_dim=cfg.dur_dim, n_layers=cfg.dur_layers)

        # 4. V7 Frame-Level Continuous Pitch/UV/Energy Predictor & Smooth Coarticulated Frame Prior Refiner
        if cfg.use_pitch_energy:
            self.pe_predictor = PureRwkvPitchEnergyPredictor(in_dim=D, pe_dim=cfg.pe_dim, n_layers=cfg.pe_layers)
            self.pe_cond_mlp = nn.Sequential(
                nn.Linear(4, D),
                nn.SiLU(),
                nn.Linear(D, D),
            )
            self.null_pe = nn.Parameter(torch.randn(1, 1, D) * 0.02)
            self.flow_pe_proj = nn.Linear(D, F_D)

        if cfg.use_frame_prior_refiner:
            self.frame_prior_refiner = PureRwkvFramePriorRefiner(
                in_dim=D, ref_dim=cfg.prior_ref_dim, n_mels=M, n_layers=cfg.prior_ref_layers
            )

        # 5. 12-Layer 2D-Enhanced U-Net Pure RWKV-7 OT-CFM Vector-Field Estimator
        self.null_h = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.null_mu = nn.Parameter(torch.zeros(1, 1, M))
        self.null_spk = nn.Parameter(torch.randn(1, D) * 0.02)

        self.flow_in = nn.Linear(M + M + 4, F_D)
        self.flow_h_proj = nn.Linear(D, F_D)
        self.time_emb = SinusoidalTimeEmb(256)
        self.time_mlp = nn.Sequential(
            nn.Linear(256, F_D),
            nn.SiLU(),
            nn.Linear(F_D, F_D),
        )
        self.spk_flow_mlp = nn.Sequential(
            nn.Linear(D, F_D),
            nn.SiLU(),
            nn.Linear(F_D, F_D),
        )

        self.flow_blocks = nn.ModuleList([
            PureRwkvAdaFlowBlock(i, dim=F_D, head_size=cfg.head_size, use_2d_freq_conv=cfg.use_2d_freq_conv)
            for i in range(cfg.flow_layers)
        ])
        n_half = cfg.flow_layers // 2
        self.skip_projs = nn.ModuleList([nn.Linear(F_D * 2, F_D) for _ in range(n_half)])
        self.flow_out_ln = nn.LayerNorm(F_D, elementwise_affine=False)
        self.flow_out_ada = nn.Sequential(nn.SiLU(), nn.Linear(F_D, F_D * 2))
        self.flow_out_head = nn.Linear(F_D, M)
        self.register_buffer("tok_mas_kind", _build_tok_mas_kind(), persistent=False)

        self.init_parameters()

    def init_parameters(self) -> None:
        nn.init.normal_(self.ph_emb.weight, 0.0, 0.02)
        with torch.no_grad():
            self.ph_emb.weight[0].zero_()
        if self.cfg.use_segmental_g2p:
            nn.init.normal_(self.tone_emb.weight, 0.0, 0.02)
            nn.init.normal_(self.wb_emb.weight, 0.0, 0.015)
        for blk in self.enc_blocks:
            blk.init_from_scratch(self.cfg.enc_layers)
        nn.init.zeros_(self.anime_spk_delta.weight)
        for blk in self.flow_blocks:
            blk.init_from_scratch(self.cfg.flow_layers)
        nn.init.zeros_(self.flow_out_ada[1].weight)
        nn.init.zeros_(self.flow_out_ada[1].bias)
        nn.init.zeros_(self.flow_out_head.weight)
        nn.init.zeros_(self.flow_out_head.bias)

    def encode_speaker(self, ecapa_1024: torch.Tensor, anime_spk_ids: Optional[torch.Tensor]) -> torch.Tensor:
        ec = F.normalize(ecapa_1024.float(), dim=-1)
        if ec.shape[-1] < 1024:
            ec = F.pad(ec, (0, 1024 - ec.shape[-1]))
        elif ec.shape[-1] > 1024:
            ec = F.normalize(ec[..., :1024], dim=-1)
        dt = self.ph_emb.weight.dtype
        spk_e = self.spk_proj(ec.to(self.spk_proj[0].weight.dtype)).to(dt)
        if anime_spk_ids is not None:
            spk_e = spk_e + self.anime_spk_delta(anime_spk_ids.to(ec.device)).to(dt)
        return spk_e

    def encode_phonemes(
        self,
        ph_ids: torch.Tensor,
        l_lens: torch.Tensor,
        spk_e: torch.Tensor,
        tone_mods: Optional[torch.Tensor] = None,
        wb_flags: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(h_ph [B, L, D], mu_ph [B, L, M], log_dur_pred [B, L])`."""
        B, L = ph_ids.shape
        ar = torch.arange(L, device=ph_ids.device).unsqueeze(0)
        mask_bt1 = (ar < l_lens.unsqueeze(1)).unsqueeze(-1).to(self.ph_emb.weight.dtype)

        x = self.ph_emb(ph_ids)
        if self.cfg.use_segmental_g2p:
            tm = tone_mods if tone_mods is not None else torch.zeros_like(ph_ids)
            wb = wb_flags if wb_flags is not None else torch.zeros_like(ph_ids)
            x = x + self.tone_emb(tm.clamp(0, self.cfg.n_tone_mods - 1)) + self.wb_emb(wb.clamp(0, self.cfg.n_wb_flags - 1))
        x = x * mask_bt1

        v_f, v_b = None, None
        for blk in self.enc_blocks:
            x, v_f, v_b = blk(x, v_f, v_b, lengths=l_lens, mask_bt1=mask_bt1)
        h_ph = self.enc_ln(x) * mask_bt1
        h_spk = (h_ph + spk_e.unsqueeze(1)) * mask_bt1
        mu_ph = self.prior_head(h_spk) * mask_bt1
        log_dur = self.dur_predictor(h_ph.detach() + spk_e.unsqueeze(1), l_lens=l_lens)
        return h_ph, mu_ph, log_dur

    def encode_pitch_energy_features(
        self, log_f0_norm: torch.Tensor, uv_prob: torch.Tensor, energy_norm: torch.Tensor
    ) -> torch.Tensor:
        """Maps `(log_f0_norm, uv_prob, energy_norm)` `[B, T]` -> `pe_emb [B, T, D]`."""
        dt = self.ph_emb.weight.dtype
        f0_voiced = log_f0_norm.float() * (uv_prob.float() >= 0.35).float()
        f0_sin = torch.sin(f0_voiced * math.pi)
        feat = torch.stack([f0_voiced, uv_prob.float(), energy_norm.float(), f0_sin], dim=-1).to(dt)
        return self.pe_cond_mlp(feat)

    def forward_flow_velocity(
        self,
        x_t: torch.Tensor,
        t_scalar: torch.Tensor,
        mu_aligned: torch.Tensor,
        h_aligned: torch.Tensor,
        pos_feat: torch.Tensor,
        spk_e: torch.Tensor,
        pe_emb: Optional[torch.Tensor] = None,
        t_lens: Optional[torch.Tensor] = None,
        mask_bt1: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predicts OT-CFM vector field `v_theta(x_t, t)` -> `[B, T, 100]`."""
        x = self.flow_in(torch.cat([x_t, mu_aligned, pos_feat], dim=-1)) + self.flow_h_proj(h_aligned)
        if self.cfg.use_pitch_energy and pe_emb is not None:
            x = x + self.flow_pe_proj(pe_emb)
        cond_vec = self.time_mlp(self.time_emb(t_scalar).to(x.dtype)) + self.spk_flow_mlp(spk_e)

        n_half = self.cfg.flow_layers // 2
        skips: List[torch.Tensor] = []
        v_f: Optional[torch.Tensor] = None
        v_b: Optional[torch.Tensor] = None
        for idx, blk in enumerate(self.flow_blocks):
            if idx >= n_half:
                sk = skips.pop()
                x = self.skip_projs[idx - n_half](torch.cat([x, sk], dim=-1))
            if self.cfg.use_grad_ckpt and self.training and torch.is_grad_enabled():
                def _run_blk(
                    inp: torch.Tensor,
                    cv: torch.Tensor,
                    vf_in: Optional[torch.Tensor],
                    vb_in: Optional[torch.Tensor],
                    b_mod: PureRwkvAdaFlowBlock = blk,
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                    return b_mod(inp, cv, vf_in, vb_in, lengths=t_lens, mask_bt1=mask_bt1)

                x, v_f, v_b = torch.utils.checkpoint.checkpoint(
                    _run_blk, x, cond_vec, v_f, v_b, use_reentrant=False
                )
            else:
                x, v_f, v_b = blk(x, cond_vec, v_f, v_b, lengths=t_lens, mask_bt1=mask_bt1)
            if idx < n_half:
                skips.append(x)

        sh, sc = self.flow_out_ada(cond_vec).unsqueeze(1).chunk(2, dim=-1)
        x = self.flow_out_ln(x) * (1.0 + sc) + sh
        v = self.flow_out_head(x)
        if mask_bt1 is not None:
            v = v * mask_bt1
        return v

    def forward_loss(
        self,
        ph_ids: torch.Tensor,
        l_lens: torch.Tensor,
        y_mel: torch.Tensor,
        t_lens: torch.Tensor,
        ecapa_1024: torch.Tensor,
        anime_spk_ids: torch.Tensor,
        tone_mods: Optional[torch.Tensor] = None,
        wb_flags: Optional[torch.Tensor] = None,
        f0_hz_gt: Optional[torch.Tensor] = None,
        uv_gt: Optional[torch.Tensor] = None,
        log_energy_gt: Optional[torch.Tensor] = None,
        diag_prior_w: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Computes `L_cfm + L_comb_grad + 0.5*L_prior + 0.4*L_dur + 0.45*L_pitch_energy`."""
        B, L = ph_ids.shape
        T = y_mel.shape[1]
        M = float(self.cfg.n_mels)
        dt = self.ph_emb.weight.dtype
        spk_e = self.encode_speaker(ecapa_1024, anime_spk_ids)
        h_ph, mu_ph, log_dur_pred = self.encode_phonemes(
            ph_ids, l_lens, spk_e, tone_mods=tone_mods, wb_flags=wb_flags
        )

        # 1. Silence-Aware Exact Monotonic Alignment Search (`MAS`) between `mu_ph [B, L, 100]` and `y_mel [B, T, 100]`
        with torch.no_grad():
            mu_f = mu_ph.float()
            ym_f = y_mel.float()
            mu_sq = 0.5 * (mu_f * mu_f).sum(dim=-1, keepdim=True)
            ym_sq = 0.5 * (ym_f * ym_f).sum(dim=-1).unsqueeze(1)
            log_p = (torch.bmm(mu_f, ym_f.transpose(1, 2)) - mu_sq - ym_sq) / M

            # Route true acoustic pause frames (`low mean & low 100-bin peak`, preserving HF sibilants `[s/sh/f/x]`)
            # cleanly into pause/punctuation tokens instead of letting adjacent consonants swallow 40+ silence frames!
            e_mel = ym_f.mean(dim=-1)
            m_max = ym_f.amax(dim=-1)
            is_sil = (torch.sigmoid((-1.22 - e_mel) * 6.0) * torch.sigmoid((-0.65 - m_max) * 5.0)).unsqueeze(1)  # [B, 1, T]
            tk_kind = self.tok_mas_kind[ph_ids.clamp(0, self.cfg.phoneme_vocab_size - 1)].unsqueeze(-1)  # [B, L, 1]
            sil_bias = torch.where(
                tk_kind == 2,
                0.45 * is_sil,
                torch.where(tk_kind == 1, -0.55 * is_sil, -0.25 * is_sil),
            )
            log_p = log_p + sil_bias

            if diag_prior_w > 0.0:
                i_rel = torch.arange(L, device=ph_ids.device, dtype=torch.float32).view(1, L, 1) / l_lens.float().clamp(min=2.0).view(B, 1, 1)
                t_rel = torch.arange(T, device=ph_ids.device, dtype=torch.float32).view(1, 1, T) / t_lens.float().clamp(min=2.0).view(B, 1, 1)
                log_p = log_p - float(diag_prior_w) * ((i_rel - t_rel) ** 2)
            dur_gt = monotonic_align_durations(log_p, l_lens, t_lens)

        # 2. Duration Loss
        ph_mask = (torch.arange(L, device=ph_ids.device).unsqueeze(0) < l_lens.unsqueeze(1)).float()
        log_dur_gt = torch.log1p(dur_gt.float()) * ph_mask
        loss_dur_tok = F.smooth_l1_loss(log_dur_pred.float() * ph_mask, log_dur_gt, reduction="sum") / ph_mask.sum().clamp(min=1.0)
        pred_tot = ((torch.exp(log_dur_pred.float().clamp(max=5.8)) - 1.0).clamp(min=0.0) * ph_mask).sum(dim=-1)
        loss_dur_utt = ((pred_tot - t_lens.float()).abs() / t_lens.float().clamp(min=10.0)).mean()
        loss_dur = loss_dur_tok + 0.35 * loss_dur_utt

        # 3. Frame-Level Expansion + Pitch/UV/Energy Prediction & Smooth Coarticulated Frame Prior
        h_aligned, mu_step, pos_feat, frame_mask = expand_durations_to_frames(h_ph, mu_ph, dur_gt, T)
        fm_f = frame_mask.float()
        fm_2d = fm_f.squeeze(-1)
        denom_f = (fm_f.sum() * self.cfg.n_mels).clamp(min=1.0)
        loss_prior_step = 0.5 * (((y_mel.float() - mu_step.float()) ** 2) * fm_f).sum() / denom_f

        loss_pe = torch.zeros((), device=ph_ids.device, dtype=torch.float32)
        pe_emb: Optional[torch.Tensor] = None
        if self.cfg.use_pitch_energy:
            log_f0_hat, uv_logit_hat, energy_hat = self.pe_predictor(
                h_aligned.detach(), pos_feat, spk_e.detach(), t_lens=t_lens, mask_bt1=frame_mask
            )
            if f0_hz_gt is not None and uv_gt is not None and log_energy_gt is not None:
                # Auto-detect utterances carrying authentic raw-24kHz F0/UV/Energy targets (`energy > -8.5`)
                pe_valid = (log_energy_gt.float().amax(dim=-1, keepdim=True) > -8.5).float()
                if pe_valid.sum().item() > 0.5:
                    fm_pe = fm_2d * pe_valid
                    voiced_m = (uv_gt.float() > 0.5).float() * fm_pe
                    v_sum = voiced_m.sum().clamp(min=1.0)
                    log_f0_gt_n = ((torch.log(f0_hz_gt.float().clamp_min(45.0)) - F0_LOG_MEAN) / F0_LOG_STD) * voiced_m
                    l_f0 = F.smooth_l1_loss(log_f0_hat * voiced_m, log_f0_gt_n, reduction="sum") / v_sum
                    # Explicit F0 Velocity / Pitch-Contour Slope Loss preserves dramatic 14-16st tones & stress!
                    if T > 2:
                        vm_pair = voiced_m[:, 1:] * voiced_m[:, :-1]
                        df0_hat = (log_f0_hat[:, 1:] - log_f0_hat[:, :-1]) * vm_pair
                        df0_gt = (log_f0_gt_n[:, 1:] - log_f0_gt_n[:, :-1]) * vm_pair
                        l_f0_vel = F.smooth_l1_loss(df0_hat, df0_gt, reduction="sum") / vm_pair.sum().clamp(min=1.0)
                    else:
                        l_f0_vel = torch.zeros_like(l_f0)
                    fm_pe_sum = fm_pe.sum().clamp(min=1.0)
                    l_uv = (F.binary_cross_entropy_with_logits(uv_logit_hat, uv_gt.float(), reduction="none") * fm_pe).sum() / fm_pe_sum
                    en_gt_n = ((log_energy_gt.float() - ENERGY_MEAN) / ENERGY_STD).clamp(-4.5, 4.5)
                    l_en = (F.smooth_l1_loss(energy_hat, en_gt_n, reduction="none") * fm_pe).sum() / fm_pe_sum
                    loss_pe = 1.2 * l_f0 + 1.5 * l_f0_vel + 0.5 * l_uv + 0.5 * l_en

            # STRICTLY ZERO ORACLE TARGET LEAKAGE: Always feed `pe_predictor`'s own detached prediction (`100%` train == eval parity!)
            pe_emb = self.encode_pitch_energy_features(
                log_f0_hat.detach(), torch.sigmoid(uv_logit_hat.detach()), energy_hat.detach()
            ) * frame_mask

        if self.cfg.use_frame_prior_refiner and pe_emb is not None:
            # Detach `mu_step` entering refiner so `prior_head` remains a pure minimum-MSE Gaussian template for MAS!
            mu_frame = self.frame_prior_refiner(
                mu_step.detach(), h_aligned, pe_emb, pos_feat, spk_e, t_lens=t_lens, mask_bt1=frame_mask
            )
            l_ref_mse = 0.5 * (((y_mel.float() - mu_frame.float()) ** 2) * fm_f).sum() / denom_f
            l_ref_l1 = ((y_mel.float() - mu_frame.float()).abs() * fm_f).sum() / denom_f
            df_mu = (mu_frame.float()[..., 1:] - mu_frame.float()[..., :-1]) * fm_f
            df_ym = (y_mel.float()[..., 1:] - y_mel.float()[..., :-1]) * fm_f
            l_ref_comb = (df_mu - df_ym).abs().sum() / denom_f
            loss_prior = 1.15 * loss_prior_step + 0.85 * (0.5 * l_ref_mse + 0.5 * l_ref_l1 + 0.30 * l_ref_comb)
        else:
            mu_frame = mu_step
            loss_prior = loss_prior_step

        # 4. Phoneme-Locked Prior-Centered Optimal-Transport Conditional Flow Matching
        z = torch.randn_like(y_mel.float())
        if self.cfg.gaussian_source_cfg:
            x_0 = z * fm_f
        else:
            x_0 = (mu_frame.detach().float() + z) * fm_f

        cond_h = h_aligned
        cond_mu = mu_frame.detach()
        cond_spk = spk_e
        cond_pe = pe_emb
        if self.training and self.cfg.cfg_drop_prob > 0.0:
            drop = (torch.rand((B,), device=ph_ids.device) < self.cfg.cfg_drop_prob)
            if drop.any():
                d3 = drop.view(B, 1, 1)
                d2 = drop.view(B, 1)
                cond_h = torch.where(d3, self.null_h.to(dt).expand_as(h_aligned), cond_h) * frame_mask
                cond_spk = torch.where(d2, self.null_spk.to(dt).expand_as(spk_e), cond_spk)
                if cond_pe is not None:
                    cond_pe = torch.where(d3, self.null_pe.to(dt).expand_as(cond_pe), cond_pe) * frame_mask
                if self.cfg.gaussian_source_cfg:
                    cond_mu = torch.where(d3, self.null_mu.to(dt).expand_as(mu_frame), cond_mu) * frame_mask
                else:
                    # Keep Shared-Prior CFG unbiased (`E[x_0 | cond_mu] == cond_mu`, avoiding 15-bin frequency-pool stress bursts!)
                    cond_mu = cond_mu * frame_mask

        u_rand = torch.rand((B,), device=ph_ids.device, dtype=torch.float32)
        t_scalar = torch.sin(0.5 * math.pi * u_rand)
        t_b11 = t_scalar.view(B, 1, 1)
        sig = self.cfg.sigma_min
        x_t_f32 = ((1.0 - (1.0 - sig) * t_b11) * x_0 + t_b11 * y_mel.float()) * fm_f
        x_t = x_t_f32.to(dt) * frame_mask
        u_target = (y_mel.float() - (1.0 - sig) * x_0) * fm_f

        v_pred = self.forward_flow_velocity(
            x_t=x_t,
            t_scalar=t_scalar,
            mu_aligned=cond_mu,
            h_aligned=cond_h,
            pos_feat=pos_feat,
            spk_e=cond_spk,
            pe_emb=cond_pe,
            t_lens=t_lens,
            mask_bt1=frame_mask,
        ).float()

        bin_idx = torch.arange(self.cfg.n_mels, device=ph_ids.device, dtype=torch.float32).view(1, 1, -1)
        w_freq = 1.0 + 0.60 * torch.sigmoid((bin_idx - 24.0) / 7.0)  # Boosts `> 550 Hz` formant presence!
        diff = (v_pred - u_target) * fm_f
        loss_cfm_mse = (diff * diff * w_freq).sum() / denom_f
        loss_cfm_l1 = (diff.abs() * w_freq).sum() / denom_f

        # Implied `t = 1` Clean Mel Frequency-Gradient Harmonic Comb Sharpness Loss + 5-Band Linear-Power Loss
        x1_hat = (x_t_f32 + (1.0 - t_b11) * v_pred) * fm_f
        df_x1 = x1_hat[..., 1:] - x1_hat[..., :-1]
        df_gt = (y_mel.float()[..., 1:] - y_mel.float()[..., :-1]) * fm_f
        w_t = 0.25 + 0.75 * t_b11
        w_freq_df = 0.5 * (w_freq[..., 1:] + w_freq[..., :-1])
        loss_comb = ((df_x1 - df_gt).abs() * w_t * w_freq_df * fm_f).sum() / denom_f

        # Cures Jensen's inequality `exp(24.5 * s^2)` `-7 dB` mid/high linear band-power loss!
        fm_2d = frame_mask.squeeze(-1).float()
        fm_2d_sum = fm_2d.sum().clamp(min=1.0)
        w_t_2d = w_t.view(B, 1)
        band_acc = torch.zeros((), device=ph_ids.device, dtype=torch.float32)
        for b0, b1 in ((0, 14), (14, 28), (28, 56), (56, 80), (80, 100)):
            lp_x1 = torch.logsumexp((x1_hat[..., b0:b1] * 7.0).clamp(-45.0, 18.0), dim=-1) / 7.0
            lp_gt = torch.logsumexp((y_mel.float()[..., b0:b1] * 7.0).clamp(-45.0, 18.0), dim=-1) / 7.0
            band_acc = band_acc + ((lp_x1 - lp_gt).abs() * w_t_2d * fm_2d).sum() / fm_2d_sum
        loss_band = band_acc / 5.0

        loss_cfm = loss_cfm_mse + 0.30 * loss_cfm_l1 + 0.45 * loss_comb + 0.25 * loss_band

        null_anchor = 0.0 * (self.null_h.sum() + self.null_mu.sum() + self.null_spk.sum())
        if self.cfg.use_pitch_energy:
            null_anchor = null_anchor + 0.0 * self.null_pe.sum()

        total = loss_cfm + 0.55 * loss_prior + 0.45 * loss_dur + 0.45 * loss_pe + null_anchor
        metrics = {
            "loss": float(total.item()),
            "cfm": float(loss_cfm.item()),
            "prior": float(loss_prior.item()),
            "dur": float(loss_dur.item()),
            "pe": float(loss_pe.item()),
        }
        return total, metrics

    def forward(
        self,
        ph_ids: torch.Tensor,
        l_lens: torch.Tensor,
        y_mel: torch.Tensor,
        t_lens: torch.Tensor,
        ecapa_1024: torch.Tensor,
        anime_spk_ids: torch.Tensor,
        tone_mods: Optional[torch.Tensor] = None,
        wb_flags: Optional[torch.Tensor] = None,
        f0_hz_gt: Optional[torch.Tensor] = None,
        uv_gt: Optional[torch.Tensor] = None,
        log_energy_gt: Optional[torch.Tensor] = None,
        diag_prior_w: float = 0.05,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        return self.forward_loss(
            ph_ids=ph_ids,
            l_lens=l_lens,
            y_mel=y_mel,
            t_lens=t_lens,
            ecapa_1024=ecapa_1024,
            anime_spk_ids=anime_spk_ids,
            tone_mods=tone_mods,
            wb_flags=wb_flags,
            f0_hz_gt=f0_hz_gt,
            uv_gt=uv_gt,
            log_energy_gt=log_energy_gt,
            diag_prior_w=diag_prior_w,
        )

    @torch.no_grad()
    def synthesize_mel(
        self,
        text: str,
        ecapa_1024: torch.Tensor,
        anime_spk_id: int = 1,
        n_steps: int = 16,
        cfg_scale: Optional[float] = None,
        temperature: Optional[float] = None,
        length_scale: float = 1.0,
        solver: str = "midpoint",
        return_f0: bool = False,
    ):
        """Synthesizes `[1, 100, T_mel]` normalized Log-Mel (`93.75 Hz`) from raw text (`0%` truncation!)."""
        self.eval()
        dev = self.ph_emb.weight.device
        dt = self.ph_emb.weight.dtype
        clean = sanitize_tts_text(text)
        if not clean:
            empty_m = torch.zeros((1, self.cfg.n_mels, 0), device=dev, dtype=torch.float32)
            return (empty_m, None) if return_f0 else empty_m

        if self.cfg.use_segmental_g2p:
            pids, tmods, wbfs = text_to_segmental_phonemes(clean)
        else:
            pids = text_to_phoneme_ids(clean)
            tmods, wbfs = None, None
        if not pids:
            empty_m = torch.zeros((1, self.cfg.n_mels, 0), device=dev, dtype=torch.float32)
            return (empty_m, None) if return_f0 else empty_m

        default_cfg = 1.50 if self.cfg.gaussian_source_cfg else (1.22 if self.cfg.use_segmental_g2p else 1.24)
        default_temp = 0.72 if self.cfg.gaussian_source_cfg else (0.28 if self.cfg.use_segmental_g2p else 0.30)
        eff_cfg = float(cfg_scale) if cfg_scale is not None else default_cfg
        eff_temp = float(temperature) if temperature is not None else default_temp

        ph_t = torch.tensor([pids], device=dev, dtype=torch.long)
        tm_t = torch.tensor([tmods], device=dev, dtype=torch.long) if tmods is not None else None
        wb_t = torch.tensor([wbfs], device=dev, dtype=torch.long) if wbfs is not None else None
        l_len = torch.tensor([len(pids)], device=dev, dtype=torch.long)
        ec_t = ecapa_1024.to(device=dev).view(1, -1)
        aid_t = torch.tensor([anime_spk_id], device=dev, dtype=torch.long)

        spk_e = self.encode_speaker(ec_t, aid_t)
        h_ph, mu_ph, log_dur = self.encode_phonemes(ph_t, l_len, spk_e, tone_mods=tm_t, wb_flags=wb_t)

        # Natural prosodic & physiological duration decoding (@ 93.75 Hz = 10.67 ms/frame):
        #   - Preserves Mandarin `I_zero` (`y-/w-` glides) and `(F_*, T_1..T_5)` nasal codas (`-n/-ng`) while capping >90 ms breathy tails!
        #   - Prevents onset consonants `I_*` / `E_*` from crushing following vowel nuclei!
        dur_raw = (torch.exp(log_dur[0].float().clamp(min=0.35, max=5.2)) - 1.0).clamp(min=1.0)
        toks = [ID2TOK.get(i, "") for i in pids]
        n_toks = len(toks)
        punct_set = {"!", "?", ".", ",", ";", ":", "…"}

        for idx in range(n_toks - 1):
            tk_c = toks[idx]
            tk_n = toks[idx + 1]
            if tk_c.startswith("I_") and tk_n.startswith("F_"):
                if tk_c == "I_zero":
                    # Preserve natural `y-/w-` glide onset (`2–5.5` frames = `21–59 ms`), only trimming excessive leading pause absorption!
                    di = float(dur_raw[idx].item())
                    df = float(dur_raw[idx + 1].item())
                    if di > 6.0:
                        dur_raw[idx + 1] = df + (di - 4.5) * 0.45
                        dur_raw[idx] = 4.5
                else:
                    di = float(dur_raw[idx].item())
                    df = float(dur_raw[idx + 1].item())
                    lim_i = 13.5 if self.cfg.use_segmental_g2p else 9.5
                    if di > lim_i:
                        target_i = 9.0 if self.cfg.use_segmental_g2p else 7.2
                        if df < 8.5:
                            dur_raw[idx + 1] = min(14.0, df + min(di - target_i, 8.5 - df + 2.0))
                        dur_raw[idx] = target_i
            elif (
                tk_c.startswith("E_")
                and not tk_c[-1:].isdigit()
                and tk_n.startswith("E_")
                and tk_n[-1:].isdigit()
            ):
                dc = float(dur_raw[idx].item())
                dv = float(dur_raw[idx + 1].item())
                is_stressed_v = tk_n[-1:] in ("1", "2")
                if tk_c in ("E_R", "E_L", "E_W", "E_Y") and dc > 7.2:
                    if is_stressed_v and dv < 8.6:
                        dur_raw[idx + 1] = dv + min(dc - 6.4, 8.6 - dv)
                    elif (not is_stressed_v) and dv < 3.6:
                        dur_raw[idx + 1] = min(4.6, dv + min(dc - 6.0, 4.6 - dv))
                    dur_raw[idx] = 6.4 if is_stressed_v else 5.8
                elif dc > 8.0:
                    if is_stressed_v and dv < 7.8:
                        give = min(dc - 5.8, 7.8 - dv)
                        dur_raw[idx + 1] = dv + give
                        dur_raw[idx] = dc - give
                    elif not is_stressed_v:
                        dur_raw[idx] = min(dc, 6.8)
            elif (
                tk_c.startswith("E_")
                and tk_c[-1:] in ("1", "2")
                and tk_n in ("E_M", "E_N", "E_NG", "E_L", "E_R")
            ):
                dv = float(dur_raw[idx].item())
                dc = float(dur_raw[idx + 1].item())
                if dv < 6.8 and dc > 7.8:
                    give = min(dc - 6.4, 7.0 - dv)
                    dur_raw[idx] = dv + give
                    dur_raw[idx + 1] = dc - give

        # Rebalance Mandarin `(F_*, T_1..T_5)` rhyme split in V6 (`not use_segmental_g2p`):
        # Keeps learned MAS nasal codas (`-n/-ng` aligned on `T_k`) 100% intact while keeping `T_5` neutral tones light!
        if not self.cfg.use_segmental_g2p:
            for idx in range(n_toks - 1):
                tk_f = toks[idx]
                tk_t = toks[idx + 1]
                if tk_f.startswith("F_") and tk_t.startswith("T_"):
                    df = float(dur_raw[idx].item())
                    dt_r = float(dur_raw[idx + 1].item())
                    if tk_t == "T_5":
                        if df < 2.2 and dt_r > 2.4:
                            give = min(dt_r - 1.8, 2.4 - df)
                            df += give
                            dt_r -= give
                        dur_raw[idx] = min(4.8, max(2.0, df))
                        dur_raw[idx + 1] = min(2.6, max(1.2, dt_r))
                    else:
                        is_nasal = tk_f.endswith("n") or tk_f.endswith("ng")
                        if df < 3.8 and dt_r > 4.8:
                            give = min(dt_r - 4.2, 4.0 - df)
                            df += give
                            dt_r -= give
                        t_min = 3.6 if is_nasal else 2.6
                        t_max = 8.5 if is_nasal else 7.2
                        dur_raw[idx] = min(20.0, max(3.6, df))
                        dur_raw[idx + 1] = min(t_max, max(t_min, dt_r))

        en_plosives = {"E_P", "E_T", "E_K", "E_B", "E_D", "E_G"}
        en_sibilants = {"E_S", "E_SH", "E_Z", "E_F", "E_TH"}
        en_tense_v1 = {"E_EY1", "E_AY1", "E_OY1", "E_AW1", "E_OW1", "E_IY1", "E_UW1", "E_AA1", "E_AO1", "E_AE1", "E_ER1"}
        en_tense_v0 = {"E_IY0", "E_OW0", "E_UW0"}
        if n_toks > 0 and toks[0] == "<bos>":
            dur_raw[0] = dur_raw[0].clamp(min=1.0, max=2.2)

        def _word_has_only_zero_stress(wb_idx: int, direction: int) -> bool:
            st_seen: List[str] = []
            j = wb_idx + direction
            while 0 <= j < n_toks:
                tj = toks[j]
                if tj == "<wb>" or tj in punct_set or tj in ("<bos>", "<eos>") or tj.startswith(("I_", "F_", "T_")):
                    break
                if tj.startswith("E_") and tj[-1:] in ("0", "1", "2"):
                    st_seen.append(tj[-1])
                j += direction
            return bool(st_seen) and all(s == "0" for s in st_seen)

        for idx, tk in enumerate(toks):
            tm_val = int(tmods[idx]) if (tmods is not None and idx < len(tmods)) else 0
            next_is_punct = (idx + 1 < n_toks) and (toks[idx + 1] in punct_set or toks[idx + 1] == "<eos>")
            if tk in punct_set:
                is_final_punct = idx >= n_toks - 2
                if is_final_punct:
                    dur_raw[idx] = dur_raw[idx].clamp(min=2.0, max=4.5)
                elif tk == ",":
                    if float(dur_raw[idx].item()) < 2.8:
                        dur_raw[idx] = dur_raw[idx].clamp(min=1.0, max=2.2)
                    else:
                        dur_raw[idx] = dur_raw[idx].clamp(min=6.0, max=28.0)
                else:
                    dur_raw[idx] = dur_raw[idx].clamp(min=11.0, max=36.0)
            elif tk == "<eos>":
                dur_raw[idx] = dur_raw[idx].clamp(min=2.0, max=3.5)
            elif tk == "<wb>":
                # Smooth liaison (`1.0-1.8f`) on clitic function words ("spirit_of_Fontaine", "want_to_be"); crisp `1.5-3.2f` on content words!
                if _word_has_only_zero_stress(idx, -1) or _word_has_only_zero_stress(idx, +1):
                    dur_raw[idx] = dur_raw[idx].clamp(min=1.0, max=1.8)
                else:
                    dur_raw[idx] = dur_raw[idx].clamp(min=1.5, max=3.2)
            elif tk.startswith("E_") and tk[-1:].isdigit():
                # 3-tier English stress timing (`0` reduced < `2` secondary < `1` primary nuclear stress!)
                if tk.endswith("0"):
                    if tk in en_tense_v0:
                        dur_raw[idx] = dur_raw[idx].clamp(min=(5.6 if next_is_punct else 2.8), max=(11.5 if next_is_punct else 7.6))
                    else:
                        dur_raw[idx] = dur_raw[idx].clamp(min=(4.6 if next_is_punct else 2.2), max=(9.0 if next_is_punct else 6.0))
                elif tk.endswith("2"):
                    dur_raw[idx] = dur_raw[idx].clamp(min=(7.2 if next_is_punct else 4.4), max=(16.0 if next_is_punct else 13.0))
                elif tk in en_tense_v1:
                    dur_raw[idx] = dur_raw[idx].clamp(min=(9.4 if next_is_punct else 6.6), max=25.0)
                else:
                    dur_raw[idx] = dur_raw[idx].clamp(min=(8.2 if next_is_punct else 5.6), max=22.0)
            elif tk in en_plosives:
                # Intervocalic American flap `[ɾ]` (`watery`, `little`, `latency`, `clarity`) stays quick (`1.6–3.4f`)!
                prev_tk = toks[idx - 1] if idx > 0 else ""
                next_tk = toks[idx + 1] if (idx + 1 < n_toks) else ""
                is_flap = (
                    tk in ("E_T", "E_D")
                    and next_tk.startswith("E_")
                    and next_tk.endswith("0")
                    and (
                        (prev_tk.startswith("E_") and prev_tk[-1:] in ("1", "2"))
                        or (prev_tk == "E_R" and idx >= 2 and toks[idx - 2].startswith("E_") and toks[idx - 2][-1:] in ("1", "2"))
                    )
                )
                if is_flap:
                    dur_raw[idx] = dur_raw[idx].clamp(min=1.6, max=3.4)
                else:
                    dur_raw[idx] = dur_raw[idx].clamp(min=2.8, max=(10.2 if next_is_punct else 6.6))
            elif tk in en_sibilants:
                dur_raw[idx] = dur_raw[idx].clamp(min=3.0, max=(14.5 if next_is_punct else 12.0))
            elif tk.startswith("E_"):
                dur_raw[idx] = dur_raw[idx].clamp(min=2.4, max=(13.5 if next_is_punct else 10.0))
            elif self.cfg.use_segmental_g2p:
                if tk.startswith("I_"):
                    nxt_tm = int(tmods[idx + 1]) if (tmods is not None and idx + 1 < len(tmods)) else 0
                    if nxt_tm in (5, 13, 18):
                        dur_raw[idx] = dur_raw[idx].clamp(min=2.0, max=5.0)
                    else:
                        dur_raw[idx] = dur_raw[idx].clamp(min=3.6, max=10.5)
                elif tk.startswith("F_"):
                    if tm_val == 19:
                        dur_raw[idx] = dur_raw[idx].clamp(min=2.0, max=5.0)
                    elif tm_val in (5, 13, 18):
                        dur_raw[idx] = dur_raw[idx].clamp(min=2.2, max=5.8)
                    else:
                        dur_raw[idx] = dur_raw[idx].clamp(min=5.6, max=26.0)
            elif tk.startswith("I_") and tk != "I_zero":
                is_t5_init = (idx + 2 < n_toks) and (toks[idx + 2] == "T_5")
                if is_t5_init:
                    dur_raw[idx] = dur_raw[idx].clamp(min=1.8, max=4.6)
                else:
                    dur_raw[idx] = dur_raw[idx].clamp(min=2.2, max=9.2)

        dur_f = dur_raw * float(length_scale)
        cum_r = torch.round(torch.cumsum(dur_f, dim=0)).long()
        prev_r = torch.cat([torch.zeros(1, device=dev, dtype=torch.long), cum_r[:-1]], dim=0)
        dur_int_1d = (cum_r - prev_r).clamp(min=1)
        dur_int = dur_int_1d.unsqueeze(0)
        t_tot = int(dur_int.sum().item())

        h_al, mu_step, pos_f, frame_m = expand_durations_to_frames(h_ph, mu_ph, dur_int, t_tot)

        # Gentle neutral-tone (`T_5` / `E_*0` unstressed function word) prior de-emphasis (-2.1 dB on `T_5` particles like `啦/的/了`)
        dur_list = dur_int_1d.tolist()
        t5_atten = torch.zeros((1, t_tot, 1), device=dev, dtype=torch.float32)
        cur_p = 0
        for idx, d_i in enumerate(dur_list):
            tk = toks[idx]
            tm_val = int(tmods[idx]) if (tmods is not None and idx < len(tmods)) else 0
            is_neutral_zh = (
                (self.cfg.use_segmental_g2p and tk.startswith("F_") and tm_val in (5, 13, 18))
                or ((not self.cfg.use_segmental_g2p) and (tk == "T_5" or (tk.startswith("F_") and idx + 1 < n_toks and toks[idx + 1] == "T_5")))
            )
            if is_neutral_zh:
                t5_atten[:, cur_p : cur_p + d_i, :] = -0.075
            cur_p += d_i
        if float(t5_atten.abs().max().item()) > 0.0:
            t5_smooth = F.avg_pool1d(F.pad(t5_atten.transpose(1, 2), (2, 2), mode="replicate"), kernel_size=5, stride=1).transpose(1, 2)
            mu_step = (mu_step.float() + t5_smooth).to(dt)

        pe_emb: Optional[torch.Tensor] = None
        f0_hz_out: Optional[torch.Tensor] = None
        if self.cfg.use_pitch_energy:
            log_f0_hat, uv_logit_hat, energy_hat = self.pe_predictor(
                h_al, pos_f, spk_e, t_lens=None, mask_bt1=frame_m
            )
            uv_prob = torch.sigmoid(uv_logit_hat)
            pe_emb = self.encode_pitch_energy_features(log_f0_hat, uv_prob, energy_hat) * frame_m
            f0_hz_core = torch.exp(log_f0_hat * F0_LOG_STD + F0_LOG_MEAN).clamp(55.0, 720.0) * (uv_prob >= 0.30).float()
            f0_hz_out = F.pad(f0_hz_core, (4, 6), value=0.0)

        if self.cfg.use_frame_prior_refiner and pe_emb is not None:
            mu_al = self.frame_prior_refiner(mu_step, h_al, pe_emb, pos_f, spk_e, t_lens=None, mask_bt1=frame_m)
        else:
            mu_al = mu_step

        n_ode = max(2, int(n_steps))
        u_cpu = torch.linspace(0.0, 1.0, n_ode + 1, dtype=torch.float32)
        t_cpu = torch.sin(0.5 * math.pi * u_cpu).tolist()

        noise_z = torch.randn((1, t_tot, self.cfg.n_mels), device=dev, dtype=torch.float32) * eff_temp
        x_f32 = noise_z if self.cfg.gaussian_source_cfg else (mu_al.float() + noise_z)

        # Balanced, nearly-flat CFG curve (`1.12 -> eff_cfg`): prevents high-F0 2F0..5F0 harmonic overshoot & Vocos octave drops!
        bin_idx_f = torch.arange(self.cfg.n_mels, device=dev, dtype=torch.float32).view(1, 1, -1)
        low_cfg = min(eff_cfg, 1.12)
        cfg_ramp = low_cfg + max(0.0, eff_cfg - low_cfg) * ((bin_idx_f - 14.0) / 18.0).clamp(0.0, 1.0)

        use_cfg = eff_cfg > 1.01
        if use_cfg:
            h_cat = torch.cat([h_al, self.null_h.to(dt).expand_as(h_al)], dim=0)
            if self.cfg.gaussian_source_cfg:
                mu_uncond = self.null_mu.to(dt).expand_as(mu_al)
            else:
                # Shared-Prior CFG: matches prior-centered `E[x_0 | mu_al] == mu_al`, eliminating 15-bin frequency-pool stress bursts!
                mu_uncond = mu_al
            mu_cat = torch.cat([mu_al, mu_uncond], dim=0)
            pos_uncond = pos_f.clone()
            if pos_uncond.shape[-1] >= 4:
                pos_uncond[..., 3] = 0.0  # Zero onset impulse flag on unconditional branch to prevent onset accent pops
            pos_cat = torch.cat([pos_f, pos_uncond], dim=0)
            spk_cat = torch.cat([spk_e, self.null_spk.to(dt).expand_as(spk_e)], dim=0)
            pe_cat = (
                torch.cat([pe_emb, self.null_pe.to(dt).expand_as(pe_emb)], dim=0)
                if (self.cfg.use_pitch_energy and pe_emb is not None)
                else None
            )

        sub_bands = ((0, 16), (16, 32), (32, 56), (56, 80), (80, self.cfg.n_mels))

        def _eval_vel(x_state_f32: torch.Tensor, t_val: float) -> torch.Tensor:
            x_in = x_state_f32.to(dt)
            if use_cfg:
                x_cat = torch.cat([x_in, x_in], dim=0)
                t_vec = torch.tensor([t_val, t_val], device=dev, dtype=torch.float32)
                v_both = self.forward_flow_velocity(
                    x_t=x_cat,
                    t_scalar=t_vec,
                    mu_aligned=mu_cat,
                    h_aligned=h_cat,
                    pos_feat=pos_cat,
                    spk_e=spk_cat,
                    pe_emb=pe_cat,
                    t_lens=None,
                    mask_bt1=None,
                )
                v_c, v_u = v_both[0:1].float(), v_both[1:2].float()
                v_cfg = v_u + cfg_ramp * (v_c - v_u)
                # 5-Sub-Band Mean-Centered Std-Rescaling: prevents localized 1-3.5 kHz ear-canal stress bursts!
                v_out = torch.empty_like(v_cfg)
                for b0, b1 in sub_bands:
                    vc_b = v_c[:, :, b0:b1]
                    vg_b = v_cfg[:, :, b0:b1]
                    mc_b = vc_b.mean(dim=-1, keepdim=True)
                    mg_b = vg_b.mean(dim=-1, keepdim=True)
                    sc_b = (vc_b - mc_b).std(dim=-1, keepdim=True, unbiased=False)
                    sg_b = (vg_b - mg_b).std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
                    ratio_b = (sc_b / sg_b).clamp(max=1.0)
                    dm_b = (mg_b - mc_b).clamp(-0.22, 0.22)
                    v_resc = mc_b + dm_b + (vg_b - mg_b) * ratio_b
                    v_out[:, :, b0:b1] = 0.80 * v_resc + 0.20 * vg_b
                return v_out
            t_vec1 = torch.tensor([t_val], device=dev, dtype=torch.float32)
            return self.forward_flow_velocity(
                x_t=x_in,
                t_scalar=t_vec1,
                mu_aligned=mu_al,
                h_aligned=h_al,
                pos_feat=pos_f,
                spk_e=spk_e,
                pe_emb=pe_emb,
                t_lens=None,
                mask_bt1=None,
            ).float()

        use_mid = str(solver).lower() == "midpoint"
        for s_idx in range(n_ode):
            t0_s = float(t_cpu[s_idx])
            t1_s = float(t_cpu[s_idx + 1])
            dt_step = t1_s - t0_s
            v0 = _eval_vel(x_f32, t0_s)
            if use_mid:
                x_mid = x_f32 + (0.5 * dt_step) * v0
                v_mid = _eval_vel(x_mid, t0_s + 0.5 * dt_step)
                x_f32 = x_f32 + dt_step * v_mid
            else:
                x_f32 = x_f32 + dt_step * v0

        sil_val = (-11.512925 - (-5.5)) / 3.5

        # Soft LogSumExp Linear-Power Syllable Crest Guard (`<= +5.8 dB` above utterance median voiced power):
        # Eliminates `+11..+14 dB` phrase-edge / particle stress spikes while preserving natural dynamic contour!
        fr_mean = x_f32[:, :, :64].mean(dim=-1, keepdim=True)
        voiced_m = (fr_mean.squeeze(0).squeeze(-1) > -0.95)
        if int(voiced_m.sum().item()) >= 6:
            # 1 Mel norm unit = 3.5 Nats amplitude = 7.0 Nats power (30.40 dB)
            fr_lse = (torch.logsumexp((7.0 * x_f32[:, :, :76]).clamp(-25.0, 25.0), dim=-1, keepdim=True) - math.log(76.0)) / 7.0
            med_lse = float(fr_lse[0, voiced_m, 0].median().item())
            knee_u = med_lse + 0.145   # +4.4 dB linear passband
            ceil_u = 0.055             # smooth tanh asymptote at +6.1 dB max syllable crest
            over_u = F.relu(fr_lse - knee_u)
            shift_u = over_u - ceil_u * torch.tanh(over_u / ceil_u)
            x_f32 = x_f32 - shift_u

        # Smooth studio pause floor ONLY on long sentence-stop interiors (`>= 96 ms` after release, never touching commas!)
        cur_f = 0
        for idx, d_i in enumerate(dur_list):
            tk = toks[idx]
            if tk in {".", "!", "?", ";"} and d_i >= 16:
                s_in = cur_f + 9
                e_in = cur_f + d_i - 3
                if e_in > s_in:
                    quiet_w = torch.sigmoid((-fr_mean[:, s_in:e_in, :] - 1.25) * 8.0)
                    x_f32[:, s_in:e_in, :] = x_f32[:, s_in:e_in, :] * (1.0 - 0.50 * quiet_w) + sil_val * (0.50 * quiet_w)
            cur_f += d_i

        pad_l = torch.full((1, 4, self.cfg.n_mels), sil_val, device=dev, dtype=torch.float32)
        pad_r = torch.full((1, 6, self.cfg.n_mels), sil_val, device=dev, dtype=torch.float32)
        x_out = torch.cat([pad_l, x_f32, pad_r], dim=1).transpose(1, 2)  # [1, 100, T_mel + 10]
        if return_f0:
            return x_out, f0_hz_out
        return x_out

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Rwkv7MelFlowTTS":
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd: Dict[str, torch.Tensor] = ck["model"] if "model" in ck else ck
        raw_cfg = dict(ck.get("cfg", {}))
        if "version" not in raw_cfg and "tone_emb.weight" not in sd:
            # Automatic legacy V6 compatibility detection
            raw_cfg.update({
                "version": 6,
                "use_segmental_g2p": False,
                "use_pitch_energy": False,
                "use_frame_prior_refiner": False,
                "use_2d_freq_conv": False,
                "gaussian_source_cfg": False,
            })
        valid_fields = set(PureMelFlowConfig.__dataclass_fields__.keys())
        cfg = PureMelFlowConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        mod = cls(cfg)
        mod.load_state_dict(sd, strict=True)
        return mod.to(device=device, dtype=dtype).eval()
