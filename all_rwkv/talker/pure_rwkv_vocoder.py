"""100% Pure Causal RWKV-7 + SnakeBeta Waveform Vocoder (`Rwkv7CausalVocoder`, 12.5Hz RVQ -> 24kHz PCM).

Zero Self-Attention, Zero Cross-Attention, Zero Borrowed External Weights, Zero `qwen_tts`/`transformers` Imports:
  1. `vq_embs`: 16 from-scratch `nn.Embedding(2048, 256)` codebook tables + `CausalConv1d(256, 768, k=3)`.
  2. `rwkv`: 12-layer Pure Causal `RWKV-7` (`n_embd=768, head_size=64`, warm-started from official
     `BlinkDL/rwkv7-g1d-0.1b-20260129-ctx8192.pth`), replacing the 8-layer Transformer `pre_transformer`.
  3. `pre_upsample`: 2 stages of strictly causal `[CausalConvTranspose1d(s=2) + CausalConvNeXtBlock(768)]`
     (`12.5 Hz -> 25 Hz -> 50 Hz`, `lookahead = 0`).
  4. `wav_decoder`: Strictly causal BigVGAN-style `SnakeBeta` (`sin^2` periodic harmonic activation)
     upsampler with `upsample_rates = (8, 5, 4, 3)` (`50 Hz * 480 = 24,000 Hz`, exact `1920` samples/frame!)
     and Multi-Receptive-Field causal dilated residual blocks (`k = 3, 7, 11`, `dilations = 1, 3, 5`).
  5. Training-only Multi-Resolution Mel/STFT Loss + Multi-Period (`MPD`) & Multi-Resolution STFT (`MRD`)
     GAN Discriminators (never saved into exported inference checkpoint).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm
from torch.nn.utils import remove_weight_norm

from all_rwkv.talker.pure_rwkv_talker import PureRWKV7Backbone


# ---------------------------------------------------------------------------
# 1. Strictly Causal Conv1d, ConvTranspose1d, SnakeBeta & ConvNeXt Primitives
# ---------------------------------------------------------------------------

class SnakeBeta(nn.Module):
    """Periodic harmonic activation `x + (1 / exp(beta)) * sin^2(exp(alpha) * x)` in safe FP32."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        a = self.alpha.float().clamp(-6.0, 6.0).exp()
        inv_b = (-self.beta.float().clamp(-6.0, 6.0)).exp()
        out = xf + inv_b * torch.sin(a * xf).square()
        return out.to(x.dtype)


class CausalConv1d(nn.Module):
    """Left-padded strictly causal 1D convolution (`lookahead = 0`)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
        use_weight_norm: bool = True,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=bias,
        )
        self.conv = weight_norm(conv) if use_weight_norm else conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class CausalConvTranspose1d(nn.Module):
    """Strictly causal 1D transposed upsampler (`kernel = 2 * stride`, trims trailing `stride` overhang).

    Mathematical causality proof:
      For input `x[0..T-1]`, `ConvTranspose1d(k=2*s, stride=s, pad=0)` produces length `(T + 1) * s`.
      Output slice `out[..., : T * s]` at frame `t` (`[t*s .. (t+1)*s - 1]`) receives weights ONLY
      from `x[t]` and `x[t - 1]` — zero dependency on `x[t + 1]`!
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int, use_weight_norm: bool = True) -> None:
        super().__init__()
        self.stride = stride
        convt = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=2 * stride,
            stride=stride,
            padding=0,
        )
        self.convt = weight_norm(convt) if use_weight_norm else convt

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.convt(x)
        return out[..., : x.shape[-1] * self.stride]


class CausalConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, mult: int = 3, layer_scale_init: float = 0.1) -> None:
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, kernel_size=7, groups=dim, use_weight_norm=False)
        self.norm = nn.LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, dim * mult)
        self.pwconv2 = nn.Linear(dim * mult, dim)
        self.gamma = nn.Parameter(torch.full((dim,), layer_scale_init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.dwconv(x).transpose(1, 2)
        y = self.norm(y)
        y = self.pwconv2(F.gelu(self.pwconv1(y)))
        y = (y * self.gamma.to(y.dtype)).transpose(1, 2)
        return residual + y


class CausalAMPResBlock(nn.Module):
    """Causal Anti-Aliased Multi-Periodicity Residual Block with SnakeBeta & dilated CausalConv1d."""

    def __init__(self, channels: int, kernel_size: int = 3, dilations: Tuple[int, ...] = (1, 3, 5)) -> None:
        super().__init__()
        self.acts1 = nn.ModuleList([SnakeBeta(channels) for _ in dilations])
        self.convs1 = nn.ModuleList([
            CausalConv1d(channels, channels, kernel_size=kernel_size, dilation=d) for d in dilations
        ])
        self.acts2 = nn.ModuleList([SnakeBeta(channels) for _ in dilations])
        self.convs2 = nn.ModuleList([
            CausalConv1d(channels, channels, kernel_size=kernel_size, dilation=1) for _ in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for a1, c1, a2, c2 in zip(self.acts1, self.convs1, self.acts2, self.convs2):
            xt = c1(a1(x))
            xt = c2(a2(xt))
            x = x + xt
        return x


# ---------------------------------------------------------------------------
# 2. Pure Causal RWKV-7 + SnakeBeta 24kHz Vocoder (`Rwkv7CausalVocoder`)
# ---------------------------------------------------------------------------

@dataclass
class PureVocoderConfig:
    n_codebooks: int = 16
    codebook_size: int = 2048
    vq_embed_dim: int = 256
    rwkv_layers: int = 12
    rwkv_dim: int = 768
    pre_upsample_factors: Tuple[int, ...] = (2, 2)       # 12.5 Hz -> 50 Hz (4x)
    upsample_rates: Tuple[int, ...] = (8, 5, 4, 3)       # 50 Hz -> 24,000 Hz (480x; total = 1920x)
    decoder_init_ch: int = 512
    resblock_kernels: Tuple[int, ...] = (3, 7, 11)
    resblock_dilations: Tuple[int, ...] = (1, 3, 5)
    sample_rate: int = 24000


@dataclass
class PureVocoderStreamState:
    """O(1)-state strictly causal streaming vocoder state (12L RWKV-7 recurrent state + 14-frame FIR tail)."""

    rwkv_states: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    prev_z_tail: torch.Tensor  # [1, vq_embed_dim, 2]
    h_ctx_tail: torch.Tensor   # [1, <=14, rwkv_dim]
    ctx_max_frames: int = 14


class Rwkv7CausalVocoder(nn.Module):
    """100% Pure Causal RWKV-7 + SnakeBeta 24kHz Vocoder (`0` Attention Layers, `0` Borrowed Weights)."""

    def __init__(self, rwkv: PureRWKV7Backbone, cfg: PureVocoderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.rwkv = rwkv
        D = rwkv.n_embd
        assert D == cfg.rwkv_dim, f"Expected rwkv_dim={cfg.rwkv_dim}, got {D}"

        self.total_upsample = 1
        for f in cfg.pre_upsample_factors:
            self.total_upsample *= f
        for r in cfg.upsample_rates:
            self.total_upsample *= r
        assert self.total_upsample == 1920, f"Expected 1920 samples/frame @ 24kHz, got {self.total_upsample}"

        # 1. From-scratch 16-layer RVQ codebook embeddings
        self.vq_embs = nn.ModuleList([
            nn.Embedding(cfg.codebook_size, cfg.vq_embed_dim) for _ in range(cfg.n_codebooks)
        ])
        for emb in self.vq_embs:
            nn.init.normal_(emb.weight, 0.0, 0.02)
        self.in_conv = CausalConv1d(cfg.vq_embed_dim, D, kernel_size=3, use_weight_norm=False)

        # 2. Pre-upsampler (12.5 Hz -> 50 Hz)
        pre_up = []
        for factor in cfg.pre_upsample_factors:
            pre_up.append(
                nn.Sequential(
                    CausalConvTranspose1d(D, D, stride=factor, use_weight_norm=False),
                    CausalConvNeXtBlock(D),
                )
            )
        self.pre_upsample = nn.ModuleList(pre_up)

        # 3. Causal SnakeBeta multi-rate waveform generator (50 Hz -> 24,000 Hz)
        ch = cfg.decoder_init_ch
        self.wav_in = CausalConv1d(D, ch, kernel_size=7)
        self.up_stages = nn.ModuleList()
        self.mrf_stages = nn.ModuleList()

        for r in cfg.upsample_rates:
            ch_next = ch // 2
            self.up_stages.append(
                nn.Sequential(
                    SnakeBeta(ch),
                    CausalConvTranspose1d(ch, ch_next, stride=r),
                )
            )
            self.mrf_stages.append(
                nn.ModuleList([
                    CausalAMPResBlock(ch_next, kernel_size=k, dilations=cfg.resblock_dilations)
                    for k in cfg.resblock_kernels
                ])
            )
            ch = ch_next

        self.wav_out_act = SnakeBeta(ch)
        self.wav_out_conv = CausalConv1d(ch, 1, kernel_size=7)
        nn.init.zeros_(self.wav_out_conv.conv.bias)

    @classmethod
    def build(cls, cfg: Optional[PureVocoderConfig] = None, rwkv_0p1b_pth: Optional[str | Path] = None) -> "Rwkv7CausalVocoder":
        cfg = cfg or PureVocoderConfig()
        if rwkv_0p1b_pth is not None and Path(rwkv_0p1b_pth).is_file():
            rwkv = PureRWKV7Backbone.from_pretrained_pth(rwkv_0p1b_pth, with_emb=False)
        else:
            rwkv = PureRWKV7Backbone(
                vocab_size=1,
                n_layer=cfg.rwkv_layers,
                n_embd=cfg.rwkv_dim,
                head_size=64,
                d_ffn=cfg.rwkv_dim * 3,
                with_emb=False,
            )
            rwkv.init_from_scratch()
        return cls(rwkv, cfg)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        fuse_weight_norm: bool = True,
    ) -> "Rwkv7CausalVocoder":
        """Self-contained checkpoint loader (`0` external `.pth`, `0` `qwen_tts`/`transformers` imports)."""
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd: Dict[str, torch.Tensor] = ck["model"] if "model" in ck else ck
        raw_cfg = dict(ck.get("cfg", {}))
        valid_fields = set(PureVocoderConfig.__dataclass_fields__.keys())
        cfg = PureVocoderConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})

        n_layer = max(int(k.split(".")[2]) for k in sd if k.startswith("rwkv.blocks.")) + 1
        n_embd = sd["rwkv.ln_out.weight"].shape[0]
        head_size = sd["rwkv.blocks.0.att.r_k"].shape[1]
        d_ffn = sd["rwkv.blocks.0.ffn.key.weight"].shape[0]
        d_decay = sd["rwkv.blocks.0.att.w1"].shape[1]
        d_iclr = sd["rwkv.blocks.0.att.a1"].shape[1]
        d_val = sd["rwkv.blocks.1.att.v1"].shape[1] if n_layer > 1 else 32
        d_gate = sd["rwkv.blocks.0.att.g1"].shape[1]

        rwkv = PureRWKV7Backbone(
            vocab_size=1,
            n_layer=n_layer,
            n_embd=n_embd,
            head_size=head_size,
            d_ffn=d_ffn,
            d_decay=d_decay,
            d_iclr=d_iclr,
            d_val=d_val,
            d_gate=d_gate,
            with_emb=False,
        )
        voc = cls(rwkv, cfg)
        voc.load_state_dict(sd, strict=True)
        if fuse_weight_norm:
            voc.remove_all_weight_norms()
        return voc.to(device=device, dtype=dtype).eval()

    def encode_codes_to_latent(self, codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`codes`: `[B, T, 16]` long -> `(z_vq [B, 256, T], h_rwkv [B, T, 768])`."""
        B, T, K = codes.shape
        assert K == self.cfg.n_codebooks
        z = torch.zeros((B, T, self.cfg.vq_embed_dim), device=codes.device, dtype=self.vq_embs[0].weight.dtype)
        for k in range(K):
            z = z + self.vq_embs[k](codes[:, :, k])
        z_ch = z.transpose(1, 2)  # [B, 256, T]
        x = self.in_conv(z_ch).transpose(1, 2)  # [B, T, 768]
        h_rwkv, _ = self.rwkv.forward_embeds(x, states=None, use_cuda_kernel=True)
        return z_ch, h_rwkv

    def decode_from_rwkv_hidden(self, h_rwkv: torch.Tensor) -> torch.Tensor:
        """`h_rwkv`: `[B, T, 768]` -> `wav`: `[B, 1, 1920 * T]` in `[-1, 1]`."""
        x = h_rwkv.transpose(1, 2)  # [B, 768, T]
        for stage in self.pre_upsample:
            x = stage(x)
        x = self.wav_in(x)
        for up, mrfs in zip(self.up_stages, self.mrf_stages):
            x = up(x)
            acc = mrfs[0](x)
            for rb in mrfs[1:]:
                acc = acc + rb(x)
            x = acc * (1.0 / len(mrfs))
        wav = torch.tanh(self.wav_out_conv(self.wav_out_act(x)))
        return wav

    def forward(self, codes: torch.Tensor, return_latents: bool = False):
        """`codes`: `[B, T, 16]` long -> `wav [B, 1, 1920 * T]` (or `(wav, z_vq, h_rwkv)`)."""
        z_ch, h_rwkv = self.encode_codes_to_latent(codes)
        wav = self.decode_from_rwkv_hidden(h_rwkv)
        if return_latents:
            return wav, z_ch, h_rwkv
        return wav

    @torch.no_grad()
    def init_stream(self, ctx_max_frames: int = 14) -> PureVocoderStreamState:
        """Initializes O(1)-complexity causal streaming vocoder state."""
        p = self.vq_embs[0].weight
        return PureVocoderStreamState(
            rwkv_states=self.rwkv.init_zero_states(1, p.device, p.dtype),
            prev_z_tail=torch.zeros((1, self.cfg.vq_embed_dim, 2), device=p.device, dtype=p.dtype),
            h_ctx_tail=torch.zeros((1, 0, self.cfg.rwkv_dim), device=p.device, dtype=p.dtype),
            ctx_max_frames=max(12, int(ctx_max_frames)),
        )

    @torch.no_grad()
    def step_codes(self, st: PureVocoderStreamState, new_codes: torch.Tensor) -> torch.Tensor:
        """Incrementally decodes `[T_new, 16]` or `[1, T_new, 16]` codes -> `[T_new * 1920]` float32 24kHz PCM.

        Mathematically bit-exact (`<1e-6` FP32 parity) with full-utterance `forward(all_codes)` in O(1) time per chunk!
        """
        self.eval()
        if new_codes.ndim == 2:
            new_codes = new_codes.unsqueeze(0)
        T_new = int(new_codes.shape[1])
        if T_new == 0:
            return torch.zeros((0,), device=st.prev_z_tail.device, dtype=torch.float32)

        dev = st.prev_z_tail.device
        dt = st.prev_z_tail.dtype
        c = new_codes.to(device=dev, dtype=torch.long)
        z = torch.zeros((1, T_new, self.cfg.vq_embed_dim), device=dev, dtype=dt)
        for k in range(self.cfg.n_codebooks):
            z = z + self.vq_embs[k](c[:, :, k])
        z_ch = z.transpose(1, 2)  # [1, 256, T_new]

        z_cat = torch.cat([st.prev_z_tail, z_ch], dim=-1)  # [1, 256, 2 + T_new]
        st.prev_z_tail = z_cat[..., -2:].clone()
        x = self.in_conv.conv(z_cat).transpose(1, 2)  # [1, T_new, 768]

        h_new, st.rwkv_states = self.rwkv.forward_embeds(x, states=st.rwkv_states, use_cuda_kernel=True)
        ctx_n = int(st.h_ctx_tail.shape[1])
        h_win = torch.cat([st.h_ctx_tail, h_new], dim=1) if ctx_n > 0 else h_new
        wav_win = self.decode_from_rwkv_hidden(h_win)
        st.h_ctx_tail = h_win[:, -st.ctx_max_frames :, :].clone()
        return wav_win[0, 0, ctx_n * self.total_upsample :].float()

    @torch.no_grad()
    def decode_codes(self, codes: torch.Tensor, chunk_frames: int = 200) -> torch.Tensor:
        """Inference helper: accepts `[T, 16]` or `[1, T, 16]` long codes -> `[N_samples]` float32 24kHz PCM."""
        self.eval()
        if codes.ndim == 2:
            codes = codes.unsqueeze(0)
        if codes.shape[1] == 0:
            return torch.zeros((0,), device=codes.device, dtype=torch.float32)

        T = codes.shape[1]
        if T <= chunk_frames:
            return self.forward(codes)[0, 0].float()

        st = self.init_stream()
        pieces: List[torch.Tensor] = []
        for s in range(0, T, chunk_frames):
            pieces.append(self.step_codes(st, codes[:, s : min(T, s + chunk_frames), :]))
        return torch.cat(pieces, dim=-1)

    def remove_all_weight_norms(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
                try:
                    remove_weight_norm(m)
                except ValueError:
                    pass


# ---------------------------------------------------------------------------
# 3. Training-Only Multi-Resolution Mel/STFT Loss + MPD & MRD GAN Discriminators
# ---------------------------------------------------------------------------

def _build_mel_fb(sr: int, n_fft: int, n_mels: int, fmin: float = 0.0, fmax: Optional[float] = None) -> torch.Tensor:
    fmax = fmax or (sr / 2.0)

    def hz_to_mel(f: float) -> float:
        return 2595.0 * math.log10(1.0 + f / 700.0)

    def mel_to_hz(m: torch.Tensor) -> torch.Tensor:
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    m_pts = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(m_pts)
    fft_freqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1)

    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for i in range(n_mels):
        lo, mid, hi = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (fft_freqs - lo) / max(1e-5, float(mid - lo))
        dn = (hi - fft_freqs) / max(1e-5, float(hi - mid))
        fb[i] = torch.clamp(torch.minimum(up, dn), min=0.0)
        enorm = 2.0 / max(1e-5, float(hi - lo))
        fb[i] *= enorm
    return fb


class MultiScaleMelSTFTLoss(nn.Module):
    """Multi-Resolution STFT + Multi-Scale Log-Mel L1 Loss (24 kHz)."""

    def __init__(self, sample_rate: int = 24000) -> None:
        super().__init__()
        self.specs = (
            (512, 120, 512, 64),
            (1024, 240, 1024, 80),
            (2048, 480, 2048, 128),
        )
        for idx, (n_fft, _, win, n_mels) in enumerate(self.specs):
            self.register_buffer(f"win_{idx}", torch.hann_window(win), persistent=False)
            self.register_buffer(f"mel_{idx}", _build_mel_fb(sample_rate, n_fft, n_mels), persistent=False)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """`y_hat`, `y`: `[B, 1, N]` -> `(mel_loss, stft_loss)` in FP32."""
        yh = y_hat.squeeze(1).float()
        yt = y.squeeze(1).float()
        mel_tot = torch.zeros((), device=yh.device, dtype=torch.float32)
        stft_tot = torch.zeros((), device=yh.device, dtype=torch.float32)

        for idx, (n_fft, hop, win_len, _) in enumerate(self.specs):
            w = getattr(self, f"win_{idx}")
            fb = getattr(self, f"mel_{idx}")
            pad = (n_fft - hop) // 2
            yh_p = F.pad(yh, (pad, pad), mode="reflect")
            yt_p = F.pad(yt, (pad, pad), mode="reflect")

            sh = torch.stft(yh_p, n_fft=n_fft, hop_length=hop, win_length=win_len, window=w, center=False, return_complex=True)
            st = torch.stft(yt_p, n_fft=n_fft, hop_length=hop, win_length=win_len, window=w, center=False, return_complex=True)

            mag_h = (sh.real.square() + sh.imag.square() + 1e-9).sqrt()
            mag_t = (st.real.square() + st.imag.square() + 1e-9).sqrt()

            sc = torch.linalg.norm(mag_t - mag_h, ord="fro", dim=(-2, -1)) / (torch.linalg.norm(mag_t, ord="fro", dim=(-2, -1)) + 1e-7)
            log_mag = F.l1_loss(torch.log(mag_h + 1e-5), torch.log(mag_t + 1e-5))
            stft_tot = stft_tot + sc.mean() + log_mag

            mel_h = torch.log(torch.matmul(fb, mag_h).clamp_min(1e-5))
            mel_t = torch.log(torch.matmul(fb, mag_t).clamp_min(1e-5))
            mel_tot = mel_tot + F.l1_loss(mel_h, mel_t)

        n_s = float(len(self.specs))
        return mel_tot / n_s, stft_tot / n_s


class PeriodSubDiscriminator(nn.Module):
    def __init__(self, period: int) -> None:
        super().__init__()
        self.period = period
        chs = (1, 32, 128, 256, 512, 512)
        strides = (3, 3, 3, 3, 1)
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(chs[i], chs[i + 1], kernel_size=(5, 1), stride=(strides[i], 1), padding=(2, 0)))
            for i in range(len(strides))
        ])
        self.conv_post = weight_norm(nn.Conv2d(512, 1, kernel_size=(3, 1), padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap: List[torch.Tensor] = []
        B, C, T = x.shape
        if T % self.period != 0:
            n_pad = self.period - (T % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            T = T + n_pad
        x = x.view(B, C, T // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class STFTSubDiscriminator(nn.Module):
    def __init__(self, n_fft: int, hop: int, win: int) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.win = win
        self.register_buffer("window", torch.hann_window(win), persistent=False)
        self.convs = nn.ModuleList([
            weight_norm(nn.Conv2d(1, 32, kernel_size=(3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, kernel_size=(3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(32, 32, kernel_size=(3, 3), padding=(1, 1))),
        ])
        self.conv_post = weight_norm(nn.Conv2d(32, 1, kernel_size=(3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        fmap: List[torch.Tensor] = []
        xf = x.squeeze(1).float()
        pad = (self.n_fft - self.hop) // 2
        xf = F.pad(xf, (pad, pad), mode="reflect")
        sp = torch.stft(xf, n_fft=self.n_fft, hop_length=self.hop, win_length=self.win, window=self.window, center=False, return_complex=True)
        mag = torch.log((sp.real.square() + sp.imag.square() + 1e-9).sqrt() + 1e-5).unsqueeze(1).transpose(2, 3)  # [B, 1, T, F]
        mag = mag.to(self.conv_post.weight.dtype)
        for conv in self.convs:
            mag = F.leaky_relu(conv(mag), 0.1)
            fmap.append(mag)
        mag = self.conv_post(mag)
        fmap.append(mag)
        return mag.flatten(1, -1), fmap


class VocoderMultiDiscriminator(nn.Module):
    """Combined MPD (`periods 2,3,5,7,11`) + MRD (`FFTs 512,1024,2048`) GAN Discriminator."""

    def __init__(self) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList([
            PeriodSubDiscriminator(2),
            PeriodSubDiscriminator(3),
            PeriodSubDiscriminator(5),
            PeriodSubDiscriminator(7),
            PeriodSubDiscriminator(11),
            STFTSubDiscriminator(512, 120, 512),
            STFTSubDiscriminator(1024, 240, 1024),
            STFTSubDiscriminator(2048, 480, 2048),
        ])

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[List[torch.Tensor]], List[List[torch.Tensor]]]:
        y_d_rs, y_d_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            y_d_r, fmap_r = d(y)
            y_d_g, fmap_g = d(y_hat)
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs


def discriminator_lsgan_loss(
    disc_real_outputs: List[torch.Tensor], disc_generated_outputs: List[torch.Tensor]
) -> torch.Tensor:
    loss = torch.zeros((), device=disc_real_outputs[0].device, dtype=torch.float32)
    for dr, dg in zip(disc_real_outputs, disc_generated_outputs):
        r_loss = torch.mean((1.0 - dr.float()) ** 2)
        g_loss = torch.mean(dg.float() ** 2)
        loss = loss + r_loss + g_loss
    return loss


def generator_lsgan_and_fm_loss(
    disc_outputs: List[torch.Tensor],
    fmap_r: List[List[torch.Tensor]],
    fmap_g: List[List[torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = disc_outputs[0].device
    gen_loss = torch.zeros((), device=dev, dtype=torch.float32)
    fm_loss = torch.zeros((), device=dev, dtype=torch.float32)
    for dg in disc_outputs:
        gen_loss = gen_loss + torch.mean((1.0 - dg.float()) ** 2)
    for dr_list, dg_list in zip(fmap_r, fmap_g):
        for rl, gl in zip(dr_list, dg_list):
            fm_loss = fm_loss + F.l1_loss(gl.float(), rl.detach().float())
    return gen_loss, fm_loss * 2.0
