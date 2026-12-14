"""Causal Sliding-Window SenseVoice-Small 12.5 Hz Semantic Encoder & RMS-Matched AudioAdapter.

Why SenseVoice-Small Encoder (~200M) instead of Mimi waveform latents:
  - Mimi (`512`-dim RVQ bottleneck) optimizes waveform reconstruction (room reverb, mic hiss, pitch),
    making a frozen LLM backbone struggle to extract Chinese/English phonemes without tens of thousands
    of hours.
  - SenseVoice-Small (`iic/SenseVoiceSmall`, ~200M SAN-M Conformer encoder, native `512`-dim output)
    is pre-trained on >400,000 hours of Mandarin, English, Cantonese, Japanese, Korean & noisy speech,
    giving linearly separable semantic + prosodic + emotion/laughter features even under heavy noise and
    Mandarin-English code-switching.

Strict Causality & 12.5 Hz (80ms) Alignment:
  - Full-utterance bidirectional encoding cheats during offline packing and fails in real-time 80ms streaming.
  - `CausalSenseVoice12p5HzExtractor` slices audio into causal sliding windows (e.g. `left_context_sec=2.4s`,
    `chunk_sec=0.08s`, ZERO future lookahead!) or causal chunk attention masks so frame `t` (`[0, (t+1)*80ms]`)
    ONLY depends on audio up to `(t+1)*80ms` — 100% identical between 4x4090 server packing and local C++
    real-time 80ms streaming inference!
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SENSEVOICE_SAMPLE_RATE = 16000
FRAME_SAMPLES_80MS = 1280  # 80ms @ 16kHz = 12.5 Hz
SENSEVOICE_EMBED_DIM = 512


class AudioAdapterMLP(nn.Module):
    """2-layer SiLU Audio Adapter (`512 -> H_adap -> C`) bit-identical to C++ `project_audio_features_gpu`.

    Exports directly to `duplex.audio_adapter.{w1, b1, w2, b2}` in `thinker_duplex_overlay.pth`:
      - `w1`: `[H_adap, F_in]`
      - `b1`: `[H_adap]`
      - `w2`: `[C, H_adap]`
      - `b2`: `[C]`
    """

    def __init__(
        self,
        feat_dim: int = SENSEVOICE_EMBED_DIM,
        hidden_dim: int = 2048,
        out_dim: int = 2560,
        target_emb_rms: float = 0.008,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.target_emb_rms = target_emb_rms

        self.w1 = nn.Parameter(torch.empty(hidden_dim, feat_dim, dtype=torch.float32))
        self.b1 = nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.empty(out_dim, hidden_dim, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(out_dim, dtype=torch.float32))
        self.reset_parameters(target_emb_rms=target_emb_rms)

    def reset_parameters(self, target_emb_rms: float = 0.008) -> None:
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        nn.init.zeros_(self.b1)
        # Scale `w2` so unit-RMS SenseVoice features immediately land at `emb.weight_raw` RMS (~0.007-0.010),
        # preventing `[1.0, 128.0]` fusion scalar imbalance at step 0!
        std_w2 = max(1e-5, target_emb_rms / math.sqrt(float(self.hidden_dim) * 0.25))
        nn.init.normal_(self.w2, mean=0.0, std=std_w2)
        nn.init.zeros_(self.b2)

    @torch.no_grad()
    def calibrate_output_rms_(self, sample_audio_feats: torch.Tensor, target_rms: float) -> float:
        """One-shot calibration on real SenseVoice features so `RMS(adapter(feat)) == RMS(emb_raw)`."""
        x = sample_audio_feats.detach().float().to(self.w1.device)
        if x.numel() == 0:
            return 1.0
        y = self.forward(x).float()
        cur_rms = y.pow(2).mean().sqrt().clamp(min=1e-6).item()
        scale = float(target_rms) / cur_rms
        self.w2.mul_(scale)
        self.b2.mul_(scale)
        return scale

    def forward(self, audio_feat: torch.Tensor) -> torch.Tensor:
        orig_dtype = audio_feat.dtype
        x = audio_feat.float()
        h = F.silu(F.linear(x, self.w1, self.b1))
        out = F.linear(h, self.w2, self.b2)
        return out.to(dtype=orig_dtype)

    @torch.no_grad()
    def export_overlay_tensors(self, dtype: torch.dtype = torch.float32) -> Dict[str, torch.Tensor]:
        return {
            "duplex.audio_adapter.w1": self.w1.detach().to(dtype=dtype).contiguous(),
            "duplex.audio_adapter.b1": self.b1.detach().to(dtype=dtype).contiguous(),
            "duplex.audio_adapter.w2": self.w2.detach().to(dtype=dtype).contiguous(),
            "duplex.audio_adapter.b2": self.b2.detach().to(dtype=dtype).contiguous(),
        }


def align_lfr60ms_to_12p5hz_causal(
    enc_60ms: torch.Tensor,
    target_num_80ms_frames: int,
) -> torch.Tensor:
    """Causally resamples SenseVoice 60ms LFR frames `[B, T_60ms, 512]` -> 80ms (12.5 Hz) `[B, T_80ms, 512]`.

    At 80ms step `t` (covering audio end time `(t + 1) * 80ms`), the latest completed 60ms LFR center
    is at index `pos = ((t + 1) * 80.0 / 60.0) - 1.0`, clamped strictly to available causal LFR frames
    so zero future frames ever leak backward.
    """
    B, T_lfr, D = enc_60ms.shape
    if T_lfr == 0 or target_num_80ms_frames <= 0:
        return torch.zeros(B, max(0, target_num_80ms_frames), D, device=enc_60ms.device, dtype=enc_60ms.dtype)
    if T_lfr == 1:
        return enc_60ms.expand(B, target_num_80ms_frames, D).contiguous()

    t_idx = torch.arange(target_num_80ms_frames, device=enc_60ms.device, dtype=torch.float32)
    pos = (((t_idx + 1.0) * (80.0 / 60.0)) - 1.0).clamp(min=0.0, max=float(T_lfr - 1))
    i0 = pos.floor().long().clamp(0, T_lfr - 1)
    i1 = (i0 + 1).clamp(0, T_lfr - 1)
    w1 = (pos - i0.float()).view(1, target_num_80ms_frames, 1).to(dtype=enc_60ms.dtype)

    f0 = enc_60ms[:, i0, :]
    f1 = enc_60ms[:, i1, :]
    return (f0 * (1.0 - w1) + f1 * w1).contiguous()


def _load_minimal_safetensors(st_file: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    """Zero-dependency Safetensors loader supporting F16 & F32 directly onto `device`."""
    import json
    import struct

    dt_map = {"F16": (torch.float16, 2), "F32": (torch.float32, 4)}
    out: Dict[str, torch.Tensor] = {}
    raw_bytes = st_file.read_bytes()
    (hdr_len,) = struct.unpack_from("<Q", raw_bytes, 0)
    hdr = json.loads(raw_bytes[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    mv = memoryview(raw_bytes)
    for name, spec in hdr.items():
        if name == "__metadata__":
            continue
        tdt, _ = dt_map[spec["dtype"]]
        s, e = int(spec["data_offsets"][0]), int(spec["data_offsets"][1])
        t = torch.frombuffer(bytearray(mv[base + s : base + e]), dtype=tdt).reshape(spec["shape"])
        out[name] = t.to(device=device)
    return out


class _NativeSafetensorsSenseVoiceGPU(nn.Module):
    """Bit-exact PyTorch GPU counterpart of `cpp/src/sensevoice_encoder.cu` (`SenseVoicePerceptionEncoder`)."""

    def __init__(self, st_file: Path, device: torch.device, normalize_features: bool = True) -> None:
        super().__init__()
        self.device = device
        self.normalize_features = normalize_features
        sd = _load_minimal_safetensors(st_file, device=device)

        meta = sd["frontend.meta"].float().cpu().tolist()
        self.xscale = float(meta[0]) if len(meta) >= 1 else math.sqrt(512.0)
        self.left_ctx_lfr = max(4, min(58, int(round(meta[1])))) if len(meta) >= 2 else 40
        self.num_enc = int(round(meta[3])) if len(meta) >= 4 else 49
        self.num_tp = int(round(meta[4])) if len(meta) >= 5 else 20

        self.query_prefix = sd["frontend.query_prefix"].float()  # [4, 560]
        self.sinusoidal_pe = sd["frontend.sinusoidal_pe"].float()  # [max_pe, 560]
        self.mel_banks = sd["frontend.mel_banks"].float()  # [80, 257]
        self.povey_window = sd["frontend.window"].float()  # [400]
        self.cmvn_neg_mean = sd["frontend.cmvn_neg_mean"].float()  # [560]
        self.cmvn_inv_std = sd["frontend.cmvn_inv_std"].float()  # [560]

        def _pack_block(prefix: str) -> dict:
            return {
                "n1_w": sd[f"{prefix}norm1.weight"].to(torch.bfloat16),
                "n1_b": sd[f"{prefix}norm1.bias"].to(torch.bfloat16),
                "qkv_w": sd[f"{prefix}self_attn.linear_q_k_v.weight"].to(torch.bfloat16),
                "qkv_b": sd[f"{prefix}self_attn.linear_q_k_v.bias"].to(torch.bfloat16),
                # Depthwise conv1d weight: [512, 1, 11]
                "fsmn_w": sd[f"{prefix}self_attn.fsmn_block.weight"].to(torch.bfloat16).reshape(512, 1, 11),
                "out_w": sd[f"{prefix}self_attn.linear_out.weight"].to(torch.bfloat16),
                "out_b": sd[f"{prefix}self_attn.linear_out.bias"].to(torch.bfloat16),
                "n2_w": sd[f"{prefix}norm2.weight"].to(torch.bfloat16),
                "n2_b": sd[f"{prefix}norm2.bias"].to(torch.bfloat16),
                "ffn_w1": sd[f"{prefix}feed_forward.w_1.weight"].to(torch.bfloat16),
                "ffn_b1": sd[f"{prefix}feed_forward.w_1.bias"].to(torch.bfloat16),
                "ffn_w2": sd[f"{prefix}feed_forward.w_2.weight"].to(torch.bfloat16),
                "ffn_b2": sd[f"{prefix}feed_forward.bias" if f"{prefix}feed_forward.bias" in sd else f"{prefix}feed_forward.w_2.bias"].to(torch.bfloat16),
            }

        self.enc0 = _pack_block("encoder.encoders0.0.")
        self.encoders = [_pack_block(f"encoder.encoders.{i}.") for i in range(self.num_enc)]
        self.after_norm_w = sd["encoder.after_norm.weight"].to(torch.bfloat16)
        self.after_norm_b = sd["encoder.after_norm.bias"].to(torch.bfloat16)
        self.tp_encoders = [_pack_block(f"encoder.tp_encoders.{i}.") for i in range(self.num_tp)]
        self.tp_norm_w = sd["encoder.tp_norm.weight"].to(torch.bfloat16)
        self.tp_norm_b = sd["encoder.tp_norm.bias"].to(torch.bfloat16)

    @staticmethod
    def _run_block_batch(x: torch.Tensor, blk: dict, has_residual: bool, valid_mask: Optional[torch.Tensor]) -> torch.Tensor:
        # x: [N, L, Din] fp16; valid_mask: [N, L] bool (True = valid token, False = right-pad)
        h = F.layer_norm(x, (x.shape[-1],), blk["n1_w"], blk["n1_b"], 1e-5)
        qkv = F.linear(h, blk["qkv_w"], blk["qkv_b"])
        q, k, v = qkv.chunk(3, dim=-1)  # [N, L, 512]
        if valid_mask is not None:
            v_masked = v * valid_mask.unsqueeze(-1).to(v.dtype)
        else:
            v_masked = v
        # FSMN depthwise conv1d (kernel=11, pad=5) + skip connection matching sv_fsmn_depthwise_kernel
        fsmn = v_masked + F.conv1d(v_masked.transpose(1, 2), blk["fsmn_w"], padding=5, groups=512).transpose(1, 2)

        N, L, _ = q.shape
        qh = q.view(N, L, 8, 64).transpose(1, 2)  # [N, 8, L, 64]
        kh = k.view(N, L, 8, 64).transpose(1, 2)
        vh = v.view(N, L, 8, 64).transpose(1, 2)
        attn_mask = valid_mask[:, None, None, :] if valid_mask is not None else None
        ctx = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask).transpose(1, 2).reshape(N, L, 512)

        y = F.linear(ctx, blk["out_w"], blk["out_b"]) + fsmn
        if has_residual:
            y = y + x
        h2 = F.layer_norm(y, (512,), blk["n2_w"], blk["n2_b"], 1e-5)
        ffn = F.linear(F.relu(F.linear(h2, blk["ffn_w1"], blk["ffn_b1"])), blk["ffn_w2"], blk["ffn_b2"])
        return y + ffn

    @torch.no_grad()
    def extract_single_16k(self, pcm_16k: torch.Tensor, T_80ms: int) -> torch.Tensor:
        """Exact C++ `SenseVoicePerceptionEncoder::step()` trajectory over `T_80ms` 80ms frames on GPU."""
        if T_80ms <= 0:
            return torch.zeros(0, 512, device=self.device, dtype=torch.float16)
        needed = T_80ms * 1280
        if pcm_16k.numel() < needed:
            pcm_scaled = F.pad(pcm_16k[:needed], (0, needed - pcm_16k.numel())) * 32768.0
        else:
            pcm_scaled = pcm_16k[:needed] * 32768.0

        # Exact C++ streaming Mel extraction (25ms=400 window, 10ms=160 shift, cross-frame prev_sample!)
        frames_raw = pcm_scaled.unfold(0, 400, 160)  # [M, 400]
        means = frames_raw.mean(dim=-1, keepdim=True)
        centered = frames_raw - means
        # At frame m > 0, C++ `prev_sample = pcm_tail[pos_prev + 159] - mean_prev = centered[m - 1, 159]`!
        first_prev = torch.zeros((1, 1), device=self.device, dtype=torch.float32)
        if centered.shape[0] > 1:
            cross_prev = torch.cat([first_prev, centered[:-1, 159:160]], dim=0)
        else:
            cross_prev = first_prev
        prev_samples = torch.cat([cross_prev, centered[:, :-1]], dim=1)
        windowed = (centered - 0.97 * prev_samples) * self.povey_window
        power = torch.fft.rfft(windowed, n=512, dim=-1).abs().pow(2)  # [M, 257]
        mel = (power @ self.mel_banks.T).clamp(min=1.1920929e-7).log()  # [M, 80]

        # Left-pad 3 copies of first Mel frame (`LFR(m=7, n=6)`) + CMVN
        mel_padded = torch.cat([mel[:1].expand(3, 80), mel], dim=0)  # [M + 3, 80]
        lfr_all = mel_padded.unfold(0, 7, 6).permute(0, 2, 1).reshape(-1, 560)  # [T_lfr_tot, 560]
        lfr_all = (lfr_all + self.cmvn_neg_mean) * self.cmvn_inv_std

        # Exact causal LFR count available at each 80ms step `t in 0..T_80ms-1` in C++ `push_pcm_and_extract_lfr`
        t_idx = torch.arange(T_80ms, device=self.device)
        n_mel_at_t = ((t_idx + 1) * 1280 - 400) // 160 + 1
        n_lfr_at_t = ((n_mel_at_t + 3 - 7) // 6 + 1).clamp(min=1, max=lfr_all.shape[0])
        unique_n_lfr, inv_map = torch.unique_consecutive(n_lfr_at_t, return_inverse=True)

        max_keep = self.left_ctx_lfr + 2  # 42, matching C++ `max_keep = left_ctx_lfr + 2`
        U = int(unique_n_lfr.numel())
        max_seq = min(64, 4 + int(min(max_keep, int(unique_n_lfr.max().item()))))

        # Evaluate in mini-batches of 96 causal windows on GPU
        win_outs = []
        u_list = unique_n_lfr.tolist()
        for b0 in range(0, U, 96):
            sub_u = u_list[b0 : b0 + 96]
            B_w = len(sub_u)
            batch_in = torch.zeros((B_w, max_seq, 560), device=self.device, dtype=torch.bfloat16)
            valid_mask = torch.zeros((B_w, max_seq), device=self.device, dtype=torch.bool)
            last_indices = []
            for i, nl in enumerate(sub_u):
                st_i = max(0, nl - max_keep)
                win_lfr = lfr_all[st_i:nl]
                seq = torch.cat([self.query_prefix, win_lfr], dim=0)[:64]
                L_i = seq.shape[0]
                scaled = seq * self.xscale + self.sinusoidal_pe[:L_i]
                batch_in[i, :L_i] = scaled.to(torch.bfloat16)
                valid_mask[i, :L_i] = True
                # 4-LFR (240ms) sliding lookahead matching C++ `kStreamingLookaheadLfr = 4` so
                # SenseVoice's bidirectional SAN-M Conformer emits lexical words instead of right-edge `。`!
                last_indices.append(max(4, L_i - 1 - 4))

            x = self._run_block_batch(batch_in, self.enc0, has_residual=False, valid_mask=valid_mask)
            for blk in self.encoders:
                x = self._run_block_batch(x, blk, has_residual=True, valid_mask=valid_mask)
            x = F.layer_norm(x, (512,), self.after_norm_w, self.after_norm_b, 1e-5)
            for blk in self.tp_encoders:
                x = self._run_block_batch(x, blk, has_residual=True, valid_mask=valid_mask)
            x = F.layer_norm(x, (512,), self.tp_norm_w, self.tp_norm_b, 1e-5)

            idx_t = torch.tensor(last_indices, device=self.device, dtype=torch.long)
            latest = x[torch.arange(B_w, device=self.device), idx_t]  # [B_w, 512]
            if self.normalize_features:
                latest = F.layer_norm(latest.float(), (512,), eps=1e-5).to(torch.float16)
            else:
                latest = latest.to(torch.float16)
            win_outs.append(latest)

        all_unique_feats = torch.cat(win_outs, dim=0)  # [U, 512]
        return all_unique_feats[inv_map].contiguous()  # [T_80ms, 512]


class CausalSenseVoice12p5HzExtractor(nn.Module):
    """Frozen SenseVoice-Small (~200M) Causal Chunk-Streaming 12.5 Hz (80ms) Feature Extractor.

    On 4x RTX 4090 server:
      Loads `iic/SenseVoiceSmall` via `funasr.AutoModel(model=model_id, trust_remote_code=True, disable_update=True)`,
      extracts LFR(m=7, n=6) + CMVN frontend features, and runs the SAN-M Conformer encoder with a
      **causal chunk attention mask** (`chunk_lfr_frames=4` = 240ms or `chunk_lfr_frames=2` = 120ms,
      attending only to current chunk + `left_ctx_lfr_frames=40` = 2.4s past history, ZERO future chunks!).
      Finally aligns to exact 80ms (`12.5 Hz`) `[B, T_80ms, 512]` FP16/BF16 semantic vectors and applies
      parameter-free LayerNorm (`elementwise_affine=False`) so feature scale is invariant across mics.
    """

    def __init__(
        self,
        model_id_or_dir: str = "iic/SenseVoiceSmall",
        device: str | torch.device = "cuda",
        chunk_lfr_frames: int = 2,  # 2 * 60ms = 120ms causal block (~1.5 duplex frames, 0 future block leak)
        left_ctx_lfr_frames: int = 40,  # 40 * 60ms = 2.4s causal acoustic context (matches C++ sliding window!)
        normalize_features: bool = True,
    ) -> None:
        super().__init__()
        self.model_id_or_dir = model_id_or_dir
        self.target_device = torch.device(device)
        self.chunk_lfr_frames = max(1, int(chunk_lfr_frames))
        self.left_ctx_lfr_frames = max(4, int(left_ctx_lfr_frames))
        self.normalize_features = normalize_features
        self._native_st: Optional[_NativeSafetensorsSenseVoiceGPU] = None

        cand_p = Path(model_id_or_dir)
        st_cand = (
            cand_p
            if (cand_p.is_file() and cand_p.suffix == ".safetensors")
            else (cand_p / "sensevoice_encoder_512.safetensors")
        )
        default_st = Path(__file__).resolve().parents[2] / "models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors"
        if st_cand.is_file():
            self._native_st = _NativeSafetensorsSenseVoiceGPU(st_cand, self.target_device, normalize_features)
            return
        if model_id_or_dir == "iic/SenseVoiceSmall" and default_st.is_file():
            self._native_st = _NativeSafetensorsSenseVoiceGPU(default_st, self.target_device, normalize_features)
            return

        from funasr import AutoModel

        auto = AutoModel(
            model=model_id_or_dir,
            trust_remote_code=True,
            disable_update=True,
            device=str(self.target_device),
        )
        self.frontend = auto.kwargs["frontend"]
        self.sv_model = auto.model.to(self.target_device).eval()
        for p in self.sv_model.parameters():
            p.requires_grad_(False)

    @staticmethod
    def build_causal_chunk_mask(
        seq_len: int,
        chunk_size: int,
        left_ctx: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Builds `[1, seq_len, seq_len]` boolean/float mask where query `i` only sees keys in `[i_start, i_end]`."""
        idx = torch.arange(seq_len, device=device)
        chunk_id = idx // chunk_size
        max_key = (chunk_id + 1) * chunk_size - 1  # causal chunk upper bound (no future chunks)
        min_key = (chunk_id * chunk_size - left_ctx).clamp(min=0)
        q_min = min_key.unsqueeze(1)
        q_max = max_key.unsqueeze(1)
        k_pos = idx.unsqueeze(0)
        allowed = (k_pos >= q_min) & (k_pos <= q_max)
        return allowed.unsqueeze(0)  # [1, L, L]

    @torch.no_grad()
    def extract_batch_16k(
        self,
        wavs_16k: torch.Tensor,  # [B, N_samples] float32 in [-1, 1]
        valid_samples: Optional[torch.Tensor] = None,  # [B]
    ) -> torch.Tensor:
        """Extracts `[B, T_80ms, 512]` FP16 causal 12.5 Hz SenseVoice semantic features on GPU."""
        B, N_samples = wavs_16k.shape
        T_80ms = N_samples // FRAME_SAMPLES_80MS
        if T_80ms <= 0:
            return torch.zeros(B, 0, SENSEVOICE_EMBED_DIM, device=self.target_device, dtype=torch.float16)

        if valid_samples is None:
            valid_samples = torch.full((B,), N_samples, dtype=torch.long, device=wavs_16k.device)

        if self._native_st is not None:
            out_batch = torch.zeros((B, T_80ms, SENSEVOICE_EMBED_DIM), device=self.target_device, dtype=torch.float16)
            wavs_dev = wavs_16k.to(device=self.target_device, dtype=torch.float32)
            for bi in range(B):
                v_samp = min(N_samples, max(1280, int(valid_samples[bi].item())))
                t_bi = min(T_80ms, max(1, v_samp // FRAME_SAMPLES_80MS))
                out_batch[bi, :t_bi] = self._native_st.extract_single_16k(wavs_dev[bi, :v_samp], t_bi)
            return out_batch

        # 1. FunASR Kaldi fbank + LFR(7, 6) + CMVN frontend (`WavFrontend.forward(input, input_lengths)`)
        speech, speech_lengths = self.frontend(wavs_16k.detach().float().cpu(), valid_samples.detach().cpu())
        speech = speech.to(self.target_device, dtype=torch.float32)
        speech_lengths = speech_lengths.to(self.target_device)

        # Prepend 4-token SenseVoice query prefix (`language=auto(0), emo_norm, event_norm, itn`)
        # exactly as SenseVoiceEncoder expects, then strip those 4 prefix tokens after encoding!
        encoder = self.sv_model.encoder
        B_cur, T_lfr, _ = speech.shape

        # Embed query tokens [0 (auto lang), 1, 2, 14 (with_itn)] if SenseVoice embed table exists
        if hasattr(self.sv_model, "embed"):
            lid = torch.zeros((B_cur, 1), dtype=torch.long, device=self.target_device)
            emo_event = torch.tensor([[1, 2]], dtype=torch.long, device=self.target_device).repeat(B_cur, 1)
            itn = torch.full((B_cur, 1), 14, dtype=torch.long, device=self.target_device)
            input_query = torch.cat(
                [self.sv_model.embed(lid), self.sv_model.embed(emo_event), self.sv_model.embed(itn)],
                dim=1,
            )
            speech_in = torch.cat([input_query, speech], dim=1)
            lengths_in = speech_lengths + 4
            prefix_len = 4
        else:
            speech_in = speech
            lengths_in = speech_lengths
            prefix_len = 0

        # 2. Run SenseVoice SAN-M Conformer encoder in sliding causal windows matching C++ online window
        #    so every 80ms frame sees at most `left_ctx_lfr_frames` of past audio and ZERO future chunks!
        win_stride = self.chunk_lfr_frames
        enc_chunks = []
        total_acoustic_lfr = speech_in.shape[1] - prefix_len
        prefix_feats = speech_in[:, :prefix_len, :]

        for start in range(0, total_acoustic_lfr, win_stride):
            end = min(total_acoustic_lfr, start + win_stride)
            ctx_start = max(0, start - self.left_ctx_lfr_frames)
            win_acoustic = speech_in[:, prefix_len + ctx_start : prefix_len + end, :]
            win_in = torch.cat([prefix_feats, win_acoustic], dim=1) if prefix_len > 0 else win_acoustic
            win_len = torch.full(
                (B_cur,),
                win_in.shape[1],
                dtype=lengths_in.dtype,
                device=self.target_device,
            )
            enc_out, _ = encoder(win_in, win_len)
            keep_count = end - start
            enc_chunks.append(enc_out[:, -keep_count:, :])

        acoustic_enc = torch.cat(enc_chunks, dim=1) if enc_chunks else speech.new_zeros(B_cur, 0, SENSEVOICE_EMBED_DIM)
        feats_12p5hz = align_lfr60ms_to_12p5hz_causal(acoustic_enc, T_80ms)

        if self.normalize_features:
            feats_12p5hz = F.layer_norm(feats_12p5hz.float(), (SENSEVOICE_EMBED_DIM,), eps=1e-5)

        return feats_12p5hz.to(dtype=torch.float16).contiguous()


class ExportableSenseVoiceEncoderONNX(nn.Module):
    """ONNX-exportable wrapper around SenseVoice-Small SAN-M Encoder (`lfr_feats [1, T_lfr, 560] -> [1, T_lfr, 512]`).

    Exported once on the 4x4090 server (or locally from `iic/SenseVoiceSmall`) to
    `models/sensevoice_enc_12p5hz/sensevoice_encoder.onnx` + `cmvn.json`, allowing C++
    `SenseVoicePerceptionEncoder` to run pure C++/CUDA ONNX Runtime 80ms streaming inference
    with zero Python dependency!
    """

    def __init__(self, sv_model: nn.Module) -> None:
        super().__init__()
        self.sv_model = sv_model

    def forward(self, lfr_cmvn_feats: torch.Tensor, feat_lengths: torch.Tensor) -> torch.Tensor:
        B = lfr_cmvn_feats.shape[0]
        device = lfr_cmvn_feats.device
        if hasattr(self.sv_model, "embed"):
            prefix_ids = torch.tensor([[0, 1, 2, 14]], dtype=torch.long, device=device).repeat(B, 1)
            prefix = self.sv_model.embed(prefix_ids)
            x = torch.cat([prefix, lfr_cmvn_feats], dim=1)
            lengths = feat_lengths + 4
            enc_out, _ = self.sv_model.encoder(x, lengths)
            enc_out = enc_out[:, 4:, :]
        else:
            enc_out, _ = self.sv_model.encoder(lfr_cmvn_feats, feat_lengths)
        return F.layer_norm(enc_out.float(), (SENSEVOICE_EMBED_DIM,), eps=1e-5)


@torch.no_grad()
def export_sensevoice_encoder_onnx(
    out_dir: str | Path,
    model_id_or_dir: str = "iic/SenseVoiceSmall",
) -> Tuple[Path, Path]:
    """Exports SenseVoice-Small encoder (`560-dim LFR+CMVN -> 512-dim normalized semantic latents`) + CMVN JSON."""
    import json

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    extractor = CausalSenseVoice12p5HzExtractor(model_id_or_dir=model_id_or_dir, device="cpu")
    wrapper = ExportableSenseVoiceEncoderONNX(extractor.sv_model.cpu().eval())

    dummy_feats = torch.randn(1, 42, 560, dtype=torch.float32)
    dummy_lens = torch.tensor([42], dtype=torch.int32)
    onnx_file = out_path / "sensevoice_encoder_512.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_feats, dummy_lens),
        str(onnx_file),
        input_names=["lfr_feats", "feat_lengths"],
        output_names=["semantic_512"],
        dynamic_axes={
            "lfr_feats": {0: "batch", 1: "T_lfr"},
            "feat_lengths": {0: "batch"},
            "semantic_512": {0: "batch", 1: "T_lfr"},
        },
        opset_version=17,
    )

    # Save exact frontend LFR + CMVN stats so C++ frontend computes identical 560-dim inputs!
    cmvn_shift = []
    cmvn_scale = []
    if hasattr(extractor.frontend, "cmvn") and extractor.frontend.cmvn is not None:
        cmvn = extractor.frontend.cmvn
        if hasattr(cmvn, "means"):
            cmvn_shift = cmvn.means.reshape(-1).tolist()
        if hasattr(cmvn, "vars"):
            cmvn_scale = cmvn.vars.reshape(-1).tolist()

    meta_file = out_path / "frontend_cmvn.json"
    meta_file.write_text(
        json.dumps(
            {
                "sample_rate": SENSEVOICE_SAMPLE_RATE,
                "n_mels": 80,
                "frame_length_ms": 25.0,
                "frame_shift_ms": 10.0,
                "lfr_m": 7,
                "lfr_n": 6,
                "left_ctx_lfr_frames": extractor.left_ctx_lfr_frames,
                "chunk_lfr_frames": extractor.chunk_lfr_frames,
                "embed_dim": SENSEVOICE_EMBED_DIM,
                "cmvn_neg_mean": cmvn_shift,
                "cmvn_inv_std": cmvn_scale,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return onnx_file, meta_file


def _write_minimal_safetensors(tensors: Dict[str, torch.Tensor], out_file: Path) -> Path:
    """Zero-dependency Safetensors serializer supporting FP16 & FP32 contiguous tensors."""
    import json
    import struct

    dtype_map = {torch.float16: "F16", torch.float32: "F32"}
    header: Dict[str, dict] = {}
    blobs = []
    offset = 0
    for name, t in tensors.items():
        if t.dtype not in dtype_map:
            t = t.to(torch.float32)
        tc = t.detach().cpu().contiguous()
        raw = tc.numpy().tobytes(order="C")
        end = offset + len(raw)
        header[name] = {
            "dtype": dtype_map[tc.dtype],
            "shape": list(tc.shape),
            "data_offsets": [offset, end],
        }
        blobs.append(raw)
        offset = end

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)
    return out_file


@torch.no_grad()
def export_sensevoice_encoder_safetensors(
    out_dir: str | Path,
    model_id_or_dir: str = "iic/SenseVoiceSmall",
    max_pe_len: int = 512,
) -> Path:
    """Exports SenseVoice-Small SAN-M Encoder + pre-baked frontend/PE tables to Safetensors for C++ CUDA.

    Includes `query_prefix [4, 560]`, `sinusoidal_pe [max_pe_len, 560]`, `cmvn_neg_mean [560]`,
    `cmvn_inv_std [560]`, and all 70 SAN-M Conformer layers (`encoders0.0`, `encoders.0..48`,
    `after_norm`, `tp_encoders.0..19`, `tp_norm`) in FP16/FP32 so `cpp/src/sensevoice_encoder.cu`
    executes 100% bit-exact 12.5 Hz streaming inference on GPU with zero ONNX/Python runtime!
    """
    import torchaudio

    out_path = Path(out_dir)
    extractor = CausalSenseVoice12p5HzExtractor(model_id_or_dir=model_id_or_dir, device="cpu")
    sv = extractor.sv_model.cpu().eval()
    enc = sv.encoder

    sd: Dict[str, torch.Tensor] = {}
    # 1. Pre-baked 4-token query prefix [4, 560] (auto lang, emo_norm, event_norm, with_itn)
    if hasattr(sv, "embed"):
        q_ids = torch.tensor([0, 1, 2, 14], dtype=torch.long)
        sd["frontend.query_prefix"] = sv.embed(q_ids).float().contiguous()
    else:
        sd["frontend.query_prefix"] = torch.zeros(4, 560, dtype=torch.float32)

    # 2. Pre-baked SinusoidalPositionEncoder table [max_pe_len, 560] + input xscale
    dummy = torch.zeros(1, max_pe_len, 560, dtype=torch.float32)
    xscale = math.sqrt(float(enc.output_size()))
    if hasattr(enc, "embed") and enc.embed is not None:
        pe_applied = enc.embed(dummy)
        pe_table = pe_applied[0].float().contiguous()
    else:
        pe_table = torch.zeros(max_pe_len, 560, dtype=torch.float32)
    sd["frontend.sinusoidal_pe"] = pe_table
    sd["frontend.meta"] = torch.tensor(
        [
            float(xscale),
            float(extractor.left_ctx_lfr_frames),
            float(extractor.chunk_lfr_frames),
            float(len(enc.encoders)),
            float(len(enc.tp_encoders)),
        ],
        dtype=torch.float32,
    )

    # 3. Pre-baked 80-bin Kaldi Mel filterbank [80, 257] & Hamming window [400] & CMVN [560]
    mel_fb = torchaudio.compliance.kaldi.get_mel_banks(
        num_bins=80,
        window_length_padded=512,
        sample_freq=float(SENSEVOICE_SAMPLE_RATE),
        low_freq=20.0,
        high_freq=0.0,
        vtln_low=100.0,
        vtln_high=-500.0,
        vtln_warp_factor=1.0,
    )[0]  # [80, 256]
    mel_fb_257 = torch.zeros(80, 257, dtype=torch.float32)
    mel_fb_257[:, : mel_fb.shape[1]] = mel_fb
    sd["frontend.mel_banks"] = mel_fb_257.contiguous()

    n_win = 400
    idx = torch.arange(n_win, dtype=torch.float32)
    # Kaldi Povey window (`(0.5 - 0.5 * cos(2*pi*n/(N-1)))^0.85`)
    povey = torch.pow((0.5 - 0.5 * torch.cos(2.0 * math.pi * idx / float(n_win - 1))).clamp(min=0.0), 0.85)
    sd["frontend.window"] = povey.contiguous()

    cmvn_shift = torch.zeros(560, dtype=torch.float32)
    cmvn_scale = torch.ones(560, dtype=torch.float32)
    if hasattr(extractor.frontend, "cmvn") and extractor.frontend.cmvn is not None:
        cmvn = extractor.frontend.cmvn
        if isinstance(cmvn, torch.Tensor) and cmvn.shape == (2, 560):
            cmvn_shift = cmvn[0].detach().float().reshape(560)
            cmvn_scale = cmvn[1].detach().float().reshape(560)
        elif hasattr(cmvn, "means") and hasattr(cmvn, "vars"):
            cmvn_shift = torch.as_tensor(cmvn.means, dtype=torch.float32).reshape(560)
            cmvn_scale = torch.as_tensor(cmvn.vars, dtype=torch.float32).reshape(560)
    sd["frontend.cmvn_neg_mean"] = cmvn_shift.contiguous()
    sd["frontend.cmvn_inv_std"] = cmvn_scale.contiguous()

    # 4. All SAN-M Conformer weights (FP16 for GEMMs, FP32 for LayerNorms & FSMN depthwise conv)
    for k, v in enc.state_dict().items():
        if any(tag in k for tag in ("norm", "fsmn_block", "bias")):
            sd[f"encoder.{k}"] = v.float().contiguous()
        else:
            sd[f"encoder.{k}"] = v.to(torch.float16).contiguous()

    st_path = (
        out_path if str(out_path).endswith(".safetensors") else (out_path / "sensevoice_encoder_512.safetensors")
    )
    return _write_minimal_safetensors(sd, st_path)

