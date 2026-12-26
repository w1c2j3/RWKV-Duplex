#!/usr/bin/env python3
"""RTX 5070 Ti CUDA-Graph Latency, Parity & VRAM Benchmark for V3 RWKV-7 0.4B Foundation 12Hz Talker.

Captures BOTH:
  1. Single-frame RWKV-7 0.4B (24L, D=1024, O(1) state) + 6-layer Fixed-M_max Cached-KV Pinyin Cross-Attention
     (for B=1 no-CFG and B=2 shift-invariant log-prob CFG) with zero re-capture across sentence lengths.
  2. Full 15-step Pretrained 5-layer Qwen3-TTS CodePredictor (c1..c15 + e_sum + audio_in bridge)
     inside ONE static-KV CUDA Graph with refreshed Gumbel noise and zero host-device syncs!
Also measures BOTH pure per-frame decode latency AND full end-to-end 4-frame TTFA
(including G2P + PinyinEncoder + KV projection + 2-token RWKV prefill + 4 RVQ frames + 12Hz SpeechTokenizer decode)!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from g2p_zh import text_to_phoneme_ids
from model import RWKV7Backbone
from model_v3 import FoundationTalkerConfig, RWKV7FoundationTalker12Hz
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # q: [1, 16, T, 128], k: [1, 8, T, 128], cos/sin: [1, 1, T, 128]
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class StaticCodePredictorRunner(nn.Module):
    """Exact static-KV CUDA-Graphable 5-layer Qwen3-TTS CodePredictor (all 15 RVQ steps in 1 graph!)."""

    def __init__(self, talker: RWKV7FoundationTalker12Hz) -> None:
        super().__init__()
        self.talker = talker
        cp = talker.code_predictor
        self.cp = cp
        self.n_layers = len(cp.model.layers)
        self.n_q_heads = cp.config.num_attention_heads
        self.n_kv_heads = cp.config.num_key_value_heads
        self.head_dim = cp.config.head_dim
        self.n_rep = self.n_q_heads // self.n_kv_heads
        self.K = talker.cfg.n_codebooks  # 16

        device = next(cp.parameters()).device
        dtype = next(cp.parameters()).dtype
        pos = torch.arange(16, device=device).unsqueeze(0)
        dummy = torch.zeros(1, 16, cp.config.hidden_size, device=device, dtype=dtype)
        cos, sin = cp.model.rotary_emb(dummy, pos)  # [1, 16, 128]
        self.register_buffer("cos_all", cos.unsqueeze(1).contiguous(), persistent=False)  # [1, 1, 16, 128]
        self.register_buffer("sin_all", sin.unsqueeze(1).contiguous(), persistent=False)
        self.register_buffer("k_cache", torch.zeros(self.n_layers, 1, self.n_kv_heads, 16, self.head_dim, device=device, dtype=dtype), persistent=False)
        self.register_buffer("v_cache", torch.zeros(self.n_layers, 1, self.n_kv_heads, 16, self.head_dim, device=device, dtype=dtype), persistent=False)

    def _cp_step(self, x: torch.Tensor, start_pos: int, end_pos: int) -> torch.Tensor:
        # x: [1, S, D_cp] where S = end_pos - start_pos (S=2 for prefill [0:2], S=1 for steps 2..15)
        S = end_pos - start_pos
        cos = self.cos_all[:, :, start_pos:end_pos, :]
        sin = self.sin_all[:, :, start_pos:end_pos, :]
        is_causal = S > 1
        for li, layer in enumerate(self.cp.model.layers):
            residual = x
            h = layer.input_layernorm(x)
            attn = layer.self_attn
            q = attn.q_norm(attn.q_proj(h).view(1, S, self.n_q_heads, self.head_dim)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(h).view(1, S, self.n_kv_heads, self.head_dim)).transpose(1, 2)
            v = attn.v_proj(h).view(1, S, self.n_kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin)
            self.k_cache[li, :, :, start_pos:end_pos, :].copy_(k)
            self.v_cache[li, :, :, start_pos:end_pos, :].copy_(v)
            k_full = self.k_cache[li, :, :, :end_pos, :]
            v_full = self.v_cache[li, :, :, :end_pos, :]
            if self.n_rep > 1:
                k_full = k_full.repeat_interleave(self.n_rep, dim=1)
                v_full = v_full.repeat_interleave(self.n_rep, dim=1)
            attn_out = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=is_causal)
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, S, self.n_q_heads * self.head_dim)
            x = residual + attn.o_proj(attn_out)
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        return self.cp.model.norm(x)

    @torch.no_grad()
    def forward(self, h_cond: torch.Tensor, c0_idx: torch.Tensor, gumbel_noise: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs all 15 CodePredictor steps (c1..c15) + audio_in bridge with zero host-device syncs!"""
        cp_embs = self.cp.model.codec_embedding
        h_cp = self.talker._bridge_to_cp_embed(h_cond)
        e0 = self.talker.rvq0_emb(c0_idx)

        # Prefill [h_cp, e0] at positions [0, 1] -> predict c1
        prefill_in = self.cp.small_to_mtp_projection(torch.cat([h_cp, e0], dim=1))
        out = self._cp_step(prefill_in, 0, 2)
        l1 = self.cp.lm_head[0](out[:, -1, :])[0].float() + gumbel_noise[0]
        c_prev = l1.argmax().view(1, 1)
        codes = [c0_idx.view(1), c_prev.view(1)]
        e_sum = e0 + cp_embs[0](c_prev)

        # Decode c2..c15 at positions 2..15 (14 static unrolled steps)
        for k in range(2, self.K):
            ek_in = self.cp.small_to_mtp_projection(cp_embs[k - 2](c_prev))
            out = self._cp_step(ek_in, k, k + 1)
            lk = self.cp.lm_head[k - 1](out[:, -1, :])[0].float() + gumbel_noise[k - 1]
            c_cur = lk.argmax().view(1, 1)
            codes.append(c_cur.view(1))
            e_sum = e_sum + cp_embs[k - 1](c_cur)
            c_prev = c_cur

        codes_16 = torch.cat(codes, dim=0)
        x_next = self.talker.audio_in_proj(self.talker.audio_in_ln(e_sum)) * self.talker.audio_in_scale.to(e_sum.dtype)
        return codes_16, x_next


def _cfg_extrapolate_g0(
    talker: RWKV7FoundationTalker12Hz,
    h_out: torch.Tensor,
    use_cfg: bool,
    cfg_scale: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if use_cfg:
        l2 = talker.head_g0(h_out)[:, 0, :].float()
        lc, lu = l2[0], l2[1]
        lpc = F.log_softmax(lc, dim=-1)
        lpu = F.log_softmax(lu, dim=-1)
        logits_g0 = lpu + cfg_scale * (lpc - lpu)
        p_eos = lpc[talker.eos_id].exp().clamp(1e-7, 1.0 - 1e-6)
        lse_speech = torch.logsumexp(logits_g0[: talker.eos_id], dim=-1)
        logits_g0[talker.eos_id] = lse_speech + torch.log(p_eos / (1.0 - p_eos))
        return logits_g0, h_out[0:1]
    return talker.head_g0(h_out)[0, 0].float(), h_out


def bench_one_mode(
    talker: RWKV7FoundationTalker12Hz,
    cp_runner: StaticCodePredictorRunner,
    tok: Qwen3TTSTokenizer,
    sentence: str,
    use_cfg: bool,
    max_phonemes: int = 360,
    temp_g0: float = 0.65,
    temp_rest: float = 0.45,
    cfg_scale: float = 1.6,
    n_warmup: int = 10,
    n_iters: int = 60,
) -> dict:
    device = next(talker.parameters()).device
    dtype = torch.bfloat16
    B = 2 if use_cfg else 1
    M_max = int(max_phonemes)
    sample_xa = next(iter(talker.xattn_modules.values()))
    H_xa, Dh_xa = sample_xa.n_heads, sample_xa.head_dim

    # Fixed M_max static KV & padding mask buffers -> single CUDA Graph capture works across ALL sentence lengths <= M_max!
    static_pm = torch.ones(B, M_max, dtype=torch.bool, device=device)
    static_kvs: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {
        k: (
            torch.zeros(B, H_xa, M_max, Dh_xa, device=device, dtype=dtype),
            torch.zeros(B, H_xa, M_max, Dh_xa, device=device, dtype=dtype),
        )
        for k in talker.xattn_modules
    }
    uncond_mask = torch.tensor([False, True], dtype=torch.bool, device=device) if use_cfg else None
    ecapa_dummy = F.normalize(torch.randn(1, talker.backbone.n_embd, device=device, dtype=torch.float32), dim=-1).to(dtype)

    def run_sentence_prefill(text: str) -> Tuple[torch.Tensor, list]:
        ph_ids = text_to_phoneme_ids(text)[:M_max]
        M = len(ph_ids)
        ph_t = torch.tensor([ph_ids], dtype=torch.long, device=device)
        pm_1 = ph_t == 0
        mem = talker.pinyin_enc(ph_t, pm_1)
        static_pm.fill_(True)
        static_pm[:, :M] = pm_1.expand(B, -1)
        for key, mod in talker.xattn_modules.items():
            k_p, v_p = mod.project_kv(mem)  # [1, H_xa, M, Dh_xa]
            sk, sv = static_kvs[key]
            sk.zero_()
            sv.zero_()
            sk[:, :, :M, :].copy_(k_p.expand(B, -1, -1, -1))
            sv[:, :, :M, :].copy_(v_p.expand(B, -1, -1, -1))
        spk_e = talker.spk_proj(ecapa_dummy)
        prefix = torch.cat([spk_e.unsqueeze(1), talker.audio_bos_emb.to(dtype)], dim=1)
        if use_cfg:
            prefix = prefix.expand(2, -1, -1).contiguous()
        return talker.backbone.forward_embeds(
            prefix,
            states=None,
            use_hip=False,
            xattn_modules=talker.xattn_modules,
            mem_pad_mask=static_pm,
            cached_kvs=static_kvs,
            uncond_mask=uncond_mask,
        )

    h_init, states_init = run_sentence_prefill(sentence)

    # Measure Prefill latency (G2P + PinyinEncoder + KV projection into fixed M_max buffers + 2-token RWKV prefill)
    for _ in range(5):
        _ = run_sentence_prefill(sentence)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(25):
        h_init, states_init = run_sentence_prefill(sentence)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

    # 1. Measure SYMMETRIC EAGER full-frame step (RWKV-7 + 6L XAttn + head_g0/CFG + Gumbel c0 + 15-step CP + audio_in bridge)
    st_e = [(s[0].clone(), s[1].clone(), s[2].clone()) for s in states_init]
    x_e = torch.randn(B, 1, talker.backbone.n_embd, device=device, dtype=dtype) * 0.05
    e_exp_g0 = torch.ones(2049, device=device, dtype=torch.float32)

    def eager_full_frame_step() -> None:
        nonlocal x_e, st_e
        if temp_g0 > 1e-4:
            e_exp_g0.exponential_()
        h_e, st_e = talker.backbone.forward_embeds(
            x_e,
            states=st_e,
            use_hip=False,
            xattn_modules=talker.xattn_modules,
            mem_pad_mask=static_pm,
            cached_kvs=static_kvs,
            uncond_mask=uncond_mask,
        )
        lg0, h_cond_e = _cfg_extrapolate_g0(talker, h_e, use_cfg, cfg_scale)
        g_noise = (-temp_g0 * e_exp_g0[:2048].clamp_min(1e-12).log()) if temp_g0 > 1e-4 else 0.0
        c0_int = int((lg0[:2048] + g_noise).argmax().item())
        _, e_sum = talker._sample_code_predictor_frame(
            h_cond_e, c0_int, temp_rest=temp_rest, top_k_rest=0, top_p_rest=1.0
        )
        x_next = talker.audio_in_proj(talker.audio_in_ln(e_sum)) * talker.audio_in_scale.to(e_sum.dtype)
        x_e = x_next.expand(2, -1, -1).contiguous() if use_cfg else x_next

    for _ in range(5):
        eager_full_frame_step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(25):
        eager_full_frame_step()
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

    # 2. Capture FULL END-TO-END 1-FRAME CUDA GRAPH at fixed M_max:
    #    [s_x -> RWKV-7 24L + 6L XAttn(M_max) -> head_g0 (+ shift-invariant CFG) -> Gumbel c0 -> 5L 15-step CP -> audio_in -> s_x]
    s_x = torch.randn(B, 1, talker.backbone.n_embd, device=device, dtype=dtype) * 0.05
    s_states = [(s[0].clone(), s[1].clone(), s[2].clone()) for s in states_init]
    s_exp_g0 = torch.ones(2049, device=device, dtype=torch.float32)
    s_exp_cp = torch.ones(15, 2048, device=device, dtype=torch.float32)

    def refresh_gumbel_buffers() -> None:
        if temp_g0 > 1e-4:
            s_exp_g0.exponential_()
        if temp_rest > 1e-4:
            s_exp_cp.exponential_()

    def full_frame_step() -> Tuple[torch.Tensor, torch.Tensor]:
        h_out, new_states = talker.backbone.forward_embeds(
            s_x,
            states=s_states,
            use_hip=False,
            xattn_modules=talker.xattn_modules,
            mem_pad_mask=static_pm,
            cached_kvs=static_kvs,
            uncond_mask=uncond_mask,
        )
        for i in range(len(s_states)):
            s_states[i][0].copy_(new_states[i][0])
            s_states[i][1].copy_(new_states[i][1])
            s_states[i][2].copy_(new_states[i][2])
        logits_g0, h_cond = _cfg_extrapolate_g0(talker, h_out, use_cfg, cfg_scale)
        g_g0 = (-temp_g0 * s_exp_g0[:2048].clamp_min(1e-12).log()) if temp_g0 > 1e-4 else torch.zeros_like(s_exp_g0[:2048])
        g_cp = (-temp_rest * s_exp_cp.clamp_min(1e-12).log()) if temp_rest > 1e-4 else torch.zeros_like(s_exp_cp)
        # Clamp c0 to [0, 2047] for continuous benchmark loop safety
        c0 = (logits_g0[:2048] + g_g0).argmax().view(1, 1)
        codes_16, x_next = cp_runner(h_cond, c0, g_cp)
        if use_cfg:
            s_x.copy_(x_next.expand(2, -1, -1))
        else:
            s_x.copy_(x_next)
        return codes_16, logits_g0

    # Warmup on side stream before CUDA Graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            refresh_gumbel_buffers()
            out_codes, out_lg0 = full_frame_step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_codes, out_lg0 = full_frame_step()
    torch.cuda.synchronize()

    for _ in range(n_warmup):
        refresh_gumbel_buffers()
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        refresh_gumbel_buffers()
        g.replay()
    torch.cuda.synchronize()
    cg_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    # 3. Verify zero-recapture replay across a DIFFERENT sentence length + measure FULL End-to-End 4-Frame TTFA!
    alt_sentence = "随时可以打断我！"
    _ = run_sentence_prefill(alt_sentence)
    refresh_gumbel_buffers()
    g.replay()

    chunk_buf = torch.empty((4, 16), dtype=torch.long, device=device)

    def run_full_e2e_4frame_ttfa(text: str) -> None:
        # Step A: G2P + PinyinEncoder + fixed-M_max KV projection + 2-token [SPK, AUDIO_BOS] RWKV prefill
        h_pre, st_pre = run_sentence_prefill(text)
        for i in range(len(s_states)):
            s_states[i][0].copy_(st_pre[i][0])
            s_states[i][1].copy_(st_pre[i][1])
            s_states[i][2].copy_(st_pre[i][2])
        # Frame 0 predicted directly from prefill h_pre[:, -1:, :]
        refresh_gumbel_buffers()
        lg0_0, h_cond_0 = _cfg_extrapolate_g0(talker, h_pre[:, -1:, :], use_cfg, cfg_scale)
        g_g0_0 = (-temp_g0 * s_exp_g0[:2048].clamp_min(1e-12).log()) if temp_g0 > 1e-4 else 0.0
        c0_0 = (lg0_0[:2048] + g_g0_0).argmax().view(1, 1)
        g_cp_0 = (-temp_rest * s_exp_cp.clamp_min(1e-12).log()) if temp_rest > 1e-4 else torch.zeros_like(s_exp_cp)
        codes0, x_next0 = cp_runner(h_cond_0, c0_0, g_cp_0)
        chunk_buf[0].copy_(codes0)
        s_x.copy_(x_next0.expand(2, -1, -1) if use_cfg else x_next0)
        # Frames 1, 2, 3 via replayed CUDA Graph (zero recapture!)
        for fi in range(1, 4):
            refresh_gumbel_buffers()
            g.replay()
            chunk_buf[fi].copy_(out_codes)
        # Step C: 12Hz SpeechTokenizer 4-frame waveform decode (320 ms audio chunk)
        _ = tok.decode([{"audio_codes": chunk_buf}])

    for _ in range(3):
        run_full_e2e_4frame_ttfa(sentence)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_ttfa = 20
    for it in range(n_ttfa):
        run_full_e2e_4frame_ttfa(sentence if (it % 2 == 0) else alt_sentence)
    torch.cuda.synchronize()
    e2e_ttfa_ms = (time.perf_counter() - t0) * 1000.0 / n_ttfa

    return {
        "mode": "CFG (B=2)" if use_cfg else "No-CFG (B=1)",
        "prefill_ms": round(prefill_ms, 2),
        "eager_ms_per_frame": round(eager_ms, 2),
        "cudagraph_ms_per_frame": round(cg_ms, 2),
        "speedup": round(eager_ms / cg_ms, 2),
        "rtf_cudagraph": round(cg_ms / 80.0, 4),
        "e2e_4f_ttfa_ms": round(e2e_ttfa_ms, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default=str(ROOT / "models"), help="Directory containing RWKV-7 & Qwen3-TTS models")
    ap.add_argument("--qwen-dir", default="", help="Override Qwen3-TTS directory")
    ap.add_argument("--backbone-pth", default="", help="Override RWKV-7 0.4B .pth path")
    ap.add_argument("--ckpt", default="", help="Optional V3 .pt checkpoint to load")
    ap.add_argument("--max-phonemes", type=int, default=360, help="Fixed padded phoneme capacity M_max for CUDA Graph")
    ap.add_argument("--temp-g0", type=float, default=0.65)
    ap.add_argument("--temp-rest", type=float, default=0.45)
    ap.add_argument("--cfg-scale", type=float, default=1.6)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=60)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    models_dir = Path(args.models_dir)
    qwen_dir = args.qwen_dir or str(models_dir / "Qwen3-TTS-12Hz-0.6B-Anime8/best")
    if not Path(qwen_dir).is_dir() and (models_dir / "Qwen3-TTS-12Hz-0.6B-Base").is_dir():
        qwen_dir = str(models_dir / "Qwen3-TTS-12Hz-0.6B-Base")
    bb_pth = args.backbone_pth or str(models_dir / "rwkv7-g1d-0.4b-20260210-ctx8192.pth")

    print(f"[GPU] {torch.cuda.get_device_name(0)} | max_phonemes={args.max_phonemes}", flush=True)
    bb = RWKV7Backbone.from_pretrained_pth(bb_pth, with_lm_head=False)
    if args.ckpt and Path(args.ckpt).is_file():
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        raw_cfg = dict(ck["cfg"])
        if isinstance(raw_cfg.get("xattn_layers"), list):
            raw_cfg["xattn_layers"] = tuple(raw_cfg["xattn_layers"])
        raw_cfg["qwen_dir"] = qwen_dir
        cfg = FoundationTalkerConfig(**raw_cfg)
        talker = RWKV7FoundationTalker12Hz(bb, cfg, qwen_dir=qwen_dir, load_pretrained_cp=False)
        talker.load_state_dict(ck["model"], strict=True)
        print(f"[CKPT] Loaded V3 checkpoint from {args.ckpt}", flush=True)
    else:
        cfg = FoundationTalkerConfig(qwen_dir=qwen_dir)
        talker = RWKV7FoundationTalker12Hz(bb, cfg, qwen_dir=qwen_dir, load_pretrained_cp=True)
    # Prune unused 65K text vocab table for true deployment VRAM measurement
    talker.backbone.emb = nn.Identity()
    talker = talker.to(device=device, dtype=torch.bfloat16).eval()
    torch.cuda.synchronize()
    vram_talker_bf16 = torch.cuda.memory_allocated(device) / (1024 * 1024)
    n_params_pruned = sum(p.numel() for p in talker.parameters()) / 1e6

    cp_runner = StaticCodePredictorRunner(talker).to(device).eval()

    # 1. Verify exact parity between StaticCodePredictorRunner and Eager HF CodePredictor!
    torch.manual_seed(0)
    h_test = torch.randn(1, 1, talker.backbone.n_embd, device=device, dtype=torch.bfloat16) * 0.5
    eager_codes, eager_esum = talker._sample_code_predictor_frame(h_test, c0=123, temp_rest=0.0)
    static_codes, static_x = cp_runner(h_test, torch.tensor([[123]], device=device), torch.zeros(15, 2048, device=device))
    eager_x = talker.audio_in_proj(talker.audio_in_ln(eager_esum)) * talker.audio_in_scale.to(eager_esum.dtype)
    exact_match = (eager_codes == static_codes.tolist())
    max_x_diff = float((eager_x.float() - static_x.float()).abs().max().item())
    print(f"[PARITY] Static-KV CodePredictor vs HF DynamicCache: exact_16_codes_match={exact_match} | max_x_diff={max_x_diff:.6f}", flush=True)
    if not exact_match:
        print(f"  eager ={eager_codes}\n  static={static_codes.tolist()}", flush=True)

    # 2. Load 12Hz Qwen3TTSTokenizer & benchmark standalone 4-frame chunk decode (320ms audio) + VRAM
    mem_before_tok = torch.cuda.memory_allocated(device)
    tok = Qwen3TTSTokenizer.from_pretrained(f"{qwen_dir}/speech_tokenizer", device_map="cuda:0")
    torch.cuda.synchronize()
    vram_st = (torch.cuda.memory_allocated(device) - mem_before_tok) / (1024 * 1024)
    dummy_4f = torch.randint(0, 2048, (4, 16), device=device, dtype=torch.long)
    for _ in range(5):
        _ = tok.decode([{"audio_codes": dummy_4f}])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        _ = tok.decode([{"audio_codes": dummy_4f}])
    torch.cuda.synchronize()
    dec4_ms = (time.perf_counter() - t0) * 1000.0 / 30.0

    # 3. Benchmark 1-frame decode & full End-to-End 4-frame TTFA (No-CFG & CFG, fixed M_max, zero recapture!)
    sentence = "你好，我是星穹列车上的三月七，今天也在全速推进新的语音大模型训练！"
    res_nocfg = bench_one_mode(
        talker, cp_runner, tok, sentence, use_cfg=False,
        max_phonemes=args.max_phonemes, temp_g0=args.temp_g0, temp_rest=args.temp_rest,
        cfg_scale=args.cfg_scale, n_warmup=args.warmup, n_iters=args.iters,
    )
    res_cfg = bench_one_mode(
        talker, cp_runner, tok, sentence, use_cfg=True,
        max_phonemes=args.max_phonemes, temp_g0=args.temp_g0, temp_rest=args.temp_rest,
        cfg_scale=args.cfg_scale, n_warmup=args.warmup, n_iters=args.iters,
    )

    decode_only_nocfg = 4.0 * res_nocfg["cudagraph_ms_per_frame"] + dec4_ms
    decode_only_cfg = 4.0 * res_cfg["cudagraph_ms_per_frame"] + dec4_ms

    print("\n================ V3 RTX 5070 Ti BENCHMARK SUMMARY ================", flush=True)
    print(f"Pruned V3 Talker Params: {n_params_pruned:.1f}M | BF16 VRAM: {vram_talker_bf16:.1f} MiB | 12Hz ST VRAM: {vram_st:.1f} MiB | Total BF16: {(vram_talker_bf16+vram_st)/1024:.2f} GiB", flush=True)
    print(
        f"No-CFG (B=1): Prefill={res_nocfg['prefill_ms']:.2f} ms | Eager={res_nocfg['eager_ms_per_frame']:.2f} ms/f -> "
        f"CUDA-Graph={res_nocfg['cudagraph_ms_per_frame']:.2f} ms/f ({res_nocfg['speedup']:.2f}x, RTF={res_nocfg['rtf_cudagraph']:.4f}) | "
        f"Decode-only 4f={decode_only_nocfg:.1f} ms | Full E2E 4-frame TTFA={res_nocfg['e2e_4f_ttfa_ms']:.1f} ms",
        flush=True,
    )
    print(
        f"CFG    (B=2): Prefill={res_cfg['prefill_ms']:.2f} ms | Eager={res_cfg['eager_ms_per_frame']:.2f} ms/f -> "
        f"CUDA-Graph={res_cfg['cudagraph_ms_per_frame']:.2f} ms/f ({res_cfg['speedup']:.2f}x, RTF={res_cfg['rtf_cudagraph']:.4f}) | "
        f"Decode-only 4f={decode_only_cfg:.1f} ms | Full E2E 4-frame TTFA={res_cfg['e2e_4f_ttfa_ms']:.1f} ms",
        flush=True,
    )
    print(f"12Hz SpeechTokenizer 4-frame decode: {dec4_ms:.2f} ms", flush=True)
    print("==================================================================", flush=True)


if __name__ == "__main__":
    main()
