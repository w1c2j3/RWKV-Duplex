#!/usr/bin/env python3
"""RTX 5070 Ti CUDA-Graph Latency, Parity & VRAM Benchmark for V3 RWKV-7 0.4B Foundation 12Hz Talker.

Captures BOTH:
  1. Single-frame RWKV-7 0.4B (24L, D=1024, O(1) state) + 6-layer Cached-KV Pinyin Cross-Attention
     (for B=1 no-CFG and B=2 CFG).
  2. Full 15-step Pretrained 5-layer Qwen3-TTS CodePredictor (c1..c15 + e_sum + audio_in bridge)
     inside ONE static-KV CUDA Graph with zero host-device syncs!
Also measures 12Hz Qwen3TTSTokenizer 4-frame streaming chunk decode -> exact end-to-end TTFA!
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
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
        # x: [1, S, 1024] where S = end_pos - start_pos (S=2 for prefill [0:2], S=1 for steps 2..15)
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
        """Runs all 15 CodePredictor steps (c1..c15) + audio_in bridge with zero host-device syncs!

        Args:
            h_cond: [1, 1, 1024]
            c0_idx: [1, 1] long
            gumbel_noise: [15, 2048] float32 (zero tensor -> exact greedy argmax; Gumbel/temp -> stochastic sampling!)
        Returns:
            codes_16: [16] long
            x_next: [1, 1, 1024] bf16 (ready to feed straight into RWKV-7!)
        """
        cp_embs = self.cp.model.codec_embedding
        h_cp = self.talker.cp_in_ln(h_cond) + self.talker.cp_in_proj(h_cond)
        e0 = self.talker.rvq0_emb(c0_idx)

        # Prefill [h_cp, e0] at positions [0, 1] -> predict c1
        out = self._cp_step(torch.cat([h_cp, e0], dim=1), 0, 2)
        l1 = self.cp.lm_head[0](out[:, -1, :])[0].float() + gumbel_noise[0]
        c_prev = l1.argmax().view(1, 1)
        codes = [c0_idx.view(1), c_prev.view(1)]
        e_sum = e0 + cp_embs[0](c_prev)

        # Decode c2..c15 at positions 2..15 (14 static unrolled steps)
        for k in range(2, self.K):
            ek_in = cp_embs[k - 2](c_prev)
            out = self._cp_step(ek_in, k, k + 1)
            lk = self.cp.lm_head[k - 1](out[:, -1, :])[0].float() + gumbel_noise[k - 1]
            c_cur = lk.argmax().view(1, 1)
            codes.append(c_cur.view(1))
            e_sum = e_sum + cp_embs[k - 1](c_cur)
            c_prev = c_cur

        codes_16 = torch.cat(codes, dim=0)
        x_next = self.talker.audio_in_proj(self.talker.audio_in_ln(e_sum)) * self.talker.audio_in_scale.to(e_sum.dtype)
        return codes_16, x_next


def bench_one_mode(
    talker: RWKV7FoundationTalker12Hz,
    cp_runner: StaticCodePredictorRunner,
    ph_ids: List[int],
    use_cfg: bool,
    n_warmup: int = 10,
    n_iters: int = 60,
) -> dict:
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    B = 2 if use_cfg else 1
    ph_t = torch.tensor([ph_ids], dtype=torch.long, device=device)
    mem_pad_mask = ph_t == 0
    mem = talker.pinyin_enc(ph_t, mem_pad_mask)
    if use_cfg:
        mem_b = mem.expand(2, -1, -1).contiguous()
        pm_b = mem_pad_mask.expand(2, -1, -1) if False else mem_pad_mask.expand(2, -1).contiguous()
        cached_kvs = {k: mod.project_kv(mem_b) for k, mod in talker.xattn_modules.items()}
        uncond_mask = torch.tensor([False, True], dtype=torch.bool, device=device)
    else:
        pm_b = mem_pad_mask
        cached_kvs = {k: mod.project_kv(mem) for k, mod in talker.xattn_modules.items()}
        uncond_mask = None

    # Initialize RWKV-7 states via 2-token prefix
    prefix = torch.randn(B, 2, 1024, device=device, dtype=dtype) * 0.05
    h_init, states_init = talker.backbone.forward_embeds(
        prefix, states=None, use_hip=False,
        xattn_modules=talker.xattn_modules, mem_pad_mask=pm_b, cached_kvs=cached_kvs, uncond_mask=uncond_mask,
    )

    # 1. Measure EAGER full-frame step (RWKV-7 + XAttn + Eager HF CodePredictor)
    st_e = [(s[0].clone(), s[1].clone(), s[2].clone()) for s in states_init]
    x_e = torch.randn(B, 1, 1024, device=device, dtype=dtype) * 0.05
    for _ in range(5):
        h_e, st_e = talker.backbone.forward_embeds(
            x_e, states=st_e, use_hip=False,
            xattn_modules=talker.xattn_modules, mem_pad_mask=pm_b, cached_kvs=cached_kvs, uncond_mask=uncond_mask,
        )
        _ = talker._sample_code_predictor_frame(h_e[0:1], 42, temp_rest=0.0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(25):
        h_e, st_e = talker.backbone.forward_embeds(
            x_e, states=st_e, use_hip=False,
            xattn_modules=talker.xattn_modules, mem_pad_mask=pm_b, cached_kvs=cached_kvs, uncond_mask=uncond_mask,
        )
        _ = talker._sample_code_predictor_frame(h_e[0:1], 42, temp_rest=0.0)
    torch.cuda.synchronize()
    eager_ms = (time.perf_counter() - t0) * 1000.0 / 25.0

    # 2. Capture FULL END-TO-END 1-FRAME CUDA GRAPH:
    #    [x_in -> RWKV-7 24L + 6L XAttn -> head_g0 (+ CFG) -> c0 -> 5L 15-step CodePredictor -> x_next -> x_in!]
    s_x = torch.randn(B, 1, 1024, device=device, dtype=dtype) * 0.05
    s_states = [(s[0].clone(), s[1].clone(), s[2].clone()) for s in states_init]
    s_gumbel_g0 = torch.zeros(2049, device=device, dtype=torch.float32)
    s_gumbel_cp = torch.zeros(15, 2048, device=device, dtype=torch.float32)

    def full_frame_step() -> Tuple[torch.Tensor, torch.Tensor]:
        h_out, new_states = talker.backbone.forward_embeds(
            s_x, states=s_states, use_hip=False,
            xattn_modules=talker.xattn_modules, mem_pad_mask=pm_b, cached_kvs=cached_kvs, uncond_mask=uncond_mask,
        )
        for i in range(len(s_states)):
            s_states[i][0].copy_(new_states[i][0])
            s_states[i][1].copy_(new_states[i][1])
            s_states[i][2].copy_(new_states[i][2])
        if use_cfg:
            l2 = talker.head_g0(h_out)[:, 0, :].float()
            logits_g0 = l2[1] + 1.6 * (l2[0] - l2[1])
            h_cond = h_out[0:1]
        else:
            logits_g0 = talker.head_g0(h_out)[0, 0].float()
            h_cond = h_out
        # Clamp c0 to [0, 2047] for benchmark loop safety
        c0 = (logits_g0[:2048] + s_gumbel_g0[:2048]).argmax().view(1, 1)
        codes_16, x_next = cp_runner(h_cond, c0, s_gumbel_cp)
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
            out_codes, out_lg0 = full_frame_step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_codes, out_lg0 = full_frame_step()
    torch.cuda.synchronize()

    for _ in range(n_warmup):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iters):
        g.replay()
    torch.cuda.synchronize()
    cg_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

    return {
        "mode": "CFG (B=2)" if use_cfg else "No-CFG (B=1)",
        "eager_ms_per_frame": round(eager_ms, 2),
        "cudagraph_ms_per_frame": round(cg_ms, 2),
        "speedup": round(eager_ms / cg_ms, 2),
        "rtf_cudagraph": round(cg_ms / 80.0, 4),
    }


def main() -> None:
    device = torch.device("cuda:0")
    qwen_dir = "models/Qwen3-TTS-12Hz-0.6B-Anime8/best"
    bb_pth = "models/rwkv7-g1d-0.4b-20260210-ctx8192.pth"

    print(f"[GPU] {torch.cuda.get_device_name(0)}", flush=True)
    cfg = FoundationTalkerConfig(qwen_dir=qwen_dir)
    bb = RWKV7Backbone.from_pretrained_pth(bb_pth, with_lm_head=False)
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
    h_test = torch.randn(1, 1, 1024, device=device, dtype=torch.bfloat16) * 0.5
    eager_codes, eager_esum = talker._sample_code_predictor_frame(h_test, c0=123, temp_rest=0.0)
    static_codes, static_x = cp_runner(h_test, torch.tensor([[123]], device=device), torch.zeros(15, 2048, device=device))
    eager_x = talker.audio_in_proj(talker.audio_in_ln(eager_esum)) * talker.audio_in_scale.to(eager_esum.dtype)
    exact_match = (eager_codes == static_codes.tolist())
    max_x_diff = float((eager_x.float() - static_x.float()).abs().max().item())
    print(f"[PARITY] Static-KV CodePredictor vs HF DynamicCache: exact_16_codes_match={exact_match} | max_x_diff={max_x_diff:.6f}", flush=True)
    if not exact_match:
        print(f"  eager ={eager_codes}\n  static={static_codes.tolist()}", flush=True)

    # 2. Benchmark 1-frame RWKV-7 + 6L XAttn + 5L 15-step CodePredictor (No-CFG & CFG)
    ph_ids = text_to_phoneme_ids("你好，我是星穹列车上的三月七，今天也在全速推进新的语音大模型训练！")
    res_nocfg = bench_one_mode(talker, cp_runner, ph_ids, use_cfg=False)
    res_cfg = bench_one_mode(talker, cp_runner, ph_ids, use_cfg=True)

    # 3. Benchmark 12Hz Qwen3TTSTokenizer 4-frame chunk decode (320ms audio) + VRAM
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

    ttfa_nocfg = 4.0 * res_nocfg["cudagraph_ms_per_frame"] + dec4_ms
    ttfa_cfg = 4.0 * res_cfg["cudagraph_ms_per_frame"] + dec4_ms

    print("\n================ V3 RTX 5070 Ti BENCHMARK SUMMARY ================", flush=True)
    print(f"Pruned V3 Talker Params: {n_params_pruned:.1f}M | BF16 VRAM: {vram_talker_bf16:.1f} MiB | 12Hz ST VRAM: {vram_st:.1f} MiB | Total BF16: {(vram_talker_bf16+vram_st)/1024:.2f} GiB", flush=True)
    print(f"No-CFG (B=1): Eager={res_nocfg['eager_ms_per_frame']:.2f} ms/f -> CUDA-Graph={res_nocfg['cudagraph_ms_per_frame']:.2f} ms/f ({res_nocfg['speedup']:.2f}x, RTF={res_nocfg['rtf_cudagraph']:.4f}) | 4-frame TTFA={ttfa_nocfg:.1f} ms", flush=True)
    print(f"CFG    (B=2): Eager={res_cfg['eager_ms_per_frame']:.2f} ms/f -> CUDA-Graph={res_cfg['cudagraph_ms_per_frame']:.2f} ms/f ({res_cfg['speedup']:.2f}x, RTF={res_cfg['rtf_cudagraph']:.4f}) | 4-frame TTFA={ttfa_cfg:.1f} ms", flush=True)
    print(f"12Hz SpeechTokenizer 4-frame decode: {dec4_ms:.2f} ms", flush=True)
    print("==================================================================", flush=True)


if __name__ == "__main__":
    main()
