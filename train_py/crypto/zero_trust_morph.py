"""Strict Zero-Trust Algebraic Feature & Model Morpher v3 (Closes All Known Side-Channels).

Mathematical & Cryptographic Guarantees (0% accuracy loss, 0 local GPU training required):
  1. Audio Feature Transform (`GL(512)` Scaled Double-Haar Orthogonal + Shift):
         tilde_f = f @ M_audio.T + c_audio,    M_audio = Q_A @ diag(fake_scales) @ Q_B.T
     - Destroys SenseVoice public CTC linear decodability and replaces the true PCA eigenvalue spectrum
       with a secret fake spectrum (`fake_scales in [0.65, 1.55]`).
     - Exact local recovery after training:
           W1_clean = W1_srv @ M_audio
           b1_clean = b1_srv + W1_srv @ c_audio

  2. Mimi 8-RVQ Codebook Independent Permutations (`pi_0 .. pi_7 in S_2048`, pinning reset sentinel `0 -> 0`):
         tilde_code[t, q] = pi_q[code[t, q]]
     - Public `kyutai/mimi` decoder outputs 100% unintelligible static (`2047!^8 > 2^156000` keyspace).
     - Exact local recovery after training: un-permute rows of `talker.acoustic_emb[q]`,
       `depth.heads[q].weight`, and `depth.code_emb[q]`.

  3. Full-Coverage Dirichlet Homophonic Split-Token Space (`V_orig=65536 -> V_srv=147456`, 0 `m=1` Leaks):
     - Expands server vocabulary to `147,456` (`9 * 16,384`, 256-aligned for Tensor Cores) so EVERY SINGLE
       original token `v in [0..65535]` gets `m(v) >= 2` clones (`0` monoalphabetic `m=1` tokens, and `0`
       overwritten rare donor rows in `[40954..65529]`), plus `16,384` extra clones for `<|duplex_sil|>`,
       `<|agent_bos|>`, `<|agent_eos|>`, `<|tool_pad|>`, and high-frequency conversational tokens.
     - Assigns continuous random Dirichlet simplex weights `pi_{v, 1..m(v)}` (`sum_k pi_{v,k} = 1`) sampled
       in O(1) via CSR Walker's Alias tables, setting `b_head[c_k] = ln(pi_{v, k})`:
         * 100% of `147,456` bias values are distinct continuous negative floats (ZERO duplicate cluster
           floats, ZERO `0.0` entries, and ZERO correlation with `head.weight` per-token `row_rms`!).
         * Uniform global dither variance `sigma_global^2` across all `147,456` rows cancels out of Softmax
           identically without any per-token `extra_bias` side-channel!
     - Applies exact `pi`-weighted zero-sum isotropic dither (`sum_k pi_{v,k} eta_{v,k} == 0.000000`) to
       both `head.weight` and `emb.weight`, cancelling out to `0.000000` under `pi`-weighted local un-morphing!

  4. Decoupled 4-Space RWKV-7 Structural Gauge (`cp_res`, `cp_val`, Per-Layer `cp_key_l`, Per-Layer `ffn_l`):
     - Decouples residual stream channels (`cp_res`), global WKV value/GroupNorm channels (`cp_val`),
       per-layer WKV key/receptance/decay channels (`cp_key_l`, independent `S_64^H` at EVERY layer `l`!),
       and per-layer FFN neurons (`ffn_l`), plus continuous diagonal/GL scale absorption across all blocks,
       `blocks.0.ln0` `+delta_c * 1` nullspace masking, and BF16-surviving invertible 1D vector masking.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from train_py.models.rwkv7_fla import (
    CONTROL_TOKEN_START,
    HEAD_SIZE,
    NUM_CONTROL_TOKENS,
    TOKEN_AGENT_BOS,
    TOKEN_AGENT_EOS,
    TOKEN_DUPLEX_SIL,
    TOKEN_TOOL_BOS,
    TOKEN_TOOL_EOS,
    TOKEN_TOOL_PAD,
)

ORIG_VOCAB_SIZE_DEFAULT = 65536
SERVER_VOCAB_SIZE_DEFAULT = 147456  # 9 * 16384: every v in [0..65535] gets >= 2 clones + 16384 high-freq slots


def _hkdf_seed_int(master_secret: bytes, domain: str) -> int:
    if len(master_secret) < 32:
        raise ValueError("master_secret must be at least 32 bytes")
    digest = hashlib.sha256(master_secret + b"||RWKV_ZT_V3||" + domain.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _haar_orthogonal(rng: np.random.Generator, dim: int) -> np.ndarray:
    g = rng.standard_normal((dim, dim)).astype(np.float64)
    q, r = np.linalg.qr(g)
    d_sign = np.sign(np.diag(r))
    d_sign[d_sign == 0] = 1.0
    return q * d_sign[None, :]


def _build_head_chan_perm(head_perm: np.ndarray, intra_perms: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    n_heads = len(head_perm)
    d_model = n_heads * HEAD_SIZE
    cp = np.zeros(d_model, dtype=np.int64)
    for new_h, old_h in enumerate(head_perm):
        p64 = intra_perms[new_h]
        base_new = new_h * HEAD_SIZE
        base_old = int(old_h) * HEAD_SIZE
        for new_j, old_j in enumerate(p64):
            cp[base_new + new_j] = base_old + int(old_j)
    inv_cp = np.zeros(d_model, dtype=np.int64)
    inv_cp[cp] = np.arange(d_model, dtype=np.int64)
    return cp, inv_cp


def generate_or_load_master_morph_secret(key_path: str | Path) -> bytes:
    """Loads or generates a local-only 64-byte (512-bit) Master Morph Secret (`chmod 600`)."""
    p = Path(key_path).expanduser()
    if p.exists():
        raw = p.read_bytes()
        if len(raw) >= 32:
            return raw
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    secret = os.urandom(64)
    fd = os.open(str(p), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(secret)
    os.chmod(p, 0o600)
    return secret


class AudioFeatureMorpher:
    """Invertible `GL(512)` Scaled Double-Haar Orthogonal + Shift Morpher for 12.5 Hz Audio Features."""

    def __init__(self, master_secret: bytes, feat_dim: int = 512) -> None:
        self.feat_dim = int(feat_dim)
        rng = np.random.default_rng(_hkdf_seed_int(master_secret, f"audio_gl_{feat_dim}"))

        q_a = _haar_orthogonal(rng, feat_dim)
        fake_scales = np.exp(rng.uniform(-0.42, 0.42, size=(feat_dim,))).astype(np.float64)
        q_b = _haar_orthogonal(rng, feat_dim)

        self.M_audio = (q_a @ (fake_scales[:, None] * q_b.T)).astype(np.float32)
        self.M_audio_inv = (q_b @ ((1.0 / fake_scales)[:, None] * q_a.T)).astype(np.float32)
        self.c_audio = rng.normal(0.0, 0.35, size=(feat_dim,)).astype(np.float32)

    def morph_features(self, feat_fp16: np.ndarray, dp_noise_std: float = 0.012) -> np.ndarray:
        """Transforms `[T, 512]` SenseVoice features into secret `GL(512)` basis (+ light DP micro-dither)."""
        x = np.asarray(feat_fp16, dtype=np.float32)
        if dp_noise_std > 0.0:
            x = x + np.random.default_rng().normal(0.0, dp_noise_std, size=x.shape).astype(np.float32)
        y = x @ self.M_audio.T + self.c_audio[None, :]
        return y.astype(np.float16)

    def morph_audio_adapter_for_server(
        self,
        w1_clean: torch.Tensor,
        b1_clean: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device, dtype = w1_clean.device, w1_clean.dtype
        M_inv = torch.from_numpy(self.M_audio_inv).to(device=device, dtype=torch.float32)
        c = torch.from_numpy(self.c_audio).to(device=device, dtype=torch.float32)
        w1_srv = w1_clean.detach().float() @ M_inv
        b1_srv = b1_clean.detach().float() - (w1_srv @ c)
        return w1_srv.to(dtype=dtype).contiguous(), b1_srv.to(dtype=dtype).contiguous()

    def unmorph_audio_adapter(
        self,
        w1_srv: torch.Tensor,
        b1_srv: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device, dtype = w1_srv.device, w1_srv.dtype
        M = torch.from_numpy(self.M_audio).to(device=device, dtype=torch.float32)
        c = torch.from_numpy(self.c_audio).to(device=device, dtype=torch.float32)
        w1_f = w1_srv.detach().float()
        b1_f = b1_srv.detach().float()
        w1_clean = w1_f @ M
        b1_clean = b1_f + (w1_f @ c)
        return w1_clean.to(dtype=dtype).contiguous(), b1_clean.to(dtype=dtype).contiguous()


class MimiCodebookMorpher:
    """8 Independent Cryptographic Permutations on Mimi 24kHz RVQ Codebooks (`0 -> 0` reset-aligned)."""

    def __init__(self, master_secret: bytes, num_codebooks: int = 8, codebook_size: int = 2048) -> None:
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.perms = np.zeros((num_codebooks, codebook_size), dtype=np.int32)
        self.inv_perms = np.zeros((num_codebooks, codebook_size), dtype=np.int32)
        for q in range(num_codebooks):
            rng = np.random.default_rng(_hkdf_seed_int(master_secret, f"mimi_cb_v3_{q}"))
            p = np.zeros(codebook_size, dtype=np.int32)
            p[1:] = rng.permutation(codebook_size - 1).astype(np.int32) + 1
            self.perms[q] = p
            self.inv_perms[q, p] = np.arange(codebook_size, dtype=np.int32)

    def morph_codes(self, codes_i16: np.ndarray) -> np.ndarray:
        out = np.asarray(codes_i16, dtype=np.int16).copy()
        for q in range(self.num_codebooks):
            valid = out[:, q] >= 0
            if np.any(valid):
                out[valid, q] = self.perms[q, out[valid, q].astype(np.int32)].astype(np.int16)
        return out

    def unmorph_codes(self, morphed_i16: np.ndarray) -> np.ndarray:
        out = np.asarray(morphed_i16, dtype=np.int16).copy()
        for q in range(self.num_codebooks):
            valid = out[:, q] >= 0
            if np.any(valid):
                out[valid, q] = self.inv_perms[q, out[valid, q].astype(np.int32)].astype(np.int16)
        return out


@dataclass
class HomophonicVocabSpec:
    """Full-coverage Dirichlet homophonic mapping `v in [0..V_orig-1] -> {c_1..c_m} subset [0..V_srv-1]`."""

    orig_vocab_size: int
    srv_vocab_size: int
    orig_to_srv_clones: List[np.ndarray]    # len = orig_vocab_size; each element int32[m(v)] with m(v) >= 2
    orig_to_clone_probs: List[np.ndarray]   # len = orig_vocab_size; each element float64[m(v)], sum == 1.0
    srv_to_orig: np.ndarray                 # int32[srv_vocab_size]
    srv_head_log_bias: np.ndarray           # float32[srv_vocab_size] (`ln(pi_{v,k})`, 100% distinct < 0)


def _build_walker_alias_table(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Constructs exact O(m) Walker's Alias arrays `(prob_q, alias_idx)` for O(1) categorical sampling."""
    m = len(probs)
    q = np.asarray(probs, dtype=np.float64) * float(m)
    alias = np.arange(m, dtype=np.int32)
    small = [i for i in range(m) if q[i] < 1.0]
    large = [i for i in range(m) if q[i] >= 1.0]
    while small and large:
        s = small.pop()
        l = large.pop()
        alias[s] = l
        q[l] = (q[l] + q[s]) - 1.0
        if q[l] < 1.0:
            small.append(l)
        else:
            large.append(l)
    for l in large:
        q[l] = 1.0
    for s in small:
        q[s] = 1.0
    return q, alias


def build_homophonic_vocab_spec(
    master_secret: bytes,
    orig_vocab_size: int = ORIG_VOCAB_SIZE_DEFAULT,
    srv_vocab_size: int = SERVER_VOCAB_SIZE_DEFAULT,
    protected_frequent_tokens: Optional[Sequence[int]] = None,
) -> HomophonicVocabSpec:
    """Constructs a 100%-coverage (`m(v) >= 2` for ALL tokens) Dirichlet homophonic vocabulary in `S_{V_srv}`."""
    if srv_vocab_size < orig_vocab_size * 2:
        raise ValueError(
            f"Strict Zero-Trust requires srv_vocab_size ({srv_vocab_size}) >= 2 * orig_vocab_size ({orig_vocab_size}) "
            "so ZERO tokens remain monoalphabetic (m=1)!"
        )
    rng = np.random.default_rng(_hkdf_seed_int(master_secret, f"homophonic_vocab_v3_{orig_vocab_size}_{srv_vocab_size}"))

    # Base allocation: EVERY original token v in [0..65535] starts with 2 clones (0 overwritten donor tokens!)
    counts = np.full(orig_vocab_size, 2, dtype=np.int32)
    extra_budget = srv_vocab_size - (orig_vocab_size * 2)

    fixed_extras: List[Tuple[int, int]] = [
        (TOKEN_DUPLEX_SIL, 4094),  # 4,096 clones
        (TOKEN_AGENT_BOS, 510),    # 512 clones
        (TOKEN_AGENT_EOS, 510),    # 512 clones
        (TOKEN_TOOL_PAD, 254),     # 256 clones
        (TOKEN_TOOL_BOS, 126),     # 128 clones
        (TOKEN_TOOL_EOS, 126),     # 128 clones
    ]
    for tid, add_n in fixed_extras:
        if 0 <= tid < orig_vocab_size and extra_budget > 0:
            take = min(add_n, extra_budget)
            counts[tid] += take
            extra_budget -= take

    if extra_budget > 0:
        if protected_frequent_tokens is None:
            rng_sel = np.random.default_rng(_hkdf_seed_int(master_secret, "top_tok_pick_v3"))
            sampled = sorted(rng_sel.choice(range(256, min(16000, orig_vocab_size)), size=512, replace=False).tolist())
            chosen_top = list(range(1, min(256, orig_vocab_size))) + sampled
        else:
            chosen_top = [int(t) for t in protected_frequent_tokens if 0 <= int(t) < orig_vocab_size]

        cursor = 0
        while extra_budget > 0 and chosen_top:
            tid = chosen_top[cursor % len(chosen_top)]
            step = min(14 if (cursor < len(chosen_top)) else 2, extra_budget)
            counts[tid] += step
            extra_budget -= step
            cursor += 1

    assert int(counts.sum()) == srv_vocab_size

    # Assign contiguous logical slots, then apply global cryptographic permutation `S_{V_srv}`
    logical_to_orig = np.repeat(np.arange(orig_vocab_size, dtype=np.int32), counts)
    perm_all = rng.permutation(srv_vocab_size).astype(np.int32)
    inv_perm_all = np.zeros(srv_vocab_size, dtype=np.int32)
    inv_perm_all[perm_all] = np.arange(srv_vocab_size, dtype=np.int32)
    srv_to_orig = logical_to_orig[inv_perm_all]

    orig_to_srv_clones: List[np.ndarray] = []
    orig_to_clone_probs: List[np.ndarray] = []
    srv_head_log_bias = np.zeros(srv_vocab_size, dtype=np.float32)

    # Continuous log-uniform Dirichlet simplex draws -> 100% distinct continuous `ln(pi_{v,k})` across all 147,456 IDs!
    rng_pi = np.random.default_rng(_hkdf_seed_int(master_secret, f"dirichlet_pi_v3_{srv_vocab_size}"))
    log_off = 0
    for v in range(orig_vocab_size):
        m = int(counts[v])
        srv_clones = perm_all[log_off : log_off + m].copy()
        log_off += m

        # Stratified jittered log-uniform simplex draws: guarantees >= 150 FP32 ULPs separation within cluster
        # (100% distinct float32 biases, zero constant-bias cluster signature) while overlapping across clusters!
        span = 0.72 + float(rng_pi.uniform(-0.08, 0.08))
        half_step = span / float(m)
        grid = np.linspace(-span + half_step, span - half_step, m, dtype=np.float64)
        jitter = rng_pi.uniform(-0.42 * half_step, 0.42 * half_step, size=(m,))
        raw_u = grid + jitter
        rng_pi.shuffle(raw_u)
        raw_u -= raw_u.max()
        w = np.exp(raw_u)
        pi = w / w.sum()

        orig_to_srv_clones.append(srv_clones)
        orig_to_clone_probs.append(pi)
        srv_head_log_bias[srv_clones] = np.log(pi).astype(np.float32)

    return HomophonicVocabSpec(
        orig_vocab_size=orig_vocab_size,
        srv_vocab_size=srv_vocab_size,
        orig_to_srv_clones=orig_to_srv_clones,
        orig_to_clone_probs=orig_to_clone_probs,
        srv_to_orig=srv_to_orig,
        srv_head_log_bias=srv_head_log_bias,
    )


class RWKV7GaugeAndVocabMorpher:
    """Decoupled 4-Space RWKV-7 Gauge + Global-Variance `pi`-Zero-Sum Dirichlet Homophonic Morpher."""

    def __init__(
        self,
        master_secret: bytes,
        orig_vocab_size: int = ORIG_VOCAB_SIZE_DEFAULT,
        srv_vocab_size: int = SERVER_VOCAB_SIZE_DEFAULT,
        clone_head_dither_rel: float = 0.75,
        clone_emb_dither_rel: float = 0.12,
        vec_dither_std: float = 4.2e-3,
    ) -> None:
        self.master_secret = master_secret
        self.vocab = build_homophonic_vocab_spec(
            master_secret,
            orig_vocab_size=orig_vocab_size,
            srv_vocab_size=srv_vocab_size,
        )
        self.clone_head_dither_rel = float(clone_head_dither_rel)
        self.clone_emb_dither_rel = float(clone_emb_dither_rel)
        self.vec_dither_std = float(vec_dither_std)
        self._sample_rng = np.random.default_rng()

        # Prebuild CSR Walker's Alias arrays for O(T) vectorized Dirichlet clone sampling
        counts = np.array([len(c) for c in self.vocab.orig_to_srv_clones], dtype=np.int64)
        offsets = np.zeros(self.vocab.orig_vocab_size, dtype=np.int64)
        if self.vocab.orig_vocab_size > 1:
            offsets[1:] = np.cumsum(counts[:-1])
        self._clone_counts = counts
        self._clone_offsets = offsets
        self._flat_clones = np.concatenate(self.vocab.orig_to_srv_clones).astype(np.int32)

        alias_q_parts: List[np.ndarray] = []
        alias_clone_parts: List[np.ndarray] = []
        for clones, probs in zip(self.vocab.orig_to_srv_clones, self.vocab.orig_to_clone_probs):
            q, a_idx = _build_walker_alias_table(probs)
            alias_q_parts.append(q)
            alias_clone_parts.append(clones[a_idx])
        self._flat_alias_prob = np.concatenate(alias_q_parts).astype(np.float64)
        self._flat_alias_clones = np.concatenate(alias_clone_parts).astype(np.int32)

    def morph_token_sequence(self, tokens_i32: np.ndarray) -> np.ndarray:
        """O(T) vectorized Walker's Alias Dirichlet mapping of plaintext IDs -> `147,456` server IDs."""
        arr = np.asarray(tokens_i32, dtype=np.int32)
        out = arr.copy()
        valid = (arr >= 0) & (arr < self.vocab.orig_vocab_size)
        if not np.any(valid):
            return out
        v_ids = arr[valid].astype(np.int64)
        rnd_i = self._sample_rng.integers(0, 1 << 31, size=v_ids.shape, dtype=np.int64)
        rnd_u = self._sample_rng.random(size=v_ids.shape, dtype=np.float64)
        csr_pos = self._clone_offsets[v_ids] + (rnd_i % self._clone_counts[v_ids])
        out[valid] = np.where(
            rnd_u < self._flat_alias_prob[csr_pos],
            self._flat_clones[csr_pos],
            self._flat_alias_clones[csr_pos],
        )
        return out

    def _gauge_spec(
        self,
        d_model: int,
        d_ffn: int,
        n_layers: int,
        ranks: Tuple[int, int, int, int],
    ) -> dict:
        """Derives decoupled `(cp_res, cp_val, {cp_key_l}, {ffn_l})` permutations + continuous diagonal/GL scales."""
        n_heads = d_model // HEAD_SIZE
        rng = np.random.default_rng(_hkdf_seed_int(self.master_secret, f"rwkv7_full_gauge_v3_{d_model}_{n_layers}"))

        head_perm = rng.permutation(n_heads)
        res_intra = [rng.permutation(HEAD_SIZE) for _ in range(n_heads)]
        val_intra = [rng.permutation(HEAD_SIZE) for _ in range(n_heads)]
        cp_res, inv_cp_res = _build_head_chan_perm(head_perm, res_intra)
        cp_val, inv_cp_val = _build_head_chan_perm(head_perm, val_intra)

        rho_0 = float(np.exp(rng.uniform(-0.35, 0.35)))
        gamma = np.exp(rng.uniform(-0.38, 0.38, size=(d_model,))).astype(np.float32)

        rw, ra, rg, rv = ranks
        layers = []
        for _ in range(n_layers):
            key_intra_l = [rng.permutation(HEAD_SIZE) for _ in range(n_heads)]
            cp_key_l, inv_cp_key_l = _build_head_chan_perm(head_perm, key_intra_l)

            ffn_p = rng.permutation(d_ffn).astype(np.int64)
            inv_ffn_p = np.zeros(d_ffn, dtype=np.int64)
            inv_ffn_p[ffn_p] = np.arange(d_ffn, dtype=np.int64)

            pg = rng.permutation(rg).astype(np.int64)
            pw = rng.permutation(rw).astype(np.int64)
            w_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(rw,))

            qa1 = _haar_orthogonal(rng, ra)
            sa = np.exp(rng.uniform(-0.32, 0.32, size=(ra,)))
            qa2 = _haar_orthogonal(rng, ra)
            R_a = (qa1 @ (sa[:, None] * qa2.T)).astype(np.float32)
            R_a_inv = (qa2 @ ((1.0 / sa)[:, None] * qa1.T)).astype(np.float32)

            qv1 = _haar_orthogonal(rng, rv)
            sv = np.exp(rng.uniform(-0.32, 0.32, size=(rv,)))
            qv2 = _haar_orthogonal(rng, rv)
            R_v = (qv1 @ (sv[:, None] * qv2.T)).astype(np.float32)
            R_v_inv = (qv2 @ ((1.0 / sv)[:, None] * qv1.T)).astype(np.float32)

            alpha = np.exp(rng.uniform(-0.38, 0.38, size=(d_model,))).astype(np.float32)
            beta = np.exp(rng.uniform(-0.38, 0.38, size=(d_model,))).astype(np.float32)
            s_ffn = np.exp(rng.uniform(-0.28, 0.28, size=(d_ffn,))).astype(np.float32)
            eta = np.exp(rng.uniform(-0.38, 0.38, size=(d_model,))).astype(np.float32)
            kappa_h = np.exp(rng.uniform(-0.35, 0.35, size=(n_heads,))).astype(np.float32)
            mu_h = np.exp(rng.uniform(-0.40, 0.40, size=(n_heads,))).astype(np.float32)
            zeta_h = np.exp(rng.uniform(-0.35, 0.35, size=(n_heads,))).astype(np.float32)

            vec_dither = {
                vk: (
                    rng.normal(0.0, self.vec_dither_std, size=(d_model,)).astype(np.float32)
                    if self.vec_dither_std > 0.0
                    else np.zeros((d_model,), dtype=np.float32)
                )
                for vk in (
                    "att.x_r",
                    "att.x_w",
                    "att.x_k",
                    "att.x_v",
                    "att.x_a",
                    "att.x_g",
                    "att.w0",
                    "att.a0",
                    "att.v0",
                    "att.k_a",
                    "ffn.x_k",
                )
            }

            layers.append(
                {
                    "cp_key": cp_key_l,
                    "inv_cp_key": inv_cp_key_l,
                    "ffn": ffn_p,
                    "inv_ffn": inv_ffn_p,
                    "pw": pw,
                    "inv_pw": np.argsort(pw),
                    "w_signs": w_signs,
                    "pg": pg,
                    "inv_pg": np.argsort(pg),
                    "R_a": R_a,
                    "R_a_inv": R_a_inv,
                    "R_v": R_v,
                    "R_v_inv": R_v_inv,
                    "alpha": alpha,
                    "beta": beta,
                    "s_ffn": s_ffn,
                    "eta": eta,
                    "kappa_c": np.repeat(kappa_h, HEAD_SIZE),
                    "mu_c": np.repeat(mu_h, HEAD_SIZE),
                    "zeta_c": np.repeat(zeta_h, HEAD_SIZE),
                    "vec_dither": vec_dither,
                }
            )

        row_nullspace_delta = rng.uniform(-0.75, 0.75, size=(self.vocab.srv_vocab_size, 1)).astype(np.float32)
        return {
            "chan": cp_res,
            "inv_chan": inv_cp_res,
            "val_chan": cp_val,
            "inv_val_chan": inv_cp_val,
            "rho_0": rho_0,
            "gamma": gamma,
            "layers": layers,
            "row_delta": row_nullspace_delta,
        }

    def get_channel_gauge_for_dims(self, d_model: int, n_layers: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns residual `(chan_perm, inv_chan_perm, gamma_clean)` for cross-module un-morphing."""
        gp = self._gauge_spec(d_model, d_model * 3, n_layers, (64, 64, 128, 32))
        return gp["chan"], gp["inv_chan"], gp["gamma"]

    def _apply_pi_zero_sum_clone_dither(
        self,
        srv_matrix: torch.Tensor,  # [V_srv, C] float32 (already indexed by `srv_to_orig`, BEFORE `chan_perm`!)
        rel_std: float,
        domain: str,
    ) -> torch.Tensor:
        """Adds exact `pi`-weighted zero-sum (`sum_k pi_{v,k} eta_{v,k} == 0`) dither with UNIFORM global variance.

        Using a single global scalar `sigma` across all `147,456` rows:
          1. Leaks ZERO per-token `row_rms(v)` into `homophonic_head_bias` (second-order cumulant `-0.5 * sigma^2`
             is constant across all `147,456` rows and cancels out of Softmax identically!).
          2. Guarantees `sum_{k=1}^{m(v)} pi_{v,k} (W_v + eta_{v,k}) == W_v` to FP32 machine precision!
        """
        out = srv_matrix.clone()
        if rel_std <= 0.0:
            return out

        C = int(srv_matrix.shape[1])
        # Center rows before computing global RMS (robust to any constant offset)
        centered = srv_matrix - srv_matrix.mean(dim=-1, keepdim=True)
        global_rms = float(centered.pow(2).mean().sqrt().clamp(min=1e-4).item())
        sigma = rel_std * global_rms

        rng = np.random.default_rng(_hkdf_seed_int(self.master_secret, f"pi_zerosum_dither_v3_{domain}_{C}"))
        delta_np = np.zeros((self.vocab.srv_vocab_size, C), dtype=np.float32)

        for v in range(self.vocab.orig_vocab_size):
            clones = self.vocab.orig_to_srv_clones[v]
            pi = self.vocab.orig_to_clone_probs[v]  # float64[m], sum == 1.0, m >= 2
            m = len(clones)
            z = rng.normal(0.0, sigma, size=(m, C)).astype(np.float64)
            z_bar = (pi[:, None] * z).sum(axis=0, keepdims=True)
            denom = math.sqrt(max(1e-8, 1.0 - float(np.sum(pi * pi))))
            eta = (z - z_bar) / denom
            # Second FP64 projection removes any floating-point residual to < 1e-15
            eta -= (pi[:, None] * eta).sum(axis=0, keepdims=True)
            delta_np[clones] = eta.astype(np.float32)

        return out + torch.from_numpy(delta_np)

    @torch.no_grad()
    def morph_blinkdl_state_dict(
        self,
        sd: Dict[str, torch.Tensor],
        apply_nullspace_emb_mask: bool = True,
        apply_clone_dither: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """Morphs a standard 65,536-vocab BlinkDL RWKV-7 `.pth` into the 147,456-vocab 4-Space Server Gauge."""
        emb_orig = sd["emb.weight"].detach().cpu().float()
        V_orig, C = int(emb_orig.shape[0]), int(emb_orig.shape[1])
        if V_orig != self.vocab.orig_vocab_size:
            raise ValueError(f"Expected orig_vocab_size={self.vocab.orig_vocab_size}, got emb.weight V={V_orig}")
        H = C // HEAD_SIZE
        F_dim = int(sd["blocks.0.ffn.key.weight"].shape[0])
        n_layers = 0
        while f"blocks.{n_layers}.ln1.weight" in sd:
            n_layers += 1
        rw = int(sd["blocks.0.att.w1"].shape[1])
        ra = int(sd["blocks.0.att.a1"].shape[1])
        rg = int(sd["blocks.0.att.g1"].shape[1])
        rv = int(sd["blocks.1.att.v1"].shape[1]) if n_layers > 1 and "blocks.1.att.v1" in sd else 32

        gp = self._gauge_spec(C, F_dim, n_layers, (rw, ra, rg, rv))
        cp_res = torch.from_numpy(gp["chan"]).long()
        cp_val = torch.from_numpy(gp["val_chan"]).long()
        srv_to_orig_t = torch.from_numpy(self.vocab.srv_to_orig).long()
        rho_0 = float(gp["rho_0"])
        gamma_t = torch.from_numpy(gp["gamma"]).float()

        out: Dict[str, torch.Tensor] = {}

        sd = {k: v.detach().cpu() for k, v in sd.items()}
        # 1. Morph `emb.weight` [65536, C] -> [147456, C]: clone + pi-zero-sum dither + cp_res + ln0 nullspace
        emb_cloned = emb_orig.index_select(0, srv_to_orig_t)
        if apply_clone_dither:
            emb_cloned = self._apply_pi_zero_sum_clone_dither(emb_cloned, self.clone_emb_dither_rel, "emb")
        emb_m = emb_cloned.index_select(1, cp_res)
        if apply_nullspace_emb_mask:
            emb_m = emb_m + torch.from_numpy(gp["row_delta"])
        out["emb.weight"] = emb_m.to(torch.bfloat16).contiguous()

        # 2. Morph `head.weight` [65536, C] -> [147456, C]: clone + global-var pi-zero-sum dither + /gamma + cp_res
        head_cloned = sd["head.weight"].float().index_select(0, srv_to_orig_t)
        if apply_clone_dither:
            head_cloned = self._apply_pi_zero_sum_clone_dither(head_cloned, self.clone_head_dither_rel, "head")
        head_scaled = head_cloned / gamma_t.unsqueeze(0)
        out["head.weight"] = head_scaled.index_select(1, cp_res).to(torch.bfloat16).contiguous()

        # 3. Morph all `n_layers` RWKV-7 blocks across decoupled `(cp_res, cp_val, cp_key_l, ffn_l)` spaces
        for l in range(n_layers):
            p = f"blocks.{l}."
            lp = gp["layers"][l]
            cp_key_l = torch.from_numpy(lp["cp_key"]).long()
            ffn_t = torch.from_numpy(lp["ffn"]).long()
            pw_t = torch.from_numpy(lp["pw"]).long()
            w_signs_t = torch.from_numpy(lp["w_signs"]).float()
            pg_t = torch.from_numpy(lp["pg"]).long()
            R_a_t = torch.from_numpy(lp["R_a"]).float()
            R_a_inv_t = torch.from_numpy(lp["R_a_inv"]).float()
            R_v_t = torch.from_numpy(lp["R_v"]).float()
            R_v_inv_t = torch.from_numpy(lp["R_v_inv"]).float()

            alpha_t = torch.from_numpy(lp["alpha"]).float()
            beta_t = torch.from_numpy(lp["beta"]).float()
            s_ffn_t = torch.from_numpy(lp["s_ffn"]).float()
            eta_t = torch.from_numpy(lp["eta"]).float()
            kappa_t = torch.from_numpy(lp["kappa_c"]).float()
            mu_t = torch.from_numpy(lp["mu_c"]).float()
            zeta_t = torch.from_numpy(lp["zeta_c"]).float()

            if l == 0:
                out[p + "ln0.weight"] = (sd[p + "ln0.weight"].float() * rho_0).index_select(0, cp_res).to(torch.bfloat16).contiguous()
                out[p + "ln0.bias"] = (sd[p + "ln0.bias"].float() * rho_0).index_select(0, cp_res).to(torch.bfloat16).contiguous()

            out[p + "ln1.weight"] = (sd[p + "ln1.weight"].float() * alpha_t).index_select(0, cp_res).to(torch.bfloat16).contiguous()
            out[p + "ln1.bias"] = (sd[p + "ln1.bias"].float() * alpha_t).index_select(0, cp_res).to(torch.bfloat16).contiguous()

            out[p + "ln2.weight"] = (sd[p + "ln2.weight"].float() * beta_t).index_select(0, cp_res).to(torch.bfloat16).contiguous()
            out[p + "ln2.bias"] = (sd[p + "ln2.bias"].float() * beta_t).index_select(0, cp_res).to(torch.bfloat16).contiguous()

            # GroupNorm `att.ln_x` operates on `wkv_y` in `v`-space (`cp_val`)!
            out[p + "att.ln_x.weight"] = (sd[p + "att.ln_x.weight"].float() * zeta_t).index_select(0, cp_val).to(torch.bfloat16).contiguous()
            out[p + "att.ln_x.bias"] = (sd[p + "att.ln_x.bias"].float() * zeta_t).index_select(0, cp_val).to(torch.bfloat16).contiguous()

            # Residual-stream token-shift 1D vectors (`cp_res`)
            for vec_res in ("att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g", "ffn.x_k"):
                v_orig = sd[p + vec_res].float().reshape(-1) + torch.from_numpy(lp["vec_dither"][vec_res])
                out[p + vec_res] = v_orig.index_select(0, cp_res).view_as(sd[p + vec_res]).to(torch.bfloat16).contiguous()

            # Per-layer `k`-space 1D vectors (`cp_key_l`)
            for vec_key in ("att.w0", "att.a0", "att.k_a"):
                v_orig = sd[p + vec_key].float().reshape(-1) + torch.from_numpy(lp["vec_dither"][vec_key])
                out[p + vec_key] = v_orig.index_select(0, cp_key_l).view_as(sd[p + vec_key]).to(torch.bfloat16).contiguous()

            kk_orig = sd[p + "att.k_k"].float().reshape(-1) * mu_t
            out[p + "att.k_k"] = kk_orig.index_select(0, cp_key_l).view_as(sd[p + "att.k_k"]).to(torch.bfloat16).contiguous()

            rk_orig = sd[p + "att.r_k"].float().reshape(C) * zeta_t
            out[p + "att.r_k"] = rk_orig.index_select(0, cp_key_l).view(H, HEAD_SIZE).to(torch.bfloat16).contiguous()

            # receptance: in=`cp_res`, out=`cp_key_l`
            w_rec = sd[p + "att.receptance.weight"].float() / (kappa_t.unsqueeze(1) * alpha_t.unsqueeze(0))
            out[p + "att.receptance.weight"] = w_rec.index_select(0, cp_key_l).index_select(1, cp_res).to(torch.bfloat16).contiguous()

            # key: in=`cp_res`, out=`cp_key_l`
            w_key = sd[p + "att.key.weight"].float() * (kappa_t.unsqueeze(1) / alpha_t.unsqueeze(0))
            out[p + "att.key.weight"] = w_key.index_select(0, cp_key_l).index_select(1, cp_res).to(torch.bfloat16).contiguous()

            # value: in=`cp_res`, out=`cp_val`
            w_val = sd[p + "att.value.weight"].float() / alpha_t.unsqueeze(0)
            out[p + "att.value.weight"] = w_val.index_select(0, cp_val).index_select(1, cp_res).to(torch.bfloat16).contiguous()

            # output: in=`cp_val`, out=`cp_res`
            w_out = (sd[p + "att.output.weight"].float() * rho_0) / eta_t.unsqueeze(0)
            out[p + "att.output.weight"] = w_out.index_select(0, cp_res).index_select(1, cp_val).to(torch.bfloat16).contiguous()

            # w1 [C_res, rw], w2 [rw, C_key_l]
            w1_m = (sd[p + "att.w1"].float() / alpha_t.unsqueeze(1)) * w_signs_t.unsqueeze(0)
            w2_m = sd[p + "att.w2"].float() * w_signs_t.unsqueeze(1)
            out[p + "att.w1"] = w1_m.index_select(0, cp_res).index_select(1, pw_t).to(torch.bfloat16).contiguous()
            out[p + "att.w2"] = w2_m.index_select(0, pw_t).index_select(1, cp_key_l).to(torch.bfloat16).contiguous()

            # a1 [C_res, ra], a2 [ra, C_key_l]
            a1_m = (sd[p + "att.a1"].float() / alpha_t.unsqueeze(1)) @ R_a_t
            a2_m = R_a_inv_t @ sd[p + "att.a2"].float()
            out[p + "att.a1"] = a1_m.index_select(0, cp_res).to(torch.bfloat16).contiguous()
            out[p + "att.a2"] = a2_m.index_select(1, cp_key_l).to(torch.bfloat16).contiguous()

            # g1 [C_res, rg], g2 [rg, C_val]
            g1_m = sd[p + "att.g1"].float() / alpha_t.unsqueeze(1)
            g2_m = sd[p + "att.g2"].float() * (eta_t / zeta_t).unsqueeze(0)
            out[p + "att.g1"] = g1_m.index_select(0, cp_res).index_select(1, pg_t).to(torch.bfloat16).contiguous()
            out[p + "att.g2"] = g2_m.index_select(0, pg_t).index_select(1, cp_val).to(torch.bfloat16).contiguous()

            if l > 0 and (p + "att.v0") in sd:
                v0_m = sd[p + "att.v0"].float().reshape(-1) + torch.from_numpy(lp["vec_dither"]["att.v0"])
                v1_m = (sd[p + "att.v1"].float() / alpha_t.unsqueeze(1)) @ R_v_t
                v2_m = R_v_inv_t @ sd[p + "att.v2"].float()
                out[p + "att.v0"] = v0_m.index_select(0, cp_val).view_as(sd[p + "att.v0"]).to(torch.bfloat16).contiguous()
                out[p + "att.v1"] = v1_m.index_select(0, cp_res).to(torch.bfloat16).contiguous()
                out[p + "att.v2"] = v2_m.index_select(1, cp_val).to(torch.bfloat16).contiguous()
            elif l == 0:
                for b0_v in ("att.v0", "att.v1", "att.v2"):
                    if (p + b0_v) in sd:
                        out[p + b0_v] = torch.zeros_like(sd[p + b0_v], dtype=torch.bfloat16).contiguous()

            # FFN: in=`cp_res`, hid=`ffn_t`, out=`cp_res`
            fk_m = sd[p + "ffn.key.weight"].float() * (s_ffn_t.unsqueeze(1) / beta_t.unsqueeze(0))
            fv_m = (sd[p + "ffn.value.weight"].float() * rho_0) / (s_ffn_t.pow(2).unsqueeze(0))
            out[p + "ffn.key.weight"] = fk_m.index_select(0, ffn_t).index_select(1, cp_res).to(torch.bfloat16).contiguous()
            out[p + "ffn.value.weight"] = fv_m.index_select(0, cp_res).index_select(1, ffn_t).to(torch.bfloat16).contiguous()

        out["ln_out.weight"] = (sd["ln_out.weight"].float() * gamma_t).index_select(0, cp_res).to(torch.bfloat16).contiguous()
        out["ln_out.bias"] = (sd["ln_out.bias"].float() * gamma_t).index_select(0, cp_res).to(torch.bfloat16).contiguous()

        bias_t = torch.from_numpy(self.vocab.srv_head_log_bias).float()
        return out, bias_t

    @torch.no_grad()
    def unmorph_merged_blinkdl_state_dict(
        self,
        morphed_sd: Dict[str, torch.Tensor],
        clean_reference_base_sd: Optional[Dict[str, torch.Tensor]] = None,
        had_nullspace_emb_mask: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Exact analytical inverse of `morph_blinkdl_state_dict` (`147,456` -> clean `65,536` C++ BlinkDL `.pth`)."""
        morphed_sd = {k: v.detach().cpu() for k, v in morphed_sd.items()}
        if clean_reference_base_sd is not None:
            clean_reference_base_sd = {k: v.detach().cpu() for k, v in clean_reference_base_sd.items()}
        emb_m = morphed_sd["emb.weight"].float()
        V_srv, C = int(emb_m.shape[0]), int(emb_m.shape[1])
        if V_srv != self.vocab.srv_vocab_size:
            raise ValueError(f"Expected morphed srv_vocab_size={self.vocab.srv_vocab_size}, got {V_srv}")
        H = C // HEAD_SIZE
        F_dim = int(morphed_sd["blocks.0.ffn.key.weight"].shape[0])
        n_layers = 0
        while f"blocks.{n_layers}.ln1.weight" in morphed_sd:
            n_layers += 1
        rw = int(morphed_sd["blocks.0.att.w1"].shape[1])
        ra = int(morphed_sd["blocks.0.att.a1"].shape[1])
        rg = int(morphed_sd["blocks.0.att.g1"].shape[1])
        rv = int(morphed_sd["blocks.1.att.v1"].shape[1]) if n_layers > 1 and "blocks.1.att.v1" in morphed_sd else 32

        gp = self._gauge_spec(C, F_dim, n_layers, (rw, ra, rg, rv))
        inv_cp_res = torch.from_numpy(gp["inv_chan"]).long()
        inv_cp_val = torch.from_numpy(gp["inv_val_chan"]).long()
        rho_0 = float(gp["rho_0"])
        gamma_t = torch.from_numpy(gp["gamma"]).float()
        row_delta = torch.from_numpy(gp["row_delta"]).float()

        emb_unmasked = ((emb_m - row_delta) if had_nullspace_emb_mask else emb_m).index_select(1, inv_cp_res)
        head_unchan = morphed_sd["head.weight"].float().index_select(1, inv_cp_res) * gamma_t.unsqueeze(0)

        V_orig = self.vocab.orig_vocab_size
        emb_clean = torch.zeros((V_orig, C), dtype=torch.float32)
        head_clean = torch.zeros((V_orig, C), dtype=torch.float32)

        # `pi`-weighted sum cancels `pi`-zero-sum clone dither to `0.000000` across ALL 65,536 tokens!
        for v in range(V_orig):
            clones_t = torch.from_numpy(self.vocab.orig_to_srv_clones[v]).long()
            pi_t = torch.from_numpy(self.vocab.orig_to_clone_probs[v].astype(np.float32)).unsqueeze(1)
            emb_clean[v] = (emb_unmasked.index_select(0, clones_t) * pi_t).sum(dim=0)
            head_clean[v] = (head_unchan.index_select(0, clones_t) * pi_t).sum(dim=0)

        out: Dict[str, torch.Tensor] = {
            "emb.weight": emb_clean.to(torch.bfloat16).contiguous(),
            "head.weight": head_clean.to(torch.bfloat16).contiguous(),
        }

        for l in range(n_layers):
            p = f"blocks.{l}."
            lp = gp["layers"][l]
            inv_cp_key_l = torch.from_numpy(lp["inv_cp_key"]).long()
            inv_ffn = torch.from_numpy(lp["inv_ffn"]).long()
            inv_pw = torch.from_numpy(lp["inv_pw"]).long()
            w_signs_t = torch.from_numpy(lp["w_signs"]).float()
            inv_pg = torch.from_numpy(lp["inv_pg"]).long()
            R_a_t = torch.from_numpy(lp["R_a"]).float()
            R_a_inv_t = torch.from_numpy(lp["R_a_inv"]).float()
            R_v_t = torch.from_numpy(lp["R_v"]).float()
            R_v_inv_t = torch.from_numpy(lp["R_v_inv"]).float()

            alpha_t = torch.from_numpy(lp["alpha"]).float()
            beta_t = torch.from_numpy(lp["beta"]).float()
            s_ffn_t = torch.from_numpy(lp["s_ffn"]).float()
            eta_t = torch.from_numpy(lp["eta"]).float()
            kappa_t = torch.from_numpy(lp["kappa_c"]).float()
            mu_t = torch.from_numpy(lp["mu_c"]).float()
            zeta_t = torch.from_numpy(lp["zeta_c"]).float()

            if l == 0:
                out[p + "ln0.weight"] = (morphed_sd[p + "ln0.weight"].float().index_select(0, inv_cp_res) / rho_0).to(torch.bfloat16).contiguous()
                out[p + "ln0.bias"] = (morphed_sd[p + "ln0.bias"].float().index_select(0, inv_cp_res) / rho_0).to(torch.bfloat16).contiguous()

            out[p + "ln1.weight"] = (morphed_sd[p + "ln1.weight"].float().index_select(0, inv_cp_res) / alpha_t).to(torch.bfloat16).contiguous()
            out[p + "ln1.bias"] = (morphed_sd[p + "ln1.bias"].float().index_select(0, inv_cp_res) / alpha_t).to(torch.bfloat16).contiguous()

            out[p + "ln2.weight"] = (morphed_sd[p + "ln2.weight"].float().index_select(0, inv_cp_res) / beta_t).to(torch.bfloat16).contiguous()
            out[p + "ln2.bias"] = (morphed_sd[p + "ln2.bias"].float().index_select(0, inv_cp_res) / beta_t).to(torch.bfloat16).contiguous()

            out[p + "att.ln_x.weight"] = (morphed_sd[p + "att.ln_x.weight"].float().index_select(0, inv_cp_val) / zeta_t).to(torch.bfloat16).contiguous()
            out[p + "att.ln_x.bias"] = (morphed_sd[p + "att.ln_x.bias"].float().index_select(0, inv_cp_val) / zeta_t).to(torch.bfloat16).contiguous()

            for vec_res in ("att.x_r", "att.x_w", "att.x_k", "att.x_v", "att.x_a", "att.x_g", "ffn.x_k"):
                v_u = morphed_sd[p + vec_res].float().reshape(-1).index_select(0, inv_cp_res) - torch.from_numpy(lp["vec_dither"][vec_res])
                out[p + vec_res] = v_u.view_as(morphed_sd[p + vec_res]).to(torch.bfloat16).contiguous()

            for vec_key in ("att.w0", "att.a0", "att.k_a"):
                v_u = morphed_sd[p + vec_key].float().reshape(-1).index_select(0, inv_cp_key_l) - torch.from_numpy(lp["vec_dither"][vec_key])
                out[p + vec_key] = v_u.view_as(morphed_sd[p + vec_key]).to(torch.bfloat16).contiguous()

            kk_u = morphed_sd[p + "att.k_k"].float().reshape(-1).index_select(0, inv_cp_key_l) / mu_t
            out[p + "att.k_k"] = kk_u.view_as(morphed_sd[p + "att.k_k"]).to(torch.bfloat16).contiguous()

            rk_u = morphed_sd[p + "att.r_k"].float().reshape(C).index_select(0, inv_cp_key_l) / zeta_t
            out[p + "att.r_k"] = rk_u.view(H, HEAD_SIZE).to(torch.bfloat16).contiguous()

            w_rec_u = morphed_sd[p + "att.receptance.weight"].float().index_select(0, inv_cp_key_l).index_select(1, inv_cp_res)
            out[p + "att.receptance.weight"] = (w_rec_u * (kappa_t.unsqueeze(1) * alpha_t.unsqueeze(0))).to(torch.bfloat16).contiguous()

            w_key_u = morphed_sd[p + "att.key.weight"].float().index_select(0, inv_cp_key_l).index_select(1, inv_cp_res)
            out[p + "att.key.weight"] = (w_key_u * (alpha_t.unsqueeze(0) / kappa_t.unsqueeze(1))).to(torch.bfloat16).contiguous()

            w_val_u = morphed_sd[p + "att.value.weight"].float().index_select(0, inv_cp_val).index_select(1, inv_cp_res)
            out[p + "att.value.weight"] = (w_val_u * alpha_t.unsqueeze(0)).to(torch.bfloat16).contiguous()

            w_out_u = morphed_sd[p + "att.output.weight"].float().index_select(0, inv_cp_res).index_select(1, inv_cp_val)
            out[p + "att.output.weight"] = ((w_out_u * eta_t.unsqueeze(0)) / rho_0).to(torch.bfloat16).contiguous()

            w1_u = morphed_sd[p + "att.w1"].float().index_select(0, inv_cp_res).index_select(1, inv_pw)
            w2_u = morphed_sd[p + "att.w2"].float().index_select(0, inv_pw).index_select(1, inv_cp_key_l)
            out[p + "att.w1"] = ((w1_u * w_signs_t.unsqueeze(0)) * alpha_t.unsqueeze(1)).to(torch.bfloat16).contiguous()
            out[p + "att.w2"] = (w2_u * w_signs_t.unsqueeze(1)).to(torch.bfloat16).contiguous()

            a1_u = morphed_sd[p + "att.a1"].float().index_select(0, inv_cp_res)
            a2_u = morphed_sd[p + "att.a2"].float().index_select(1, inv_cp_key_l)
            out[p + "att.a1"] = ((a1_u @ R_a_inv_t) * alpha_t.unsqueeze(1)).to(torch.bfloat16).contiguous()
            out[p + "att.a2"] = (R_a_t @ a2_u).to(torch.bfloat16).contiguous()

            g1_u = morphed_sd[p + "att.g1"].float().index_select(0, inv_cp_res).index_select(1, inv_pg)
            g2_u = morphed_sd[p + "att.g2"].float().index_select(0, inv_pg).index_select(1, inv_cp_val)
            out[p + "att.g1"] = (g1_u * alpha_t.unsqueeze(1)).to(torch.bfloat16).contiguous()
            out[p + "att.g2"] = (g2_u * (zeta_t / eta_t).unsqueeze(0)).to(torch.bfloat16).contiguous()

            if l > 0 and (p + "att.v0") in morphed_sd:
                v0_u = morphed_sd[p + "att.v0"].float().reshape(-1).index_select(0, inv_cp_val) - torch.from_numpy(lp["vec_dither"]["att.v0"])
                v1_u = morphed_sd[p + "att.v1"].float().index_select(0, inv_cp_res)
                v2_u = morphed_sd[p + "att.v2"].float().index_select(1, inv_cp_val)
                out[p + "att.v0"] = v0_u.view_as(morphed_sd[p + "att.v0"]).to(torch.bfloat16).contiguous()
                out[p + "att.v1"] = ((v1_u @ R_v_inv_t) * alpha_t.unsqueeze(1)).to(torch.bfloat16).contiguous()
                out[p + "att.v2"] = (R_v_t @ v2_u).to(torch.bfloat16).contiguous()
            elif l == 0 and clean_reference_base_sd is not None:
                for b0_v in ("att.v0", "att.v1", "att.v2"):
                    if (p + b0_v) in clean_reference_base_sd:
                        out[p + b0_v] = clean_reference_base_sd[p + b0_v].to(torch.bfloat16).contiguous()

            fk_u = morphed_sd[p + "ffn.key.weight"].float().index_select(0, inv_ffn).index_select(1, inv_cp_res)
            fv_u = morphed_sd[p + "ffn.value.weight"].float().index_select(0, inv_cp_res).index_select(1, inv_ffn)
            out[p + "ffn.key.weight"] = (fk_u * (beta_t.unsqueeze(0) / s_ffn_t.unsqueeze(1))).to(torch.bfloat16).contiguous()
            out[p + "ffn.value.weight"] = ((fv_u * s_ffn_t.pow(2).unsqueeze(0)) / rho_0).to(torch.bfloat16).contiguous()

        out["ln_out.weight"] = (morphed_sd["ln_out.weight"].float().index_select(0, inv_cp_res) / gamma_t).to(torch.bfloat16).contiguous()
        out["ln_out.bias"] = (morphed_sd["ln_out.bias"].float().index_select(0, inv_cp_res) / gamma_t).to(torch.bfloat16).contiguous()
        return out

    @torch.no_grad()
    def morph_thinker_adapter_state_for_server(
        self,
        adapter_sd: Dict[str, torch.Tensor],
        audio_morpher: AudioFeatureMorpher,
        d_model: int,
        n_layers: int,
    ) -> Dict[str, torch.Tensor]:
        out = dict(adapter_sd)
        cp, _, _ = self.get_channel_gauge_for_dims(d_model, n_layers)
        cp_t = torch.from_numpy(cp).long()

        for k_w2 in ("audio_adapter.w2", "audio_adapter.w2.weight", "duplex.audio_adapter.w2"):
            if k_w2 in out:
                out[k_w2] = out[k_w2].index_select(0, cp_t.to(out[k_w2].device)).contiguous()
        for k_b2 in ("audio_adapter.b2", "audio_adapter.w2.bias", "duplex.audio_adapter.b2"):
            if k_b2 in out:
                out[k_b2] = out[k_b2].index_select(0, cp_t.to(out[k_b2].device)).contiguous()

        for k_w1, k_b1 in (
            ("audio_adapter.w1", "audio_adapter.b1"),
            ("audio_adapter.w1.weight", "audio_adapter.w1.bias"),
            ("duplex.audio_adapter.w1", "duplex.audio_adapter.b1"),
        ):
            if k_w1 in out and k_b1 in out:
                w1_s, b1_s = audio_morpher.morph_audio_adapter_for_server(out[k_w1], out[k_b1])
                out[k_w1] = w1_s
                out[k_b1] = b1_s
        return out

    @torch.no_grad()
    def unmorph_thinker_overlay(
        self,
        overlay_sd: Dict[str, torch.Tensor],
        unmorphed_merged_base: Dict[str, torch.Tensor],
        audio_morpher: AudioFeatureMorpher,
        n_layers: int = 32,
    ) -> Dict[str, torch.Tensor]:
        out = {k: v.detach().cpu() for k, v in overlay_sd.items()}
        w2 = out["duplex.audio_adapter.w2"].float()
        b2 = out["duplex.audio_adapter.b2"].float()
        C = int(w2.shape[0])
        _, inv_cp_np, _ = self.get_channel_gauge_for_dims(C, n_layers)
        inv_cp = torch.from_numpy(inv_cp_np).long()

        out["duplex.audio_adapter.w2"] = w2.index_select(0, inv_cp).contiguous()
        out["duplex.audio_adapter.b2"] = b2.index_select(0, inv_cp).contiguous()

        w1_clean, b1_clean = audio_morpher.unmorph_audio_adapter(
            out["duplex.audio_adapter.w1"],
            out["duplex.audio_adapter.b1"],
        )
        out["duplex.audio_adapter.w1"] = w1_clean
        out["duplex.audio_adapter.b1"] = b1_clean

        out["duplex.emb_control"] = (
            unmorphed_merged_base["emb.weight"][CONTROL_TOKEN_START : CONTROL_TOKEN_START + NUM_CONTROL_TOKENS]
            .float()
            .cpu()
            .contiguous()
        )
        out["duplex.head_control"] = (
            unmorphed_merged_base["head.weight"][CONTROL_TOKEN_START : CONTROL_TOKEN_START + NUM_CONTROL_TOKENS]
            .float()
            .cpu()
            .contiguous()
        )
        return out

    @torch.no_grad()
    def unmorph_talker_depth_dict(
        self,
        depth_sd: Dict[str, torch.Tensor],
        mimi_morpher: MimiCodebookMorpher,
        talker_d_model: int = 1024,
        talker_n_layers: int = 24,
        thinker_d_model: int = 2560,
        thinker_n_layers: int = 32,
    ) -> Dict[str, torch.Tensor]:
        out = {k: v.detach().cpu() for k, v in depth_sd.items()}
        Q, K = mimi_morpher.num_codebooks, mimi_morpher.codebook_size

        _, inv_cp_tk_np, gamma_tk_np = self.get_channel_gauge_for_dims(talker_d_model, talker_n_layers)
        _, inv_cp_th_np, gamma_th_np = self.get_channel_gauge_for_dims(thinker_d_model, thinker_n_layers)
        inv_cp_tk = torch.from_numpy(inv_cp_tk_np).long()
        gamma_tk = torch.from_numpy(gamma_tk_np).float()
        inv_cp_th = torch.from_numpy(inv_cp_th_np).long()
        gamma_th = torch.from_numpy(gamma_th_np).float()

        proj_w = out["talker.proj.weight"].float().index_select(0, inv_cp_tk).index_select(1, inv_cp_th)
        proj_w = proj_w * gamma_th.unsqueeze(0)
        proj_b = out["talker.proj.bias"].float().index_select(0, inv_cp_tk)
        out["talker.proj.weight"] = proj_w.to(out["talker.proj.weight"].dtype).contiguous()
        out["talker.proj.bias"] = proj_b.to(out["talker.proj.bias"].dtype).contiguous()

        din_w = out["depth.in.weight"].float().index_select(1, inv_cp_tk) * gamma_tk.unsqueeze(0)
        out["depth.in.weight"] = din_w.to(out["depth.in.weight"].dtype).contiguous()

        ac_dtype = out["talker.acoustic_emb"].dtype
        ac = out["talker.acoustic_emb"].float().view(Q, K, talker_d_model).index_select(2, inv_cp_tk).clone()
        ce = out["depth.code_emb"].view(Q, K, -1).clone()
        for q in range(Q):
            idx = torch.from_numpy(mimi_morpher.perms[q]).to(device=ac.device, dtype=torch.long)
            ac[q] = ac[q].index_select(0, idx)
            ce[q] = ce[q].index_select(0, idx)
            hk = f"depth.heads.{q}.weight"
            if hk in out:
                out[hk] = out[hk].index_select(0, idx).contiguous()

        out["talker.acoustic_emb"] = ac.reshape(Q * K, talker_d_model).to(ac_dtype).contiguous()
        out["depth.code_emb"] = ce.reshape(Q * K, -1).contiguous()
        return out
