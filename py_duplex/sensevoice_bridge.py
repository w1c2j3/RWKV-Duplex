"""Streaming 12.5Hz GPU SenseVoice Perception + Emotion + Continuous Soft-Semantic Bridge.

Directly feeds ANY `RWKV-Vibe/rwkv_lightning` (`RWKV_x070`) backbone — 2.9B (`C=2560`) or 7.2B (`C=4096`) —
with zero retraining by blending top-4 non-blank continuous CTC probabilities straight over `model.z['emb.weight']`:
  - 4-LFR (240ms) causal sliding-window lookahead (eliminates right-edge punctuation collapse!),
  - Lossless multi-LFR evaluation (1 or 2 newly matured 60ms LFR frames per 80ms step),
  - Preserves Chinese `?` / `,` cadence while suppressing silence-edge hallucinations,
  - Extracts real-time User Emotion (`HAPPY` / `SAD` / `ANGRY` / `NEUTRAL`) directly from SenseVoice prefix `x[1]`!
"""
from __future__ import annotations

import collections
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from train_py.models.sensevoice_encoder import _NativeSafetensorsSenseVoiceGPU, _load_minimal_safetensors
from train_py.run_local_hybrid_thinker import RWKVWorldTrieTokenizer

ROOT = Path(__file__).resolve().parent.parent

# SenseVoice tokens.txt special emotion IDs (verified from model.int8.onnx)
SV_EMOTION_IDS = {
    25001: "HAPPY",
    25002: "SAD",
    25003: "ANGRY",
    25004: "NEUTRAL",
    25005: "FEARFUL",
}


class StreamingSenseVoiceBridge:
    """Real-time 12.5Hz (80ms) GPU SenseVoice encoder with continuous soft-semantic RWKV-7 bridge."""

    def __init__(
        self,
        safetensors_path: str | Path = ROOT / "models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors",
        sv_tokens_path: str | Path = ROOT / "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt",
        rwkv_vocab_path: str | Path = ROOT / "src/rwkv/rwkv_vocab_v20230424.txt",
        device: str | torch.device = "cuda:0",
    ) -> None:
        self.device = torch.device(device)
        st_p = Path(safetensors_path)
        self.sv = _NativeSafetensorsSenseVoiceGPU(st_p, self.device, normalize_features=False)

        # Load ONLY the two CTC head tensors without duplicating all 924 encoder tensors in VRAM!
        import json, struct
        raw_bytes = st_p.read_bytes()
        (hdr_len,) = struct.unpack_from("<Q", raw_bytes, 0)
        hdr = json.loads(raw_bytes[8 : 8 + hdr_len].decode("utf-8"))
        base = 8 + hdr_len
        mv = memoryview(raw_bytes)
        def _load_one(key: str, td: torch.dtype) -> torch.Tensor:
            spec = hdr[key]
            s, e = int(spec["data_offsets"][0]), int(spec["data_offsets"][1])
            src_dt = torch.float16 if spec["dtype"] == "F16" else torch.float32
            t = torch.frombuffer(bytearray(mv[base + s : base + e]), dtype=src_dt).reshape(spec["shape"])
            return t.to(device=self.device, dtype=td).contiguous()
        self.ctc_w = _load_one("ctc.weight", torch.bfloat16)  # [25055, 512]
        self.ctc_b = _load_one("ctc.bias", torch.bfloat16)    # [25055]
        mv.release()
        del raw_bytes
        self.ctc_vocab = int(self.ctc_b.shape[0])

        # Build clean Chinese + English + digits + `？`/`，` LUT (blocking silence-edge `.` / `。` & Hangul/Kana)
        tok = RWKVWorldTrieTokenizer(str(rwkv_vocab_path))
        self.sv_id_to_str: Dict[int, str] = {}
        lut = np.zeros(self.ctc_vocab, dtype=np.int64)
        allowed = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9\s，？,?\-\x27\"%]+$")
        for line in Path(sv_tokens_path).read_text(encoding="utf-8").splitlines():
            p = line.rsplit(" ", 1)
            if len(p) != 2:
                continue
            sid = int(p[1])
            sstr = p[0]
            self.sv_id_to_str[sid] = sstr
            if sid == 0 or sid >= self.ctc_vocab or (sstr.startswith("<|") and sstr.endswith("|>")):
                continue
            clean = sstr.replace("\u2581", " ")
            if not clean.strip() or not allowed.match(clean):
                continue
            ids = tok.encode(clean)
            if ids:
                lut[sid] = int(ids[0])
        self.rwkv_lut = torch.from_numpy(lut).to(device=self.device, dtype=torch.long)

        # Precompute CPU/GPU constants for streaming 25ms/10ms Mel + LFR(7, 6)
        self.povey_win_cpu = self.sv.povey_window.float().cpu().numpy()
        self.mel_banks_t = self.sv.mel_banks.float().T.contiguous()  # [257, 80] on GPU
        self.cmvn_neg_mean = self.sv.cmvn_neg_mean.float()           # [560] on GPU
        self.cmvn_inv_std = self.sv.cmvn_inv_std.float()             # [560] on GPU
        self.max_keep = self.sv.left_ctx_lfr + 2                     # 42 LFR frames (~2.5s)
        self.lookahead_lfr = 4                                       # 240ms lookahead
        self._cuda_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None

        self.reset()

    def reset(self) -> None:
        self._pcm_tail = np.zeros(0, dtype=np.float32)
        self._prev_sample = 0.0
        self._mel_queue: collections.deque[torch.Tensor] = collections.deque()
        self._has_first_mel = False
        self._lfr_history: collections.deque[torch.Tensor] = collections.deque(maxlen=self.max_keep)
        self._turn_lfr: List[torch.Tensor] = []
        self._committed_turn_prefix: List[str] = []
        self._total_lfr = 0
        self._prev_ctc_top1 = 0
        self._active_countdown = 0
        self.last_emotion = "NEUTRAL"

    @torch.no_grad()
    def _push_pcm_extract_lfr(self, pcm_1280: np.ndarray) -> int:
        scaled = pcm_1280.astype(np.float32, copy=False) * 32768.0
        buf = np.concatenate([self._pcm_tail, scaled]) if len(self._pcm_tail) > 0 else scaled
        n_frames = (len(buf) - 400) // 160 + 1 if len(buf) >= 400 else 0
        if n_frames <= 0:
            self._pcm_tail = buf.copy()
            return 0

        # Vectorized frame extraction matching C++ SenseVoicePerceptionEncoder bit-for-bit
        frames = np.stack([buf[i * 160 : i * 160 + 400] for i in range(n_frames)], axis=0)  # [M, 400]
        means = frames.mean(axis=-1, keepdims=True)
        centered = frames - means
        prev_col = np.empty((n_frames, 1), dtype=np.float32)
        prev_col[0, 0] = self._prev_sample
        if n_frames > 1:
            prev_col[1:, 0] = centered[:-1, 159]
        self._prev_sample = float(centered[-1, 159])
        prev_all = np.concatenate([prev_col, centered[:, :-1]], axis=1)
        windowed = (centered - 0.97 * prev_all) * self.povey_win_cpu
        self._pcm_tail = buf[n_frames * 160 :].copy()

        win_t = torch.from_numpy(windowed).to(device=self.device, dtype=torch.float32)
        power = torch.fft.rfft(win_t, n=512, dim=-1).abs().pow(2)  # [M, 257]
        mels = (power @ self.mel_banks_t).clamp(min=1.1920929e-7).log()  # [M, 80]

        for i in range(n_frames):
            m = mels[i]
            if not self._has_first_mel:
                self._has_first_mel = True
                for _ in range(3):
                    self._mel_queue.append(m)
            self._mel_queue.append(m)

        newly = 0
        while len(self._mel_queue) >= 7:
            lfr = torch.cat([self._mel_queue[k] for k in range(7)], dim=0)  # [560]
            lfr = (lfr + self.cmvn_neg_mean) * self.cmvn_inv_std
            self._lfr_history.append(lfr)
            self._total_lfr += 1
            newly += 1
            for _ in range(6):
                self._mel_queue.popleft()
        return newly

    @torch.no_grad()
    def step(
        self,
        pcm_1280: np.ndarray,
        in_rms: float,
        rwkv_emb_table: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], str, str]:
        """Advances one 80ms frame.

        Returns:
          - `soft_embeds`: 0..2 continuous FP16/BF16 embeddings `[C]` blended from `rwkv_emb_table`
          - `heard_delta`: lightweight top-1 text trace (for real-time search intent detection only)
          - `emotion`: latest detected user emotion (`NEUTRAL` / `HAPPY` / `SAD` / `ANGRY`)
        """
        if self._cuda_stream is not None:
            with torch.cuda.stream(self._cuda_stream):
                res = self._step_inner(pcm_1280, in_rms, rwkv_emb_table)
            self._cuda_stream.synchronize()
            return res
        return self._step_inner(pcm_1280, in_rms, rwkv_emb_table)

    @torch.no_grad()
    def _step_inner(
        self,
        pcm_1280: np.ndarray,
        in_rms: float,
        rwkv_emb_table: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], str, str]:
        newly = self._push_pcm_extract_lfr(pcm_1280)
        if in_rms >= 0.006:
            if self._active_countdown <= 0 and not self._turn_lfr and len(self._lfr_history) > newly:
                # Keep 2-frame pre-roll before voice onset so initial consonant is never clipped
                hist_list = list(self._lfr_history)
                self._turn_lfr.extend(hist_list[max(0, len(hist_list) - newly - 2) : len(hist_list) - newly])
            self._active_countdown = 6  # 480ms tail guarantees 240ms lookahead always flushes!
        elif self._active_countdown > 0:
            self._active_countdown -= 1

        if newly > 0 and self._active_countdown > 0:
            hist_list = list(self._lfr_history)
            self._turn_lfr.extend(hist_list[-newly:])
            # For utterances longer than ~14s (240 LFR frames), commit a stable prefix chunk
            # and keep rolling tail frames so trailing corrections (e.g. "等等，换成重庆") are never dropped!
            if len(self._turn_lfr) >= 240:
                chunk_text = self._decode_lfr_frames_inner(self._turn_lfr[:180])
                if chunk_text:
                    self._committed_turn_prefix.append(chunk_text)
                self._turn_lfr = self._turn_lfr[160:]

        if newly <= 0 or self._total_lfr <= self.lookahead_lfr or self._active_countdown <= 0:
            if self._active_countdown <= 0:
                self._prev_ctc_top1 = 0
            return [], "", self.last_emotion

        lfr_stack = torch.stack(list(self._lfr_history), dim=0)  # [T_lfr, 560]
        seq = torch.cat([self.sv.query_prefix, lfr_stack], dim=0)[:64]
        L = int(seq.shape[0])
        inp = (seq * self.sv.xscale + self.sv.sinusoidal_pe[:L]).unsqueeze(0).to(torch.bfloat16)

        x = self.sv._run_block_batch(inp, self.sv.enc0, has_residual=False, valid_mask=None)
        for blk in self.sv.encoders:
            x = self.sv._run_block_batch(x, blk, has_residual=True, valid_mask=None)
        x = F.layer_norm(x, (512,), self.sv.after_norm_w, self.sv.after_norm_b, 1e-5)
        for blk in self.sv.tp_encoders:
            x = self.sv._run_block_batch(x, blk, has_residual=True, valid_mask=None)
        x = F.layer_norm(x, (512,), self.sv.tp_norm_w, self.sv.tp_norm_b, 1e-5)

        # Decode live user emotion from prefix position 1 (`x[0, 1]`)
        emo_logits = F.linear(x[0, 1], self.ctc_w, self.ctc_b)
        emo_scores = {emo: float(emo_logits[eid].item()) for eid, emo in SV_EMOTION_IDS.items()}
        best_emo = max(emo_scores, key=emo_scores.get)
        if best_emo != "NEUTRAL" and (emo_scores[best_emo] - emo_scores["NEUTRAL"]) > 4.2:
            self.last_emotion = best_emo

        # Evaluate all newly matured LFR frames in chronological order (1 or 2 per 80ms step!)
        n_eval = min(2, newly)
        positions = []
        for k in range(n_eval - 1, -1, -1):
            p = L - 1 - self.lookahead_lfr - k
            if p >= 4:
                positions.append(p)
        if not positions:
            return [], "", self.last_emotion

        h_rows = x[0, positions]  # [n_eval, 512]
        logits = F.linear(h_rows, self.ctc_w, self.ctc_b).float()  # [n_eval, 25055]
        probs = F.softmax(logits, dim=-1)
        topv, topi = torch.topk(probs, 4, dim=-1)  # [n_eval, 4]

        soft_embeds: List[torch.Tensor] = []
        heard_parts: List[str] = []
        emb_dtype = rwkv_emb_table.dtype if rwkv_emb_table is not None else torch.float16
        for r in range(len(positions)):
            top1_sv = int(topi[r, 0].item())
            if top1_sv == 0:
                self._prev_ctc_top1 = 0
                continue
            rids = self.rwkv_lut[topi[r]]  # [4]
            w = topv[r] * (rids > 0).float()
            mass = float(w.sum().item())
            if mass > 0.35 and top1_sv != self._prev_ctc_top1 and int(rids[0].item()) > 0:
                if rwkv_emb_table is not None:
                    w_norm = (w / mass).to(dtype=torch.float32)
                    e_blend = (rwkv_emb_table[rids].float() * w_norm.unsqueeze(-1)).sum(dim=0).to(dtype=emb_dtype)
                    soft_embeds.append(e_blend)
                else:
                    soft_embeds.append(torch.empty(0))
                s_tok = self.sv_id_to_str.get(top1_sv, "").replace("\u2581", " ")
                if s_tok:
                    heard_parts.append(s_tok)
            self._prev_ctc_top1 = top1_sv

        return soft_embeds, "".join(heard_parts), self.last_emotion

    @torch.no_grad()
    def _decode_lfr_frames_inner(self, frames: List[torch.Tensor]) -> str:
        if len(frames) < 2:
            return ""
        lfr_stack = torch.stack(frames, dim=0)
        seq = torch.cat([self.sv.query_prefix, lfr_stack], dim=0)
        L = int(seq.shape[0])
        pe = self.sv.sinusoidal_pe[:L]
        if L > self.sv.sinusoidal_pe.shape[0]:
            seq = seq[: self.sv.sinusoidal_pe.shape[0]]
            pe = self.sv.sinusoidal_pe
        inp = (seq * self.sv.xscale + pe).unsqueeze(0).to(torch.bfloat16)
        x = self.sv._run_block_batch(inp, self.sv.enc0, has_residual=False, valid_mask=None)
        for blk in self.sv.encoders:
            x = self.sv._run_block_batch(x, blk, has_residual=True, valid_mask=None)
        x = F.layer_norm(x, (512,), self.sv.after_norm_w, self.sv.after_norm_b, 1e-5)
        for blk in self.sv.tp_encoders:
            x = self.sv._run_block_batch(x, blk, has_residual=True, valid_mask=None)
        x = F.layer_norm(x, (512,), self.sv.tp_norm_w, self.sv.tp_norm_b, 1e-5)
        logits = F.linear(x[0, 4:], self.ctc_w, self.ctc_b)
        ids = torch.argmax(logits, dim=-1).tolist()
        out_parts: List[str] = []
        prev = 0
        for tid in ids:
            if tid != 0 and tid != prev:
                s = self.sv_id_to_str.get(int(tid), "").replace("\u2581", " ")
                if s and not (s.startswith("<|") and s.endswith("|>")):
                    out_parts.append(s)
            prev = tid
        return "".join(out_parts).strip()

    @torch.no_grad()
    def decode_utterance_text(self, clear: bool = True) -> str:
        """6ms full-context GPU SenseVoice pass over buffered turn LFR frames (with long-utterance prefix preservation)."""
        if not self._turn_lfr and not self._committed_turn_prefix:
            return ""
        frames = list(self._turn_lfr)
        prefix_parts = list(self._committed_turn_prefix)
        if clear:
            self._turn_lfr.clear()
            self._committed_turn_prefix.clear()

        def _run() -> str:
            tail_txt = self._decode_lfr_frames_inner(frames) if len(frames) >= 2 else ""
            if not prefix_parts:
                return tail_txt
            combined = "".join(prefix_parts)
            if tail_txt:
                # Deduplicate small overlap at chunk boundary (up to 4 chars)
                overlap = 0
                max_ov = min(4, len(combined), len(tail_txt))
                for k in range(max_ov, 0, -1):
                    if combined.endswith(tail_txt[:k]):
                        overlap = k
                        break
                combined = combined + tail_txt[overlap:]
            return combined.strip()

        if self._cuda_stream is not None:
            with torch.cuda.stream(self._cuda_stream):
                res = _run()
            self._cuda_stream.synchronize()
            return res
        return _run()
