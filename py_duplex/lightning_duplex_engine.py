"""PyTorch `RWKV-Vibe/rwkv_lightning` Hybrid Full-Duplex Core Engine.

Combines:
  1. `RWKV-Vibe/rwkv_lightning` (`RWKV_x070` FP16 or GemLite A16W8_INT8/FP8/INT4) accelerated via
     in-place CUDA Graph (`~40ms/tok` on WSL2 RTX 5070 Ti, `~8-10ms/tok` on native Linux 4090;
     plug-and-play across 2.9B locally and 7.2B on 4x4090!).
  2. `StreamingSenseVoiceBridge` (12.5Hz GPU SenseVoice with 240ms lookahead + continuous top-4
     soft-semantic embeddings directly into `RWKV_x070.z['emb.weight']` + live User Emotion).
  3. `AsyncSearchManager` (full-duplex non-blocking live weather / date / Wikipedia / DDG retrieval:
     speaks natural bridge phrase immediately while HTTP query runs in parallel!).
  4. `ExpressiveZipVoiceTTS` (5-emotion studio Nahida voice bank + full-sentence intonation arcs +
     zero-gap FIFO + 20ms barge-in fade-out!).
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
import threading
import time
import types
from concurrent.futures import Future
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
_LT_ROOT = ROOT / "third_party/rwkv_lightning"
if str(_LT_ROOT) not in sys.path:
    sys.path.insert(0, str(_LT_ROOT))

# Ensure ninja from .venv-export/bin is on PATH for torch cpp_extension
_VENV_BIN = str(ROOT / ".venv-export/bin")
if _VENV_BIN not in os.environ.get("PATH", ""):
    os.environ["PATH"] = _VENV_BIN + ":" + os.environ.get("PATH", "")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/rwkv_lt_ext")
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/zt_t")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

from train_py.run_local_hybrid_thinker import RWKVWorldTrieTokenizer

from py_duplex.async_search import AsyncSearchManager, SearchIntent, detect_search_intent
from py_duplex.dsh_live_tools import DshLiveToolExecutor
from py_duplex.dsh_voice_protocol import (
    DSH_STOP_TEXTS,
    POST_TOOL_REMINDER_VOICE,
    clean_chat_text,
    current_date_line,
    dsh_tool_response,
    parse_dsh_output,
    render_dsh_voice_system_prompt,
)
from py_duplex.sensevoice_bridge import StreamingSenseVoiceBridge
from py_duplex.tts_expressive import (
    ExpressiveQwen3TTS,
    ExpressiveQwen3VoiceCloneTTS,
    ExpressiveZipVoiceTTS,
    parse_emotion_and_clean,
)


EMOTION_ZH_MAP = {
    "HAPPY": "开心愉快",
    "SAD": "低落难过",
    "ANGRY": "焦急不满",
    "FEARFUL": "紧张担心",
    "NEUTRAL": "平静自然",
}

DEFAULT_PRIMER = (
    "User: 你是我的中文语音助手，我们像平时和朋友随口交流那样自然聊天就行。"
    "每次回复在最开头加一个语气标签（平时大多用 [自然]，确实合适时再用 [轻松]、[关切]、[认真]），"
    "然后直接用两三句简洁平实的日常口语回答。不要刻意卖萌、不要过度热情、不要使用夸张感叹词，"
    "少用感叹号、括号和破折号，不要分点列清单或输出表情符号和Markdown。\n\n"
    "Assistant: <think>\n</think>\n"
    "[自然]行，没问题。平时怎么聊就怎么来，你今天想聊点什么？\n\n"
    "User: 明天我要去上海出差，帮我看看穿什么合适？\n"
    "[系统实时联网检索结果：上海当前天气：多云，气温 8°C。明天：小雨，最低 5°C，最高 11°C。]\n\n"
    "Assistant: <think>\n</think>\n"
    "[自然]刚查了一下，明天上海有小雨，最低五度最高十一度，会有点湿冷。建议带件防风外套或者轻羽绒服，顺手带把伞就行。\n\n"
    "User: "
)

MARCH7TH_PRIMER = (
    "User: 你现在扮演《崩坏：星穹铁道》里的三月七，和我用中文实时语音聊天。"
    "保持三月七自然开朗、直爽热心、像熟朋友一样随口聊天的口吻，说话清楚顺口、不要过度夸张，不要分点列清单或输出表情符号、括号和破折号。"
    "每次回复开头先标一个语气标签（平时用 [自然] 或 [轻松]，提醒天气和照顾人时用 [关切]，解释问题时用 [认真]），然后直接用两三句自然顺口的中文口语回答我。\n\n"
    "Assistant: <think>\n</think>\n"
    "[自然]嗨，我是三月七。刚整理完今天拍的照片正好有空，你今天想先聊点啥？\n\n"
    "User: 明天我要去上海出差，帮我看看穿什么合适？\n"
    "[系统实时联网检索结果：上海当前天气：多云，气温 8°C。明天：小雨，最低 5°C，最高 11°C。]\n\n"
    "Assistant: <think>\n</think>\n"
    "[关切]刚帮你查了一下，上海明天有小雨，最低五度最高十一度，有点湿冷。出门记得穿件防风外套或者轻羽绒服，再顺手带把伞，别淋着了。\n\n"
    "User: "
)

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。？！!?])")


class PyTorchLightningDuplexEngine:
    """Full-Duplex 12.5Hz Voice Chat Engine built on `RWKV-Vibe/rwkv_lightning` (PyTorch)."""

    def __init__(
        self,
        model_path: str | Path = ROOT / "models/rwkv7-g1m-2.9b-gemlite-int8.pth",
        quant_mode: str = "gemlite",  # "gemlite" (3.3GB lossless INT8, 7.6ms/tok) | "fp16" (5.9GB)
        vocab_path: str | Path = ROOT / "src/rwkv/rwkv_vocab_v20230424.txt",
        sensevoice_st: str | Path = ROOT / "models/sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors",
        zipvoice_dir: str | Path = ROOT / "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia",
        nahida_dir: str | Path = ROOT / "models/datasets/cn_ref_candidates/nahida_full",
        tts_backend: str = "qwen3_clone",  # "qwen3_clone" (March 7th ICL) | "qwen3" (CustomVoice) | "zipvoice"
        tts_speaker: str = "Serena",
        persona: str = "march7th",         # "march7th" | "default"
        temperature: float = 0.65,
        top_p: float = 0.85,
        presence_penalty: float = 0.45,
        frequency_penalty: float = 0.45,
        barge_in_frames: int = 4,      # 320ms sustained foreground user speech -> stop Agent
        barge_in_rms: float = 0.030,
        end_of_turn_frames: int = 8,   # 640ms post-speech silence -> avoids comma premature jump-in
        enable_search: bool = True,
        native_dsh_tools: bool = False,  # True -> 2.9B natively emits DSH <tool_call> (zero regex router!)
        rwkv_base_url: str = "",         # e.g. "http://127.0.0.1:18430/v1" (SSH-forwarded BF16 2.9B server!)
        rwkv_api_key: str = "",
        rwkv_model_name: str = "rwkv7-g1m-2.9b-dsh-search-voice",
        device: str = "cuda:0",
    ) -> None:
        self.device = torch.device(device)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.presence_penalty = float(presence_penalty)
        self.frequency_penalty = float(frequency_penalty)
        self.barge_in_frames = int(barge_in_frames)
        self.barge_in_rms = float(barge_in_rms)
        self.end_of_turn_frames = int(end_of_turn_frames)
        self.enable_search = bool(enable_search)
        self.rwkv_base_url = str(rwkv_base_url or "").strip().rstrip("/")
        self.native_dsh_tools = bool(native_dsh_tools or self.rwkv_base_url)

        # 1. Tokenizer
        self.tok = RWKVWorldTrieTokenizer(str(vocab_path))
        self.id_to_bytes = self.tok.id_to_bytes
        self.to_assistant_ids = self.tok.encode(
            "\n\nAssistant: <think" if self.native_dsh_tools else "\n\nAssistant: <think>\n</think>\n"
        )
        self.to_user_ids = self.tok.encode("\n\nUser: ")
        self.to_user_interrupted_ids = self.tok.encode("。\n\nUser: ")

        self.persona = persona
        self._remote_client = None
        self._remote_session_id = f"voice2p9b-{int(time.time())}"
        self._remote_history: List[dict] = []
        self._remote_sys_entry: dict = {}
        self.model = None
        self.emb_table = None
        self.state: List[torch.Tensor] = []
        self._primer_state: List[torch.Tensor] = []
        self._last_clean_state: List[torch.Tensor] = []
        self._cg_graph: Optional[torch.cuda.CUDAGraph] = None
        self._cg_x_in: Optional[torch.Tensor] = None
        self._cg_logits_out: Optional[torch.Tensor] = None

        # 2. Either connect to remote lossless BF16 `rwkv_lighting_cuda` (zero local LLM VRAM!)
        #    OR load local PyTorch `RWKV_x070`
        self._remote_api_key = rwkv_api_key
        self._remote_model_name = rwkv_model_name
        self._remote_http: Optional[Any] = None
        self._pending_error: str = ""
        self._pending_turns: Dict[int, Dict[str, Any]] = {}
        self._pending_play_segments: collections.deque[Dict[str, Any]] = collections.deque()
        self.last_turn_metrics: Dict[str, Any] = {}
        if self.rwkv_base_url:
            import requests as _req

            self.quant_mode = "remote_bf16"
            self._remote_http = _req.Session()
            if rwkv_api_key:
                self._remote_http.headers["Authorization"] = f"Bearer {rwkv_api_key}"
            self._remote_http.headers["Content-Type"] = "application/json"
            self._remote_http.headers["x-rwkv-session-id"] = self._remote_session_id
            sys_prompt = render_dsh_voice_system_prompt(
                persona=persona,
                date_line=current_date_line(),
                thinking=True,
            )
            if not self.enable_search:
                sys_prompt += "\n当前联网搜索已关闭，禁止输出 <tool_call>，请直接用已有知识简短自然地回答用户。"
            self._remote_sys_entry = {"role": "system", "text": sys_prompt}
            # Auto-resolve active server model ID and prime exact `System: ...\n\nUser: ` prefix
            # into MI250 HBM2e PrefixCache (cuts every turn's TTFT from ~137ms down to ~9-16ms!).
            try:
                mr = self._remote_http.get(f"{self.rwkv_base_url}/models", timeout=5)
                if mr.status_code == 200:
                    mdata = mr.json().get("data") or []
                    if mdata and mdata[0].get("id"):
                        self._remote_model_name = str(mdata[0]["id"])
                exact_sys_prefix = f"System: {clean_chat_text(sys_prompt)}\n\nUser: "
                prime_payload: Dict[str, Any] = {
                    "contents": [exact_sys_prefix],
                    "max_tokens": 1,
                    "temperature": 0.01,
                    "top_k": 1,
                    "stream": False,
                }
                if self._remote_model_name:
                    prime_payload["model"] = self._remote_model_name
                self._remote_http.post(f"{self.rwkv_base_url}/batch/completions", json=prime_payload, timeout=15)
            except Exception:
                pass
        else:
            mp = str(model_path)
            mp_noext = mp[:-4] if mp.endswith(".pth") else mp
            self.quant_mode = quant_mode
            if quant_mode == "gemlite" or "gemlite" in Path(mp_noext).name.lower():
                from infer.rwkv_batch.rwkv7_w8a16_gemlite import RWKV_x070 as RWKVModelCls
                self.quant_mode = "gemlite"
            else:
                from infer.rwkv_batch.rwkv7 import RWKV_x070 as RWKVModelCls
                self.quant_mode = "fp16"

            args = types.SimpleNamespace(MODEL_NAME=mp_noext, vocab_size=65536)
            self.model = RWKVModelCls(args)
            self.emb_table = self.model.z["emb.weight"]  # [V, C] pre-LN0'd FP16 on CUDA!
            self.state = self.model.generate_zero_state(0)
            self._init_fast_step_graph()

            if self.native_dsh_tools:
                sys_prompt = render_dsh_voice_system_prompt(
                    persona=persona,
                    date_line=current_date_line(),
                    thinking=True,
                )
                if not self.enable_search:
                    sys_prompt += "\n当前联网搜索已关闭，禁止输出 <tool_call>，请直接用已有知识简短自然地回答用户。"
                primer_txt = f"System: {clean_chat_text(sys_prompt)}\n\nUser: "
            else:
                primer_txt = MARCH7TH_PRIMER if persona == "march7th" else DEFAULT_PRIMER
            self._primer_state = self._build_cached_primer_state(primer_txt)
            self._last_clean_state = [t.clone() for t in self._primer_state]
            torch.cuda.empty_cache()

        # 3. Perception (GPU SenseVoice 12.5Hz + Emotion + Continuous Soft-Semantic Bridge)
        self.perception = StreamingSenseVoiceBridge(
            safetensors_path=sensevoice_st,
            rwkv_vocab_path=vocab_path,
            device=self.device,
        )
        torch.cuda.empty_cache()

        # 4. Async Web Search & Real-Time Weather Runtime (plus DSH Live Tools for native 2.9B mode)
        self.search = AsyncSearchManager(max_workers=2)
        self.dsh_tools = DshLiveToolExecutor(max_workers=4) if self.native_dsh_tools else None
        self.last_turn_tool_calls: List[dict] = []
        self._slow_filler_delay_s = 1.6  # Only speak a filler if a tool call genuinely stalls >1.6s!
        self._slow_filler_idx = 0
        self._slow_fillers = (
            ("唔，我翻一下最新消息哦。", "neutral"),
            ("稍微等我两秒，我瞄一眼。", "happy"),
            ("让我看看那边现在什么情况。", "neutral"),
        )

        # Full-Duplex State Synchronization (initialized before GPU TTS so lock is shared safely)
        self._gpu_lock = threading.Lock()
        self._state_lock = threading.Lock()

        # 5. Expressive Multi-Emotion 24kHz Streaming TTS
        self.tts_backend = tts_backend
        if tts_backend == "qwen3_clone":
            _qwen3_local = Path("/home/chase/rwkv-speechchat-mi250/models/Qwen3-TTS-12Hz-1.7B-Base")
            _qwen3_model_id = os.environ.get("QWEN3_TTS_MODEL_DIR") or (
                str(_qwen3_local) if _qwen3_local.is_dir() else "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
            )
            self.tts = ExpressiveQwen3VoiceCloneTTS(
                model_id=_qwen3_model_id,
                language="Chinese",
                max_seq_len=384,
                gpu_lock=self._gpu_lock,
                device=str(self.device),
            )
        elif tts_backend == "qwen3":
            self.tts = ExpressiveQwen3TTS(
                model_id="Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
                speaker=tts_speaker,
                language="Chinese",
                max_seq_len=384,
                chunk_size=10,
                gpu_lock=self._gpu_lock,
                device=str(self.device),
            )
        else:
            self.tts = ExpressiveZipVoiceTTS(
                model_dir=zipvoice_dir,
                nahida_dir=nahida_dir,
                num_threads=8,
            )

        self._turn_epoch = 0
        self._gen_thread: Optional[threading.Thread] = None
        self._agent_generating = False
        self._agent_turn_open_in_rwkv = False
        self._pending_soft_embeds: collections.deque[torch.Tensor] = collections.deque()
        self._out_text_queue: collections.deque[str] = collections.deque()
        self._last_emotion = "neutral"
        self._prev_turn_head_ids: List[int] = []

        self.reset()

    @torch.no_grad()
    def _eager_one_fp16(self, x: torch.Tensor, state: List[torch.Tensor]) -> torch.Tensor:
        z = self.model.z
        C = self.model.n_embd
        H = self.model.n_head
        N = self.model.head_size
        el = state[2]
        v_first = torch.empty_like(x)
        for i in range(self.model.n_layer):
            bbb = f"blocks.{i}."
            att = bbb + "att."
            ffn = bbb + "ffn."
            xx = F.layer_norm(x, (C,), weight=z[bbb + "ln1.weight"], bias=z[bbb + "ln1.bias"])
            sx = state[0][i, 0] - xx
            state[0][i, 0] = xx
            xr = xx + sx * z[att + "x_r"]
            xw = xx + sx * z[att + "x_w"]
            xk = xx + sx * z[att + "x_k"]
            xv = xx + sx * z[att + "x_v"]
            xa = xx + sx * z[att + "x_a"]
            xg = xx + sx * z[att + "x_g"]
            r = F.linear(xr, z[att + "receptance.weight"])
            w = F.linear(torch.tanh(F.linear(xw, z[att + "w1"])), z[att + "w2"], bias=z[att + "w0"])
            k = F.linear(xk, z[att + "key.weight"])
            v = F.linear(xv, z[att + "value.weight"])
            a = torch.sigmoid(F.linear(F.linear(xa, z[att + "a1"]), z[att + "a2"], bias=z[att + "a0"]))
            g = F.linear(torch.sigmoid(F.linear(xg, z[att + "g1"])), z[att + "g2"])
            kk = F.normalize((k * z[att + "k_k"]).view(H, N), dim=-1, p=2.0).view(C)
            k = k * (1 + (a - 1) * z[att + "k_a"])
            if i == 0:
                v_first = v
            else:
                v = v + (v_first - v) * torch.sigmoid(
                    F.linear(F.linear(xv, z[att + "v1"]), z[att + "v2"], bias=z[att + "v0"])
                )
            y = torch.empty((C,), device=k.device, dtype=torch.half)
            torch.ops.rwkv7_state_fwd_fp16.forward_one(1, C, H, state[1][i], r, w, k, v, -kk, kk * a, y, el)
            yy = F.group_norm(
                y.view(1, C), num_groups=H, weight=z[att + "ln_x.weight"], bias=z[att + "ln_x.bias"], eps=64e-5
            ).view(C)
            yy = yy + ((r * k * z[att + "r_k"]).view(H, N).sum(dim=-1, keepdim=True) * v.view(H, N)).view(C)
            x = x + F.linear(yy * g, z[att + "output.weight"])
            xx = F.layer_norm(x, (C,), weight=z[bbb + "ln2.weight"], bias=z[bbb + "ln2.bias"])
            sx2 = state[0][i, 1] - xx
            state[0][i, 1] = xx
            k2 = torch.relu(F.linear(xx + sx2 * z[ffn + "x_k"], z[ffn + "key.weight"])) ** 2
            kv = torch.zeros((C,), device=k2.device, dtype=torch.half)
            torch.ops.rwkv7_state_fwd_fp16.spmv_forward(k2.size(0), C, k2, z[ffn + "value.weight"], kv)
            x = x + kv
        x = F.layer_norm(x, (C,), weight=z["ln_out.weight"], bias=z["ln_out.bias"])
        el += 1
        return F.linear(x, z["head.weight"])

    @torch.no_grad()
    def _init_fast_step_graph(self) -> None:
        # Capture static-address 1-step CUDA Graph directly on `self.state` for BOTH GemLite INT8 (7.6ms/tok!) & FP16!
        self._cg_x_in = self.emb_table[11].clone()
        step_fn = self._eager_one_fp16 if self.quant_mode == "fp16" else self.model.forward
        for _ in range(3):
            _ = step_fn(self._cg_x_in, self.state)
        torch.cuda.synchronize()
        self._cg_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._cg_graph):
            self._cg_logits_out = step_fn(self._cg_x_in, self.state)
        torch.cuda.synchronize()
        for t in self.state:
            t.zero_()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def _step_one_embed_locked(self, x_emb: torch.Tensor) -> torch.Tensor:
        if self._cg_graph is not None:
            assert self._cg_x_in is not None and self._cg_logits_out is not None
            self._cg_x_in.copy_(x_emb)
            self._cg_graph.replay()
            return self._cg_logits_out.detach().float().cpu()
        return self.model.forward(x_emb, self.state).detach().float().cpu()

    @torch.no_grad()
    def _step_one_token_locked(self, tok_id: int) -> torch.Tensor:
        return self._step_one_embed_locked(self.emb_table[tok_id])

    @torch.no_grad()
    def _prefill_tokens_locked(self, tok_ids: List[int]) -> torch.Tensor:
        if not tok_ids:
            return torch.zeros(self.model.args.vocab_size, dtype=torch.float32)
        if len(tok_ids) == 1:
            return self._step_one_token_locked(tok_ids[0])
        # For GemLite INT8, replaying the 7.6ms/tok CUDA Graph avoids 30s per-length Triton autotune stalls!
        if self._cg_graph is not None and self.quant_mode == "gemlite":
            out = None
            for tid in tok_ids:
                out = self._step_one_token_locked(tid)
            assert out is not None
            return out
        return self.model.forward(tok_ids, self.state).detach().float().cpu()

    @torch.no_grad()
    def _build_cached_primer_state(self, primer_text: str) -> List[torch.Tensor]:
        ids = self.tok.encode(primer_text)
        for t in self.state:
            t.zero_()
        _ = self._prefill_tokens_locked(ids)
        torch.cuda.synchronize()
        return [t.clone() for t in self.state]

    def _decode_tokens(self, ids: List[int]) -> str:
        return b"".join(self.id_to_bytes.get(int(i), b"") for i in ids).decode("utf-8", "replace")

    def _sample_next_token(
        self,
        logits_1d: torch.Tensor,
        counts: Dict[int, int],
        prev_tok: int,
        allow_end: bool,
    ) -> int:
        # Run sampling 100% on CPU (0.4ms) -> ZERO CUDA default-stream contention with Qwen3-TTS CUDA Graphs!
        lg = logits_1d.detach().float().cpu().clone()
        lg = torch.nan_to_num(lg, nan=-1.0e9, posinf=50.0, neginf=-1.0e9)
        lg[65530:] = -1.0e9
        if not allow_end:
            lg[0] = -1.0e9
            lg[11] = -1.0e9
            lg[261] = -1.0e9
        if counts:
            for tid, cnt in counts.items():
                if 0 < tid < lg.numel() and cnt > 0:
                    lg[tid] -= (self.presence_penalty + self.frequency_penalty * float(cnt))
        if 0 < prev_tok < lg.numel():
            lg[prev_tok] -= 2.0

        temp = max(0.05, self.temperature)
        probs = F.softmax(lg / temp, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
        p_sum = float(probs.sum().item())
        if p_sum <= 1e-8:
            return int(torch.argmax(lg[:65530]).item())
        probs = probs / p_sum
        sorted_p, sorted_i = torch.sort(probs, descending=True)
        cum_p = torch.cumsum(sorted_p, dim=-1)
        cum_prev = cum_p - sorted_p
        cutoff = cum_prev >= self.top_p
        cutoff[0] = False
        sorted_p[cutoff] = 0.0
        sorted_p = sorted_p / sorted_p.sum().clamp(min=1e-8)
        pick = int(torch.multinomial(sorted_p, 1).item())
        return int(sorted_i[pick].item())

    def _is_remote_backend(self) -> bool:
        return self._remote_http is not None

    def _stage_turn_segment_locked(
        self,
        epoch: int,
        user_payload: str,
        seg_text: str,
        seg_emotion: str,
    ) -> int:
        """Stages a generated spoken segment pending client playback confirmation (never commits unplayed text!)."""
        turn = self._pending_turns.get(epoch)
        if turn is None:
            turn = {
                "user_payload": user_payload,
                "segments": [],
                "played_indices": set(),
                "emotion": seg_emotion,
                "aborted": False,
                "committed_user": False,
                "assistant_entry": None,
            }
            self._pending_turns[epoch] = turn
            # Bound staged turn metadata
            if len(self._pending_turns) > 16:
                oldest = sorted(self._pending_turns.keys())[:-16]
                for k in oldest:
                    self._pending_turns.pop(k, None)
        seg_idx = len(turn["segments"])
        turn["segments"].append(seg_text)
        turn["emotion"] = seg_emotion
        self._pending_play_segments.append(
            {
                "turn_id": epoch,
                "seg_idx": seg_idx,
                "text": seg_text,
                "emotion": seg_emotion,
            }
        )
        return seg_idx

    def _abort_unplayed_turns_locked(self) -> None:
        for turn in self._pending_turns.values():
            turn["aborted"] = True
        self._pending_play_segments.clear()

    def confirm_played(self, turn_id: int, seg_idx: int) -> bool:
        """Commits a spoken segment to conversation history ONLY after playback is confirmed."""
        with self._state_lock:
            turn = self._pending_turns.get(int(turn_id))
            if turn is None or turn.get("aborted"):
                return False
            segs = turn["segments"]
            if seg_idx < 0 or seg_idx >= len(segs):
                return False
            turn["played_indices"].add(int(seg_idx))
            confirmed_body = "".join(segs[i] for i in sorted(turn["played_indices"]))
            tag_zh = {"neutral": "自然", "happy": "轻松", "warm": "关切", "serious": "认真"}.get(
                turn.get("emotion", "neutral"), "自然"
            )
            if not turn["committed_user"]:
                self._remote_history.append({"role": "user", "text": turn["user_payload"]})
                asst_entry = {"role": "assistant", "text": f"[{tag_zh}]{confirmed_body}"}
                self._remote_history.append(asst_entry)
                if len(self._remote_history) > 16:
                    del self._remote_history[:-16]
                turn["committed_user"] = True
                turn["assistant_entry"] = asst_entry
            else:
                turn["assistant_entry"]["text"] = f"[{tag_zh}]{confirmed_body}"
            return True

    def reset(self) -> None:
        with self._state_lock:
            self._turn_epoch += 1
            self._pending_error = ""
            self._pending_turns.clear()
            self._pending_play_segments.clear()
        if self._gen_thread is not None and self._gen_thread.is_alive():
            self._gen_thread.join(timeout=1.5)
        if self._primer_state:
            with self._gpu_lock:
                for dst, src in zip(self.state, self._primer_state):
                    dst.copy_(src)
                for dst, src in zip(self._last_clean_state, self._primer_state):
                    dst.copy_(src)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        self._remote_history.clear()
        self._remote_session_id = f"voice2p9b-{int(time.time() * 1000)}"
        if self._remote_http is not None:
            self._remote_http.headers["x-rwkv-session-id"] = self._remote_session_id
        self.perception.reset()
        self.tts.reset()
        with self._state_lock:
            self._agent_generating = False
            self._agent_turn_open_in_rwkv = False
            self._pending_soft_embeds.clear()
            self._out_text_queue.clear()
            self._turn_sem_spikes = 0
            self._turn_heard_parts: List[str] = []
            self._user_speech_frames = 0
            self._post_user_sil_frames = 0
            self._user_voice_streak = 0
            self._last_emotion = "neutral"
            self._prev_turn_head_ids = []
            self.last_turn_tool_calls = []

    def _decode_dsh_step_locked(
        self,
        logits: torch.Tensor,
        epoch: int,
        max_tokens: int = 240,
        temperature: float = 0.25,
    ) -> Tuple[str, str, Optional[str], bool]:
        """Decode one DSH `<think>...</think> (tool_call | spoken reply)` step under `_gpu_lock`."""
        old_temp = self.temperature
        counts: Dict[int, int] = {}
        prev_tok = -1
        out_ids: List[int] = []
        out_text = ""
        matched_stop: Optional[str] = None
        reason = "length"
        in_think = True
        try:
            for step_i in range(max_tokens):
                with self._state_lock:
                    if epoch != self._turn_epoch:
                        return out_text, "aborted", None, True
                # Keep <think> & <tool_call> JSON super crisp; slightly warmer once spoken prose begins
                if in_think and "</think>" in out_text:
                    in_think = False
                is_tool_zone = (not in_think) and ("<tool_call" in out_text[out_text.find("</think>"):])
                self.temperature = 0.15 if (in_think or is_tool_zone) else temperature
                nxt = self._sample_next_token(logits, counts, prev_tok, allow_end=(step_i >= 6 and not in_think))
                if nxt == 0:
                    reason = "stop"
                    break
                out_ids.append(nxt)
                counts[nxt] = counts.get(nxt, 0) + 1
                prev_tok = nxt
                out_text = self._decode_tokens(out_ids)
                hit_stop = None
                for s in DSH_STOP_TEXTS:
                    if s in out_text:
                        if s == "</tool_call>" and "</think>" not in out_text:
                            continue
                        hit_stop = s
                        break
                if hit_stop is not None:
                    matched_stop = hit_stop
                    reason = "stop"
                    break
                logits = self._step_one_token_locked(nxt)
        finally:
            self.temperature = old_temp
        return out_text, reason, matched_stop, False

    def _split_spoken_sentences(self, text: str, emotion: str) -> List[Tuple[str, str]]:
        """Clean any stray URL/Markdown and split into natural spoken sentences for TTS."""
        cleaned = re.sub(r"https?://\S+", "", text)
        cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
        cleaned = re.sub(r"\[S\d+\]|【S\d+】|[*_`#]", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if not cleaned:
            return []
        parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
        merged: List[Tuple[str, str]] = []
        buf = ""
        for p in parts:
            if buf and len(buf) + len(p) <= 44:
                buf += p
            elif buf:
                merged.append((buf, emotion))
                buf = p
            else:
                buf = p
        if buf:
            merged.append((buf, emotion))
        return merged

    def _stream_remote_dsh_step(
        self,
        prompt: str,
        epoch: int,
        *,
        max_tokens: int = 260,
        temperature: float = 0.55,
        on_clause: Optional[Any] = None,
    ) -> Tuple[str, str, Optional[str], Dict[str, Any]]:
        """Token-by-token SSE streaming continuation against `rwkv_lighting_cuda /v1/batch/completions`.

        Streams clauses straight to TTS the instant `</think>` closes and the first Chinese clause finishes,
        while aborting immediately if `epoch != self._turn_epoch` (barge-in).
        """
        assert self._remote_http is not None
        url = f"{self.rwkv_base_url}/batch/completions"
        payload: Dict[str, Any] = {
            "contents": [prompt],
            "stream": True,
            "max_tokens": int(max_tokens),
            "temperature": max(0.01, float(temperature)),
            "top_p": 0.9,
            "top_k": 50,
            "alpha_presence": 0.2,
            "alpha_frequency": 0.2,
            "alpha_decay": 0.996,
            "stop": list(DSH_STOP_TEXTS),
            "chunk_size": 1,
        }
        if self._remote_model_name:
            payload["model"] = self._remote_model_name

        t0 = time.perf_counter()
        ttft_ms: Optional[float] = None
        first_clause_ms: Optional[float] = None
        chunks: List[str] = []
        finish_reason = "stop"
        matched_stop: Optional[str] = None
        aborted = False

        # Incremental post-</think> clause emitter
        think_closed = False
        is_tool_stream = False
        spoken_buf = ""
        detected_emotion = "neutral"
        tag_parsed = False
        emitted_clauses = 0

        def _flush_clauses(final: bool = False) -> None:
            nonlocal spoken_buf, detected_emotion, tag_parsed, first_clause_ms, emitted_clauses
            if is_tool_stream or on_clause is None:
                return
            if not tag_parsed:
                s = spoken_buf.lstrip()
                if not s:
                    return
                if s.startswith("<"):
                    # Tool call (<tool_call>...) — never speak!
                    return
                if s.startswith("["):
                    close_i = s.find("]")
                    if close_i < 0 and not final and len(s) < 10:
                        return  # Wait for tone tag closing bracket
                    if close_i > 0:
                        emo, rest = parse_emotion_and_clean(s, default_emotion="neutral")
                        detected_emotion = emo
                        spoken_buf = rest
                        tag_parsed = True
                    else:
                        tag_parsed = True
                else:
                    tag_parsed = True

            if final:
                rem = spoken_buf.strip()
                spoken_buf = ""
                if rem:
                    if first_clause_ms is None:
                        first_clause_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    emitted_clauses += 1
                    on_clause(rem, detected_emotion)
                return

            # Emit first clause early (>=10 chars at comma/period) for lowest TTFA; subsequent at sentence ends or >=22 chars
            min_len = 10 if emitted_clauses == 0 else 22
            punct_re = re.compile(r"[。！？!?；;，,]") if emitted_clauses == 0 else re.compile(r"[。！？!?；;]")
            while len(spoken_buf) >= min_len:
                m = punct_re.search(spoken_buf, pos=min_len - 1)
                if not m:
                    break
                cut = m.end()
                piece = spoken_buf[:cut].strip()
                spoken_buf = spoken_buf[cut:].lstrip()
                if piece:
                    if first_clause_ms is None:
                        first_clause_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    emitted_clauses += 1
                    on_clause(piece, detected_emotion)
                    min_len = 22
                    punct_re = re.compile(r"[。！？!?；;]")

        with self._remote_http.post(url, json=payload, stream=True, timeout=60.0) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                with self._state_lock:
                    if epoch != self._turn_epoch:
                        aborted = True
                        break
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue
                choices = ev.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = str(c0["finish_reason"])
                if c0.get("matched_stop"):
                    matched_stop = str(c0["matched_stop"])
                delta = c0.get("delta") or {}
                piece = str(delta.get("content") or c0.get("text") or "")
                if not piece:
                    continue
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                chunks.append(piece)

                # Track </think> transition cleanly across chunk boundaries
                if not think_closed:
                    acc = "".join(chunks)
                    end_idx = acc.find("</think>")
                    if end_idx >= 0:
                        think_closed = True
                        after = acc[end_idx + len("</think>") :]
                        if "<tool_call" in after or after.lstrip().startswith("<"):
                            is_tool_stream = True
                        else:
                            spoken_buf = after
                            _flush_clauses(final=False)
                else:
                    if not is_tool_stream:
                        if "<tool_call" in (spoken_buf + piece):
                            is_tool_stream = True
                        else:
                            spoken_buf += piece
                            if not tag_parsed and spoken_buf.lstrip().startswith("<"):
                                is_tool_stream = True
                            else:
                                _flush_clauses(final=False)

        if not aborted and think_closed and not is_tool_stream:
            _flush_clauses(final=True)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        raw_text = "".join(chunks)
        meta = {
            "ttft_ms": ttft_ms or total_ms,
            "first_clause_ms": first_clause_ms,
            "total_ms": total_ms,
            "aborted": aborted,
            "emitted_clauses": emitted_clauses,
            "detected_emotion": detected_emotion,
            "chars": len(raw_text),
        }
        return raw_text, finish_reason, matched_stop, meta

    def _generate_remote_dsh_worker(
        self,
        epoch: int,
        heard_text: str,
        user_emotion: str,
    ) -> None:
        """Remote lossless BF16 2.9B (`rwkv_lighting_cuda` HIP/CUDA) SSE-streaming DSH tool-calling + voice worker."""
        assert self._remote_http is not None and self.dsh_tools is not None
        from py_duplex.dsh_voice_protocol import dsh_record_tool_call, render_dsh_prompt

        try:
            t_turn0 = time.perf_counter()
            user_payload = clean_chat_text(heard_text)
            if not user_payload:
                return
            if user_emotion != "NEUTRAL":
                user_payload += f"\n[用户当前语气：{EMOTION_ZH_MAP.get(user_emotion, '平静自然')}]"

            # Keep last 8 conversation turns cleanly in memory (O(1) Prefix Cache on remote Lightning!)
            entries: List[dict] = [self._remote_sys_entry, *self._remote_history[-16:], {"role": "user", "text": user_payload}]
            turn_tools: List[dict] = []
            bridge_spoken = False
            final_reply_text = ""
            streamed_any_clause = False
            first_clause_turn_ms: Optional[float] = None
            hop_metrics: List[Dict[str, Any]] = []
            tool_total_ms = 0.0

            def _on_stream_clause(clause_txt: str, clause_emo: str) -> None:
                nonlocal streamed_any_clause, first_clause_turn_ms
                with self._state_lock:
                    if epoch != self._turn_epoch:
                        return
                    self._stage_turn_segment_locked(epoch, user_payload, clause_txt, clause_emo)
                streamed_any_clause = True
                if first_clause_turn_ms is None:
                    first_clause_turn_ms = round((time.perf_counter() - t_turn0) * 1000.0, 1)
                self.tts.enqueue_sentence(clause_txt, emotion=clause_emo)

            for hop in range(3):
                with self._state_lock:
                    if epoch != self._turn_epoch:
                        return
                prompt = render_dsh_prompt(entries, thinking=True, generation=True)
                raw, reason, matched_stop, hmeta = self._stream_remote_dsh_step(
                    prompt,
                    epoch,
                    max_tokens=280 if hop == 0 else 220,
                    temperature=0.55,
                    on_clause=_on_stream_clause,
                )
                hop_metrics.append({"hop": hop + 1, **hmeta})
                if hmeta.get("aborted"):
                    return
                with self._state_lock:
                    if epoch != self._turn_epoch:
                        return

                parsed = parse_dsh_output(
                    raw,
                    thinking=True,
                    finish_reason=reason,
                    matched_stop=matched_stop,
                )

                if parsed["kind"] == "tool" and hop < 2 and self.enable_search:
                    t_name = parsed["name"]
                    t_args = parsed["args"]
                    filler_timer: Optional[threading.Timer] = None
                    if not bridge_spoken and self._slow_filler_delay_s > 0:
                        def _emit_slow_filler() -> None:
                            nonlocal bridge_spoken
                            with self._state_lock:
                                if epoch != self._turn_epoch or bridge_spoken:
                                    return
                                bridge_spoken = True
                                phrase, f_emo = self._slow_fillers[self._slow_filler_idx % len(self._slow_fillers)]
                                self._slow_filler_idx += 1
                                self._out_text_queue.append(phrase)
                            self.tts.enqueue_sentence(phrase, emotion=f_emo)

                        filler_timer = threading.Timer(self._slow_filler_delay_s, _emit_slow_filler)
                        filler_timer.daemon = True
                        filler_timer.start()

                    try:
                        obs_text, ok, meta = self.dsh_tools.execute(
                            t_name,
                            t_args,
                            ori_question=heard_text,
                            voice_mode=True,
                        )
                    finally:
                        if filler_timer is not None:
                            filler_timer.cancel()
                    tool_total_ms += float(meta.get("ms") or 0.0)
                    turn_tools.append({"hop": hop + 1, "name": t_name, "args": t_args, "ok": ok, "meta": meta})
                    with self._state_lock:
                        if epoch != self._turn_epoch:
                            return
                        self.last_turn_tool_calls = list(turn_tools)

                    entries.append({"role": "assistant", "text": dsh_record_tool_call(t_name, t_args)})
                    entries.append({"role": "user", "text": dsh_tool_response(t_name, ok, obs_text)})
                    entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
                    continue

                if parsed["kind"] == "tool" and not self.enable_search:
                    final_reply_text = "[自然]当前联网搜索已关闭，我暂时无法查询实时信息，你可以直接告诉我相关内容或开启联网后再试。"
                    break

                if parsed["kind"] == "final":
                    final_reply_text = parsed["text"]
                    break
                if parsed["kind"] == "no_tool" and parsed.get("reason"):
                    final_reply_text = parsed["reason"]
                    break
                tail = raw.rsplit("</think>", 1)[-1] if "</think>" in raw else ""
                if tail.strip() and "<tool_call" not in tail:
                    final_reply_text = tail.strip()
                break

            with self._state_lock:
                if epoch != self._turn_epoch:
                    return
            if not final_reply_text.strip():
                final_reply_text = "[自然]抱歉，刚才没能整理出有效回复，你可以再说一遍吗？"

            final_emotion, clean_body = parse_emotion_and_clean(final_reply_text, default_emotion="neutral")
            sentences = self._split_spoken_sentences(clean_body, final_emotion)
            if not sentences:
                return

            with self._state_lock:
                if epoch != self._turn_epoch:
                    return
                self._last_emotion = final_emotion
                self.last_turn_tool_calls = list(turn_tools)
                self.last_turn_metrics = {
                    "turn_total_llm_tool_ms": round((time.perf_counter() - t_turn0) * 1000.0, 1),
                    "first_clause_ms": first_clause_turn_ms,
                    "tool_ms": round(tool_total_ms, 1),
                    "streamed_tts": streamed_any_clause,
                    "hops": hop_metrics,
                }
                if not streamed_any_clause:
                    for sent_txt, sent_emo in sentences:
                        self._stage_turn_segment_locked(epoch, user_payload, sent_txt, sent_emo)
                self._out_text_queue.append(clean_body)

            # Only enqueue sentences here if they were NOT already streamed incrementally during SSE!
            if not streamed_any_clause:
                for sent_txt, sent_emo in sentences:
                    self.tts.enqueue_sentence(sent_txt, emotion=sent_emo)
        except Exception as exc:
            print(f"[v3-remote-dsh] generation error: {exc!r}", file=sys.stderr, flush=True)
            with self._state_lock:
                if epoch == self._turn_epoch:
                    self._pending_error = f"远端生成失败: {exc}"
        finally:
            with self._state_lock:
                if epoch == self._turn_epoch:
                    self._agent_generating = False

    def _generate_native_dsh_worker(
        self,
        epoch: int,
        heard_text: str,
        user_emotion: str,
    ) -> None:
        """Unified 2.9B native DSH tool-calling + March 7th spoken reply worker (zero regex router!)."""
        assert self.dsh_tools is not None
        try:
            user_payload = clean_chat_text(heard_text)
            if not user_payload:
                return
            if user_emotion != "NEUTRAL":
                user_payload += f"\n[用户当前语气：{EMOTION_ZH_MAP.get(user_emotion, '平静自然')}]"

            turn_tools: List[dict] = []
            bridge_spoken = False
            final_reply_text = ""
            final_emotion = "neutral"

            # 1. Start from spotless committed multi-turn O(1) state and prefill exact user utterance
            with self._gpu_lock:
                with self._state_lock:
                    if epoch != self._turn_epoch:
                        return
                    self._pending_soft_embeds.clear()
                    self._agent_turn_open_in_rwkv = True
                for dst, src in zip(self.state, self._last_clean_state):
                    dst.copy_(src)
                logits = self._prefill_tokens_locked(self.tok.encode(user_payload) + self.to_assistant_ids)

            # 2. Multi-step DSH loop (max 2 tool hops for snappy real-time voice latency)
            for hop in range(3):
                with self._gpu_lock:
                    with self._state_lock:
                        if epoch != self._turn_epoch:
                            return
                    raw, reason, matched_stop, aborted = self._decode_dsh_step_locked(
                        logits,
                        epoch,
                        max_tokens=240 if hop == 0 else 200,
                        temperature=0.55,
                    )
                    if aborted:
                        return

                parsed = parse_dsh_output(
                    raw,
                    thinking=True,
                    finish_reason=reason,
                    matched_stop=matched_stop,
                )

                if parsed["kind"] == "tool" and hop < 2 and self.enable_search:
                    t_name = parsed["name"]
                    t_args = parsed["args"]
                    filler_timer: Optional[threading.Timer] = None
                    if not bridge_spoken and self._slow_filler_delay_s > 0:
                        def _emit_slow_filler_local() -> None:
                            nonlocal bridge_spoken
                            with self._state_lock:
                                if epoch != self._turn_epoch or bridge_spoken:
                                    return
                                bridge_spoken = True
                                phrase, f_emo = self._slow_fillers[self._slow_filler_idx % len(self._slow_fillers)]
                                self._slow_filler_idx += 1
                                self._out_text_queue.append(phrase)
                            self.tts.enqueue_sentence(phrase, emotion=f_emo)

                        filler_timer = threading.Timer(self._slow_filler_delay_s, _emit_slow_filler_local)
                        filler_timer.daemon = True
                        filler_timer.start()

                    try:
                        obs_text, ok, meta = self.dsh_tools.execute(
                            t_name,
                            t_args,
                            ori_question=heard_text,
                            voice_mode=True,
                        )
                    finally:
                        if filler_timer is not None:
                            filler_timer.cancel()
                    turn_tools.append({"hop": hop + 1, "name": t_name, "args": t_args, "ok": ok, "meta": meta})
                    with self._state_lock:
                        if epoch != self._turn_epoch:
                            return
                        self.last_turn_tool_calls = list(turn_tools)

                    # Feed <tool_response> back into the EXACT SAME 2.9B O(1) RNN state!
                    tool_turn_str = (
                        f"\n\nUser: {dsh_tool_response(t_name, ok, obs_text)}\n\n"
                        f"User: {POST_TOOL_REMINDER_VOICE}\n\n"
                        f"Assistant: <think"
                    )
                    with self._gpu_lock:
                        with self._state_lock:
                            if epoch != self._turn_epoch:
                                return
                        logits = self._prefill_tokens_locked(self.tok.encode(tool_turn_str))
                    continue

                if parsed["kind"] == "tool" and not self.enable_search:
                    final_reply_text = "[自然]当前联网搜索已关闭，我暂时无法查询实时信息，你可以直接告诉我相关内容或开启联网后再试。"
                    break

                if parsed["kind"] == "final":
                    final_reply_text = parsed["text"]
                    break
                if parsed["kind"] == "no_tool" and parsed.get("reason"):
                    final_reply_text = parsed["reason"]
                    break
                # Fallback salvage if <think> hit length limit
                tail = raw.rsplit("</think>", 1)[-1] if "</think>" in raw else ""
                if tail.strip() and "<tool_call" not in tail:
                    final_reply_text = tail.strip()
                break

            with self._state_lock:
                if epoch != self._turn_epoch:
                    return
            if not final_reply_text.strip():
                final_reply_text = "[自然]抱歉，刚才没能整理出有效回复，你可以再说一遍吗？"

            final_emotion, clean_body = parse_emotion_and_clean(final_reply_text, default_emotion="neutral")
            sentences = self._split_spoken_sentences(clean_body, final_emotion)
            if not sentences:
                return

            # 3. Commit clean multi-turn state (User + clean Assistant spoken reply + `\n\nUser: `)
            with self._gpu_lock:
                with self._state_lock:
                    if epoch != self._turn_epoch:
                        return
                    self._last_emotion = final_emotion
                    self.last_turn_tool_calls = list(turn_tools)
                # Ensure state ends right at `\n\nUser: ` for the next turn
                for dst, src in zip(self.state, self._last_clean_state):
                    dst.copy_(src)
                committed = (
                    f"{user_payload}\n\n"
                    f"Assistant: <think></think>[{final_emotion if final_emotion in ('自然','轻松','关切','认真') else '自然'}]{clean_body}\n\n"
                    f"User: "
                )
                self._prefill_tokens_locked(self.tok.encode(committed))
                for dst, src in zip(self._last_clean_state, self.state):
                    dst.copy_(src)
                with self._state_lock:
                    self._agent_turn_open_in_rwkv = False
                    self._out_text_queue.append(clean_body)

            # 4. Enqueue spoken sentences to March 7th Qwen3-TTS AFTER releasing `_gpu_lock`!
            with self._state_lock:
                still_active = (epoch == self._turn_epoch)
            if still_active:
                for sent_txt, sent_emo in sentences:
                    self.tts.enqueue_sentence(sent_txt, emotion=sent_emo)
        finally:
            with self._state_lock:
                if epoch == self._turn_epoch:
                    self._agent_generating = False

    def _generate_reply_worker(
        self,
        epoch: int,
        heard_text: str,
        user_emotion: str,
        intent: Optional[SearchIntent],
        search_future: Optional[Future[str]],
    ) -> None:
        try:
            # 1. If async live retrieval was dispatched, wait for result FIRST (while bridge phrase is playing!)
            search_result = ""
            if search_future is not None:
                try:
                    search_result = search_future.result(timeout=6.0)
                except Exception:
                    search_result = ""
                with self._state_lock:
                    if epoch != self._turn_epoch:
                        return

            # 2. Build clean context transition into RWKV-7 (inject live retrieval + non-neutral user emotion!)
            extra_ctx = ""
            if user_emotion != "NEUTRAL":
                extra_ctx += f"\n[用户当前语气：{EMOTION_ZH_MAP.get(user_emotion, '平静自然')}]"
            if search_result:
                if intent is not None and intent.kind == "weather":
                    extra_ctx += f"\n[系统实时联网结果：{search_result} 请直接把查到的最新天气、具体温度和是否需要带伞用轻松自然的口语告诉用户。]"
                else:
                    extra_ctx += f"\n[系统实时联网结果（针对“{heard_text}”）：{search_result} 请直接基于以上真实检索内容，用轻松自然的口语向用户简短介绍并回答。]"

            trans_ids = (self.tok.encode(extra_ctx) if extra_ctx else []) + self.to_assistant_ids

            # 3. Run the ENTIRE RWKV-7 reply burst (~0.35s at 7ms/tok!) under a SINGLE `_gpu_lock` hold:
            #    - Zero lock ping-pong with Qwen3-TTS!
            #    - Zero inter-sentence silence gaps (Sentence 2 starts synthesizing while Sentence 1 plays!)
            #    - Cleanly closes `\n\nUser: ` in <0.4s before TTS even finishes Sentence 1!
            sentences_to_speak: List[Tuple[str, str]] = []
            with self._gpu_lock:
                with self._state_lock:
                    if epoch != self._turn_epoch:
                        return
                    need_close = self._agent_turn_open_in_rwkv
                    if need_close:
                        self._agent_turn_open_in_rwkv = False
                    pending_embs = list(self._pending_soft_embeds)
                    self._pending_soft_embeds.clear()

                if need_close:
                    self._prefill_tokens_locked(self.to_user_interrupted_ids)
                for emb in pending_embs:
                    self._step_one_embed_locked(emb)

                with self._state_lock:
                    if epoch != self._turn_epoch:
                        return
                    self._agent_turn_open_in_rwkv = True
                logits = self._prefill_tokens_locked(trans_ids)

                counts: Dict[int, int] = {}
                # Mild cross-turn anti-loop guard on previous turn's opening tokens
                for prev_tid in self._prev_turn_head_ids:
                    counts[prev_tid] = counts.get(prev_tid, 0) + 1
                gen_head_ids: List[int] = []
                prev_tok = -1
                pending_clause = ""
                current_emo = "neutral"
                tag_resolved = False
                sent_count = 0
                max_tokens = 104

                for step_i in range(max_tokens):
                    with self._state_lock:
                        if epoch != self._turn_epoch:
                            return

                    nxt = self._sample_next_token(logits, counts, prev_tok, allow_end=(step_i >= 10))
                    if nxt in (0, 261):
                        break
                    if nxt == 11:
                        if sent_count >= 1 and step_i >= 24:
                            break
                        logits = self._step_one_token_locked(nxt)
                        prev_tok = nxt
                        if pending_clause and pending_clause[-1] not in "，。？！!?：":
                            pending_clause += "，"
                        continue

                    counts[nxt] = counts.get(nxt, 0) + 1
                    if tag_resolved and len(gen_head_ids) < 12:
                        gen_head_ids.append(nxt)
                    prev_tok = nxt
                    piece = self._decode_tokens([nxt])
                    pending_clause += piece

                    if not tag_resolved:
                        if "]" in pending_clause or len(pending_clause) >= 6:
                            emo, cleaned_head = parse_emotion_and_clean(pending_clause, default_emotion="neutral")
                            current_emo = emo
                            self._last_emotion = emo
                            pending_clause = cleaned_head
                            tag_resolved = True
                            if pending_clause:
                                with self._state_lock:
                                    self._out_text_queue.append(pending_clause)
                    else:
                        vis = piece.replace("*", "").replace("#", "")
                        if vis:
                            with self._state_lock:
                                self._out_text_queue.append(vis)

                    if tag_resolved:
                        # Keep full natural sentences intact so TTS preserves smooth Mandarin intonation arcs
                        # (avoid mid-sentence comma chops that reset pitch every 10 chars!)
                        if pending_clause.endswith(("。", "！", "？", "!", "?")) and len(pending_clause.strip()) >= 4:
                            sentences_to_speak.append((pending_clause, current_emo))
                            pending_clause = ""
                            sent_count += 1
                            if sent_count >= 3 or (sent_count >= 2 and step_i >= 46):
                                break
                        elif len(pending_clause) >= 42 and pending_clause.endswith(("，", "；", ",", ";")):
                            sentences_to_speak.append((pending_clause, current_emo))
                            pending_clause = ""

                    logits = self._step_one_token_locked(nxt)

                # Flush trailing complete fragment only (never speak a tiny cutoff stub)
                if pending_clause.strip():
                    emo, clean_tail = parse_emotion_and_clean(pending_clause, default_emotion=current_emo)
                    if clean_tail and (len(clean_tail) >= 10 or sent_count == 0):
                        if not tag_resolved:
                            with self._state_lock:
                                self._out_text_queue.append(clean_tail)
                        sentences_to_speak.append((clean_tail, emo))

                if gen_head_ids:
                    self._prev_turn_head_ids = gen_head_ids

                # Close Assistant turn immediately inside the same lock -> spotless O(1) state for next User turn!
                with self._state_lock:
                    if epoch == self._turn_epoch and self._agent_turn_open_in_rwkv:
                        self._prefill_tokens_locked(self.to_user_ids)
                        self._agent_turn_open_in_rwkv = False

            # 4. Enqueue ALL sentences into ExpressiveQwen3TTS AFTER releasing `_gpu_lock`!
            with self._state_lock:
                still_active = (epoch == self._turn_epoch)
            if still_active:
                for sent_txt, sent_emo in sentences_to_speak:
                    self.tts.enqueue_sentence(sent_txt, emotion=sent_emo)
        finally:
            with self._state_lock:
                if epoch == self._turn_epoch:
                    self._agent_generating = False

    def step_frame_80ms(self, pcm_1280: np.ndarray | List[float]) -> Tuple[dict, np.ndarray]:
        """Advances exact 12.5 Hz (80ms) lockstep full-duplex frame. Never blocks on generation/search!"""
        t0 = time.perf_counter()
        arr = np.asarray(pcm_1280, dtype=np.float32)
        if arr.shape[0] != 1280:
            padded = np.zeros(1280, dtype=np.float32)
            padded[: min(1280, arr.shape[0])] = arr[:1280]
            arr = padded

        in_rms = float(np.sqrt(np.mean(arr * arr)))

        # 1. Always run GPU SenseVoice streaming perception (keeps 240ms sliding window continuous!)
        soft_embs, heard_delta, user_emo = self.perception.step(arr, in_rms, self.emb_table)

        # 2. Full-duplex VAD, short-command support, and <= 320ms capped barge-in!
        _SHORT_COMMANDS = {
            "好", "好的", "嗯", "对", "是的", "行", "可以", "停", "停止", "算了",
            "别说了", "打住", "继续", "接着说", "不", "不对", "不是", "换", "取消",
            "谢谢", "再见", "ok", "yes", "no", "stop",
        }
        _IMMEDIATE_STOP_CUES = ("停", "停止", "别说了", "打住", "不对", "等等", "等一下", "换成")
        barged_in = False
        with self._state_lock:
            if in_rms >= 0.010:
                self._user_speech_frames += 1
                self._post_user_sil_frames = 0
            elif not self._agent_generating and (self._turn_sem_spikes >= 1 or self._user_speech_frames >= 2):
                self._post_user_sil_frames += 1

            # Explicit stop cue while speaking triggers immediate barge-in
            stop_cue_hit = bool(
                (self._agent_generating or self.tts.is_active())
                and heard_delta
                and any(cue in heard_delta for cue in _IMMEDIATE_STOP_CUES)
            )
            if self.barge_in_frames > 0:
                if in_rms >= self.barge_in_rms:
                    self._user_voice_streak = min(self.barge_in_frames, self._user_voice_streak + 1)
                else:
                    self._user_voice_streak = max(0, self._user_voice_streak - 1)
                if self._user_voice_streak >= self.barge_in_frames or stop_cue_hit:
                    barged_in = True
                    if self._agent_generating or self.tts.is_active():
                        self._turn_epoch += 1
                        self._agent_generating = False
                        self._out_text_queue.clear()
                        self._abort_unplayed_turns_locked()
                        self.tts.request_barge_in()

            # Buffer incoming continuous soft-semantic user embeddings (legacy soft-embed mode only;
            # native DSH / remote modes only need the semantic spike count).
            if not self._agent_generating:
                if self.native_dsh_tools or self._is_remote_backend():
                    self._turn_sem_spikes += len(soft_embs)
                else:
                    for e in soft_embs:
                        self._pending_soft_embeds.append(e)
                        self._turn_sem_spikes += 1
                if heard_delta:
                    self._turn_heard_parts.append(heard_delta)

        # 3. Non-blocking feed of 1 continuous soft-semantic embedding into RWKV-7 (legacy soft-embed mode)
        if not self.native_dsh_tools and self._gpu_lock.acquire(blocking=False):
            try:
                emb_to_feed: Optional[torch.Tensor] = None
                need_close = False
                with self._state_lock:
                    if not self._agent_generating and self._pending_soft_embeds:
                        emb_to_feed = self._pending_soft_embeds.popleft()
                        if self._agent_turn_open_in_rwkv:
                            need_close = True
                            self._agent_turn_open_in_rwkv = False
                if emb_to_feed is not None:
                    if need_close:
                        self._prefill_tokens_locked(self.to_user_interrupted_ids)
                    self._step_one_embed_locked(emb_to_feed)
            finally:
                self._gpu_lock.release()

        # 4. Trigger non-blocking reply (supports 1-2 char short commands like "好"/"停"/"继续" + stale cleanup)
        launch_args = None
        launch_native = None
        with self._state_lock:
            ready_to_decode = (
                not self._agent_generating
                and not barged_in
                and (self._turn_sem_spikes >= 1 or self._user_speech_frames >= 2)
                and self._post_user_sil_frames >= self.end_of_turn_frames
            )
            if ready_to_decode:
                stream_heard = "".join(self._turn_heard_parts).strip()
                full_heard = self.perception.decode_utterance_text(clear=True).strip()
                heard_full = full_heard if full_heard else stream_heard
                norm_heard = re.sub(r"[\s，。！？,.!?、；;]+", "", heard_full).casefold()
                is_valid_utterance = (
                    len(norm_heard) >= 2
                    or norm_heard in _SHORT_COMMANDS
                    or (len(norm_heard) == 1 and self._turn_sem_spikes >= 1)
                )
                self._turn_heard_parts.clear()
                self._turn_sem_spikes = 0
                self._user_speech_frames = 0
                self._post_user_sil_frames = 0
                if is_valid_utterance and heard_full:
                    self._agent_generating = True
                    self._turn_epoch += 1
                    ep = self._turn_epoch
                    self.perception.last_emotion = "NEUTRAL"

                    if self.native_dsh_tools:
                        launch_native = (ep, heard_full, user_emo)
                    else:
                        intent = detect_search_intent(heard_full) if self.enable_search else None
                        search_fut: Optional[Future[str]] = None
                        if intent is not None:
                            search_fut = self.search.submit(intent)
                            if intent.bridge_phrase:
                                # Speak natural bridge phrase IMMEDIATELY while async search runs in parallel!
                                self._out_text_queue.append(intent.bridge_phrase)
                                self.tts.enqueue_sentence(intent.bridge_phrase, emotion=intent.bridge_emotion)
                        launch_args = (ep, heard_full, user_emo, intent, search_fut)

        if launch_native is not None:
            worker_fn = self._generate_remote_dsh_worker if self._is_remote_backend() else self._generate_native_dsh_worker
            self._gen_thread = threading.Thread(
                target=worker_fn,
                args=launch_native,
                name="rwkv-2p9b-dsh-gen",
                daemon=True,
            )
            self._gen_thread.start()
        elif launch_args is not None:
            self._gen_thread = threading.Thread(
                target=self._generate_reply_worker,
                args=launch_args,
                name="rwkv-lightning-gen",
                daemon=True,
            )
            self._gen_thread.start()

        # 5. Pull exact 80ms 24kHz PCM frame from ExpressiveZipVoiceTTS + any newly generated text
        pcm_24k, is_silent, fade_out = self.tts.pull_frame_24k()
        text_delta = ""
        err_msg = ""
        play_segments: List[Dict[str, Any]] = []
        with self._state_lock:
            if self._out_text_queue:
                parts = []
                while self._out_text_queue:
                    parts.append(self._out_text_queue.popleft())
                text_delta = "".join(parts)
            if self._pending_error:
                err_msg = self._pending_error
                self._pending_error = ""
            while self._pending_play_segments:
                play_segments.append(self._pending_play_segments.popleft())
            cur_turn_id = self._turn_epoch

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return (
            {
                "is_silent": is_silent,
                "fade_out": fade_out,
                "lat_ms": lat_ms,
                "text": text_delta,
                "error": err_msg,
                "turn_id": cur_turn_id,
                "play_segments": play_segments,
                "emotion": self._last_emotion,
                "user_emotion": user_emo,
            },
            pcm_24k,
        )

    def close(self) -> None:
        with self._state_lock:
            self._turn_epoch += 1
        if self._remote_http is not None:
            try:
                self._remote_http.close()
            except Exception:
                pass
            self._remote_http = None
        self.tts.close()
        self.search.close()
        if self.dsh_tools is not None:
            self.dsh_tools.close()
