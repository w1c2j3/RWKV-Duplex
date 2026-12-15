"""V3 microphone loop and streaming Lightning HTTP client."""
from __future__ import annotations

import collections
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent

from py_duplex.dsh_live_tools import DshLiveToolExecutor
from py_duplex.dsh_voice_protocol import (
    DSH_STOP_TEXTS,
    POST_TOOL_REMINDER_VOICE,
    clean_chat_text,
    current_date_line,
    dsh_tool_response,
    parse_dsh_output,
    voice_reply_body,
    render_dsh_voice_system_prompt,
)
from py_duplex.sensevoice_bridge import StreamingSenseVoiceBridge
from py_duplex.tts_expressive import (
    ExpressiveQwen3VoiceCloneTTS,
    parse_emotion_and_clean,
)


EMOTION_ZH_MAP = {
    "HAPPY": "开心愉快",
    "SAD": "低落难过",
    "ANGRY": "焦急不满",
    "FEARFUL": "紧张担心",
    "NEUTRAL": "平静自然",
}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。？！!?])")


class PyTorchLightningDuplexEngine:
    """Run one voice conversation against the local Lightning HTTP server."""

    def __init__(
        self,
        vocab_path: str | Path = ROOT / "rwkv-lightning/assets/rwkv_vocab_v20230424.txt",
        sensevoice_st: str | Path = ROOT / "model_weights/asr/sensevoice/sensevoice_encoder_512.safetensors",
        persona: str = "march7th",         # "march7th" | "default"
        barge_in_frames: int = 4,      # 320ms sustained foreground user speech -> stop Agent
        barge_in_rms: float = 0.030,
        end_of_turn_frames: int = 10,  # 800ms post-speech silence -> avoids comma premature jump-in
        enable_search: bool = True,
        rwkv_base_url: str = "http://127.0.0.1:18430/v1",         # e.g. "http://127.0.0.1:18430/v1" (SSH-forwarded BF16 2.9B server!)
        rwkv_api_key: str = "",
        rwkv_model_name: str = "rwkv7-g1m-2.9b-dsh-search-voice",
        device: str = "cuda:0",
    ) -> None:
        self.device = torch.device(device)
        self.barge_in_frames = int(barge_in_frames)
        self.barge_in_rms = float(barge_in_rms)
        self.end_of_turn_frames = int(end_of_turn_frames)
        self.speech_rms = 10 ** (-44 / 20)
        self.partial_frames = 3
        self.asr_only = False
        self._default_tuning = self.tuning()
        self.enable_search = bool(enable_search)
        self.rwkv_base_url = str(rwkv_base_url or "").strip().rstrip("/")
        if not self.rwkv_base_url:
            raise ValueError("A Lightning HTTP endpoint is required")
        self._remote_session_id = f"voice2p9b-{int(time.time())}"
        self._remote_history: List[dict] = []
        self._remote_sys_entry: dict = {}
        self._remote_model_name = rwkv_model_name
        self.last_turn_metrics: Dict[str, Any] = {}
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
        # 3. Perception (GPU SenseVoice 12.5Hz + Emotion + Continuous Soft-Semantic Bridge)
        self.perception = StreamingSenseVoiceBridge(
            safetensors_path=sensevoice_st,
            rwkv_vocab_path=vocab_path,
            device=self.device,
        )
        torch.cuda.empty_cache()

        self.dsh_tools = DshLiveToolExecutor(max_workers=4)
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

        _qwen3_model_id = os.environ.get("QWEN3_TTS_MODEL_DIR") or str(ROOT / "model_weights/tts/Qwen3-TTS-12Hz-1.7B-Base")
        self.tts = ExpressiveQwen3VoiceCloneTTS(
            model_id=_qwen3_model_id,
            language="Chinese",
            max_seq_len=384,
            gpu_lock=self._gpu_lock,
            device=str(self.device),
        )

        self._turn_epoch = 0
        self._gen_thread: Optional[threading.Thread] = None
        self._agent_generating = False
        self._out_text_queue: collections.deque[str] = collections.deque()
        self._last_emotion = "neutral"

        self.reset()

    def reset(self) -> None:
        with self._state_lock:
            self._turn_epoch += 1
        if self._gen_thread is not None and self._gen_thread.is_alive():
            self._gen_thread.join(timeout=1.5)
        self._remote_history.clear()
        self._remote_session_id = f"voice2p9b-{int(time.time() * 1000)}"
        self._remote_http.headers["x-rwkv-session-id"] = self._remote_session_id
        self.last_turn_metrics = {}
        self.perception.reset()
        self.tts.reset()
        with self._state_lock:
            self._agent_generating = False
            self._out_text_queue.clear()
            self._preview = ""
            self._error = ""
            self._draft = self._candidate = ""
            self._prefix = ""
            self._partial_age = 0
            self._route = ""
            self._user_speech_frames = 0
            self._post_user_sil_frames = 0
            self._user_voice_streak = 0
            self._last_emotion = "neutral"
            self.last_turn_tool_calls = []

    def tuning(self) -> dict:
        return {
            "speech_db": round(20 * np.log10(self.speech_rms)),
            "barge_db": round(20 * np.log10(max(self.barge_in_rms, 1e-6))),
            "pause_ms": self.end_of_turn_frames * 80,
            "update_ms": self.partial_frames * 80,
            "asr_only": self.asr_only,
        }

    def reset_tuning(self) -> None:
        self.configure(self._default_tuning)

    def configure(self, settings: dict) -> dict:
        """Accept only known settings at frame boundaries, scoped to this WebSocket."""
        limits = {"speech_db": (-60, -24, 1), "barge_db": (-50, -12, 1),
                  "pause_ms": (400, 2000, 80), "update_ms": (160, 640, 80)}
        if not isinstance(settings, dict):
            return self.tuning()
        for key, (low, high, step) in limits.items():
            value = settings.get(key)
            if type(value) is not int or not low <= value <= high or value % step:
                continue
            if key == "speech_db":
                self.speech_rms = 10 ** (value / 20)
            elif key == "barge_db":
                self.barge_in_rms = 10 ** (value / 20)
            elif key == "pause_ms":
                self.end_of_turn_frames = value // 80
            else:
                self.partial_frames = value // 80
        if type(settings.get("asr_only")) is bool:
            if settings["asr_only"] and not self.asr_only:
                self.interrupt()
            self.asr_only = settings["asr_only"]
        return self.tuning()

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
        consumed = 0
        spoken_buf = ""
        detected_emotion = "neutral"
        tag_parsed = False
        emitted_clauses = 0

        def _flush_clauses(final: bool = False) -> None:
            nonlocal spoken_buf, detected_emotion, tag_parsed, first_clause_ms, emitted_clauses
            if on_clause is None:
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
                        detected_emotion, _ = parse_emotion_and_clean(s[:close_i + 1])
                        spoken_buf = s[close_i + 1:].lstrip()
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
            resp.encoding = "utf-8"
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

                # Only release complete clauses. A trailing "Us" may still
                # become a role delimiter, even across multiple SSE events.
                if not re.search(r"[。！？!?；;，,]", piece):
                    continue
                _, closed, body = "".join(chunks).partition("</think>")
                if not closed or body.lstrip().startswith("<"):
                    continue
                safe = voice_reply_body(body)
                if safe != body:
                    break
                cut = max(safe.rfind(c) for c in "。！？!?；;，,") + 1
                spoken_buf += safe[consumed:cut]
                consumed = cut
                _flush_clauses()

        if not aborted:
            _, closed, body = "".join(chunks).partition("</think>")
            if closed and not body.lstrip().startswith("<"):
                spoken_buf += voice_reply_body(body)[consumed:]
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
                    self._preview += clause_txt
                    self._last_emotion = clause_emo
                    self.tts.enqueue_sentence(clause_txt, emotion=clause_emo)
                streamed_any_clause = True
                if first_clause_turn_ms is None:
                    first_clause_turn_ms = round((time.perf_counter() - t_turn0) * 1000.0, 1)

            retried = False
            route = "直接回复"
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

                if parsed["kind"] == "tool" and not self.enable_search:
                    route = "离线 · 未执行搜索"
                    final_reply_text = "[自然]当前是离线模式，我查不到实时信息。"
                    if "天气" in heard_text:
                        final_reply_text = "[自然]当前是离线模式，我查不到实时天气。你可以把天气预报读给我，我帮你看看出门怎么穿。"
                    break
                if parsed["kind"] == "tool" and hop == 2:
                    route = "搜索次数已达上限"
                    final_reply_text = "[自然]这次没能查到可靠的结果。"
                    break
                if parsed["kind"] == "tool":
                    route = "联网查询"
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

                if parsed["kind"] == "final":
                    final_reply_text = parsed["text"]
                elif parsed["kind"] == "no_tool":
                    final_reply_text = parsed.get("reason", "")
                if voice_reply_body(final_reply_text).strip():
                    break
                if retried or streamed_any_clause or hop == 2:
                    break
                retried = True
                route = "格式异常 · 已重试"
                entries.append({"role": "user", "text": "请直接用简短的中文语音回答上一条问题。"})

            final_reply_text = voice_reply_body(final_reply_text).strip()
            final_emotion, clean_body = parse_emotion_and_clean(final_reply_text, default_emotion="neutral")
            sentences = self._split_spoken_sentences(clean_body, final_emotion)
            if not sentences:
                with self._state_lock:
                    if epoch == self._turn_epoch:
                        self._route = "生成异常 · " + parsed.get("error_kind", parsed["kind"])
                        self._error = "模型没有返回可朗读的内容，请尝试换个问法。"
                return

            with self._state_lock:
                if epoch != self._turn_epoch:
                    return
                self._route = route
                self._last_emotion = final_emotion
                self.last_turn_tool_calls = list(turn_tools)
                self.last_turn_metrics = {
                    "turn_total_llm_tool_ms": round((time.perf_counter() - t_turn0) * 1000.0, 1),
                    "first_clause_ms": first_clause_turn_ms,
                    "tool_ms": round(tool_total_ms, 1),
                    "streamed_tts": streamed_any_clause,
                    "hops": hop_metrics,
                }
                self._remote_history.append({"role": "user", "text": user_payload})
                tag_zh = {"neutral": "自然", "happy": "轻松", "warm": "关切", "serious": "认真"}.get(final_emotion, "自然")
                self._remote_history.append({"role": "assistant", "text": f"[{tag_zh}]{clean_body}"})
                self._preview = ""
                self._out_text_queue.append(clean_body)

                if not streamed_any_clause:
                    for sent_txt, sent_emo in sentences:
                        self.tts.enqueue_sentence(sent_txt, emotion=sent_emo)
        except Exception:
            logging.exception("Voice reply failed")
            with self._state_lock:
                if epoch == self._turn_epoch:
                    self._route = "语言模型服务异常"
                    self._error = "回复生成失败，请检查语言模型服务后重试。"
        finally:
            with self._state_lock:
                if epoch == self._turn_epoch:
                    self._agent_generating = False

    def _interrupt_locked(self) -> None:
        self._turn_epoch += 1
        self._agent_generating = False
        self._out_text_queue.clear()
        self._preview = self._error = ""
        self._route = "已打断"
        self.tts.request_barge_in()

    def interrupt(self) -> None:
        with self._state_lock:
            self._interrupt_locked()

    def step_frame_80ms(self, pcm_1280: np.ndarray | List[float]) -> Tuple[dict, np.ndarray]:
        """Advances exact 12.5 Hz (80ms) lockstep full-duplex frame. Never blocks on generation/search!"""
        t0 = time.perf_counter()
        arr = np.asarray(pcm_1280, dtype=np.float32)
        if arr.shape[0] != 1280:
            padded = np.zeros(1280, dtype=np.float32)
            padded[: min(1280, arr.shape[0])] = arr[:1280]
            arr = padded

        in_rms = float(np.sqrt(np.mean(arr * arr)))

        voiced = in_rms >= self.speech_rms
        at_limit = self.perception.push_audio(arr, voiced)
        interrupted = False
        if voiced:
            self._user_speech_frames += 1
            self._post_user_sil_frames = 0
        elif self._user_speech_frames:
            self._post_user_sil_frames += 1

        with self._state_lock:
            if self.barge_in_frames > 0:
                if in_rms >= self.barge_in_rms:
                    self._user_voice_streak = min(self.barge_in_frames, self._user_voice_streak + 1)
                else:
                    self._user_voice_streak = max(0, self._user_voice_streak - 1)
                if self._user_voice_streak >= self.barge_in_frames and (
                    self._agent_generating or self.tts.is_active()
                ):
                    self._interrupt_locked()
                    interrupted = True
            endpoint = not self._agent_generating and self._post_user_sil_frames >= self.end_of_turn_frames

        # A CTC token can move as new audio arrives. Replace the whole hypothesis
        # rather than concatenating spikes predicted with only 240 ms of context.
        transcript = candidate = None
        launch_native = None
        user_emo = self.perception.last_emotion
        if self._user_speech_frames:
            self._partial_age += 1
        if endpoint or at_limit or (self._user_speech_frames >= 2 and self._partial_age >= self.partial_frames):
            self._partial_age = 0
            part = self.perception.decode_utterance_text(clear=endpoint or at_limit).strip()
            hypothesis = self._prefix + part
            if at_limit and not endpoint:
                self._prefix = hypothesis
            if endpoint:
                user_emo = self.perception.last_emotion
                self.perception.last_emotion = "NEUTRAL"
                if self._user_speech_frames >= 2 and re.search(r"\w", hypothesis):
                    transcript = hypothesis
                self._prefix = self._draft = self._candidate = ""
                self._user_speech_frames = self._post_user_sil_frames = 0
                with self._state_lock:
                    if transcript and not self.asr_only:
                        self._agent_generating = True
                        self._preview = ""
                        self._route = "正在生成"
                        self._turn_epoch += 1
                        launch_native = (self._turn_epoch, transcript, user_emo)
                    elif self.asr_only:
                        self._route = "仅转录"
            else:
                candidate = hypothesis.rstrip("。，！？、,.!? ")
                # Commit only the common prefix of consecutive partial decodes.
                # A later full sentence can still correct it at the endpoint.
                draft = os.path.commonprefix([self._candidate, candidate]).rstrip()
                self._candidate = candidate
                if len(draft) >= len(self._draft) and draft != self._draft and re.search(r"\w", draft):
                    self._draft = transcript = draft

        if launch_native is not None:
            self._gen_thread = threading.Thread(
                target=self._generate_remote_dsh_worker,
                args=launch_native,
                name="rwkv-2p9b-dsh-gen",
                daemon=True,
            )
            self._gen_thread.start()
        pcm_24k, is_silent, fade_out = self.tts.pull_frame_24k()
        text_delta = ""
        with self._state_lock:
            preview, generating, error = self._preview, self._agent_generating, self._error
            self._preview = self._error = ""
            if self._out_text_queue:
                parts = []
                while self._out_text_queue:
                    parts.append(self._out_text_queue.popleft())
                text_delta = "".join(parts)

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return (
            {
                "is_silent": is_silent,
                "fade_out": fade_out or interrupted,
                "asr": transcript,
                "asr_final": endpoint and bool(transcript),
                "asr_discard": endpoint and not transcript,
                "candidate": candidate,
                "input_db": round(20 * np.log10(max(in_rms, 1e-6)), 1),
                "voiced": voiced,
                "silence_ms": self._post_user_sil_frames * 80,
                "route": self._route,
                "preview": preview,
                "generating": generating,
                "tts_active": self.tts.is_active(),
                "error": error,
                "lat_ms": lat_ms,
                "text": text_delta,
                "emotion": self._last_emotion,
                "user_emotion": user_emo,
            },
            pcm_24k,
        )

    def close(self) -> None:
        with self._state_lock:
            self._turn_epoch += 1
        self.tts.close()
        self.dsh_tools.close()
        self._remote_http.close()
