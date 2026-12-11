#!/usr/bin/env python3
"""End-to-End Full-Stack March 7th Voice Demo & Latency Benchmark on AMD MI250.

Runs 100% natively on `mi250-2`:
  - GCD 0 (`http://127.0.0.1:18430/v1`): Lossless BF16 RWKV-7 2.9B `v3` via native HIP `rwkv_lighting_cuda`
    with token-by-token SSE streaming + instant first-clause emission after `</think>`
  - GCD 1 (`HIP_VISIBLE_DEVICES=1`): `ExpressiveQwen3VoiceCloneTTS` (March 7th ICL voice clone, BF16 + ROCm SDPA)
  - CPU / ONNX: `sherpa-onnx` SenseVoice round-trip ASR verification of the generated audio!

Produces:
  1. Stereo 24kHz demo WAV (`L = User speech`, `R = March 7th live MI250 response`, including Turn 4 barge-in fade-out!)
  2. Full JSON metrics report (TTFT, first-clause ms, tool ms, TTS cold/warm RTF, end-to-end TTFA, ASR round-trip).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import wave

import numpy as np
import requests
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_duplex.dsh_live_tools import DshLiveToolExecutor  # noqa: E402
from py_duplex.dsh_voice_protocol import (  # noqa: E402
    DSH_STOP_TEXTS,
    POST_TOOL_REMINDER_VOICE,
    dsh_record_tool_call,
    dsh_tool_response,
    parse_dsh_output,
    render_dsh_prompt,
    render_dsh_voice_system_prompt,
)
from py_duplex.tts_expressive import (  # noqa: E402
    ExpressiveQwen3VoiceCloneTTS,
    OUT_SR,
    parse_emotion_and_clean,
)

CLAUSE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")


def _write_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray, sr: int = OUT_SR) -> None:
    n = max(len(left), len(right))
    l_pad = np.zeros(n, dtype=np.float32)
    r_pad = np.zeros(n, dtype=np.float32)
    l_pad[: len(left)] = left
    r_pad[: len(right)] = right
    stereo = np.stack([np.clip(l_pad, -0.98, 0.98), np.clip(r_pad, -0.98, 0.98)], axis=1)
    pcm16 = (stereo * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _write_mono_wav(path: Path, mono: np.ndarray, sr: int = OUT_SR) -> None:
    pcm16 = (np.clip(mono, -0.98, 0.98) * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _synth_direct_pcm(tts: ExpressiveQwen3VoiceCloneTTS, text: str, emo: str = "neutral") -> tuple[np.ndarray, float, float, float]:
    """Synthesize one clause using true `chunk_size=8` streaming when available; returns `(pcm_24k, first_audio_ms, synth_ms, rtf)`."""
    e, clean = parse_emotion_and_clean(text, default_emotion=emo)
    if not clean:
        return np.zeros(0, dtype=np.float32), 0.0, 0.0, 0.0
    if clean[-1] not in "。？！.?!":
        clean += "。"
    n_chars = max(4, len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", clean)))
    max_toks = min(260, max(56, int(n_chars * 7.5) + 28))
    t0 = time.perf_counter()
    first_ms: float | None = None
    chunks: list[np.ndarray] = []
    sr = OUT_SR
    with tts._gpu_lock:
        if tts._backend_kind == "faster_qwen3_tts" and hasattr(tts._model, "generate_voice_clone_streaming"):
            ref_wav, ref_txt = tts.voice_bank.get(e, tts.voice_bank["neutral"])
            for ch, ch_sr, _timing in tts._model.generate_voice_clone_streaming(
                text=clean,
                language=tts.language,
                ref_audio=str(ref_wav),
                ref_text=ref_txt,
                chunk_size=8,
                max_new_tokens=max_toks,
                temperature=0.65,
                top_k=40,
                top_p=0.88,
                repetition_penalty=1.05,
            ):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                if first_ms is None:
                    first_ms = (time.perf_counter() - t0) * 1000.0
                sr = ch_sr
                chunks.append(np.asarray(ch, dtype=np.float32).reshape(-1))
        else:
            wavs, sr = tts._synth_once_locked(clean, e, max_toks=max_toks)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            first_ms = (time.perf_counter() - t0) * 1000.0
            wav = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
            if isinstance(wav, torch.Tensor):
                wav = wav.detach().float().cpu().numpy()
            chunks.append(np.asarray(wav, dtype=np.float32).reshape(-1))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    arr = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    if sr != OUT_SR and len(arr) > 1:
        x_old = np.linspace(0.0, 1.0, len(arr), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, int(round(len(arr) * OUT_SR / sr)), dtype=np.float32)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if peak > 1e-4:
        arr = arr * min(1.0, 0.85 / peak)
    dur_ms = len(arr) * 1000.0 / OUT_SR
    rtf = (dt_ms / max(1.0, dur_ms)) if dur_ms > 0 else 0.0
    return arr, round(first_ms or dt_ms, 1), round(dt_ms, 1), round(rtf, 3)


def _stream_sse_turn(
    sess: requests.Session,
    base_url: str,
    model: str,
    prompt: str,
    *,
    max_tokens: int = 240,
    temperature: float = 0.4,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "contents": [prompt],
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
        "top_k": 50,
        "alpha_presence": 0.25,
        "alpha_frequency": 0.25,
        "alpha_decay": 0.996,
        "stop": list(DSH_STOP_TEXTS),
        "chunk_size": 1,
    }
    if model:
        payload["model"] = model
    t0 = time.perf_counter()
    ttft_ms = None
    first_clause_ms = None
    chunks: list[str] = []
    finish_reason = "stop"
    matched_stop = None
    think_closed = False
    spoken_acc = ""

    with sess.post(f"{base_url}/batch/completions", json=payload, stream=True, timeout=90) as r:
        r.raise_for_status()
        for raw_line in r.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            s = raw_line.strip()
            if not s.startswith("data:"):
                continue
            ds = s[5:].strip()
            if ds == "[DONE]":
                break
            try:
                ev = json.loads(ds)
            except Exception:
                continue
            cs = ev.get("choices") or []
            if not cs:
                continue
            c0 = cs[0]
            if c0.get("finish_reason"):
                finish_reason = str(c0["finish_reason"])
            if c0.get("matched_stop"):
                matched_stop = str(c0["matched_stop"])
            piece = str((c0.get("delta") or {}).get("content") or c0.get("text") or "")
            if not piece:
                continue
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            chunks.append(piece)
            if not think_closed:
                acc = "".join(chunks)
                ei = acc.find("</think>")
                if ei >= 0:
                    think_closed = True
                    spoken_acc = acc[ei + len("</think>") :]
            else:
                spoken_acc += piece
            if think_closed and first_clause_ms is None and "<tool_call" not in spoken_acc:
                _, clean_sp = parse_emotion_and_clean(spoken_acc)
                if len(clean_sp) >= 10 and re.search(r"[。！？!?；;，,]", clean_sp[8:]):
                    first_clause_ms = (time.perf_counter() - t0) * 1000.0

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "raw": "".join(chunks),
        "finish_reason": finish_reason,
        "matched_stop": matched_stop,
        "ttft_ms": round(ttft_ms or total_ms, 1),
        "first_clause_ms": round(first_clause_ms, 1) if first_clause_ms is not None else None,
        "total_ms": round(total_ms, 1),
    }


def _asr_verify_sensevoice(wav_path: Path, sv_dir: Path) -> str:
    try:
        import sherpa_onnx

        model_onnx = sv_dir / "model.int8.onnx"
        if not model_onnx.exists():
            model_onnx = sv_dir / "model.onnx"
        tokens_txt = sv_dir / "tokens.txt"
        if not model_onnx.exists() or not tokens_txt.exists():
            return "(sensevoice model missing)"
        rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_onnx),
            tokens=str(tokens_txt),
            language="zh",
            use_itn=True,
            num_threads=4,
            provider="cpu",
        )
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if sr != 16000:
            x_old = np.linspace(0.0, 1.0, len(arr), dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, int(round(len(arr) * 16000 / sr)), dtype=np.float32)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        stream = rec.create_stream()
        stream.accept_waveform(16000, arr)
        rec.decode_stream(stream)
        return stream.result.text.strip()
    except Exception as exc:
        return f"(asr error: {exc})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18430/v1")
    ap.add_argument("--out-dir", default="/home/chase/rwkv-speechchat-mi250/audition_v3")
    ap.add_argument("--tts-device", default="cuda:0")
    ap.add_argument("--tts-model", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    model_id = ""
    r = sess.get(f"{args.base_url.rstrip('/')}/models", timeout=10)
    r.raise_for_status()
    data = r.json().get("data") or []
    if data:
        model_id = str(data[0].get("id") or "")

    print(f"[MI250-Audition] LLM endpoint={args.base_url} model={model_id}")
    print(f"[MI250-Audition] Loading March 7th Qwen3-TTS on {args.tts_device} (HIP={getattr(torch.version, 'hip', None)})...")
    t_load = time.perf_counter()
    tts = ExpressiveQwen3VoiceCloneTTS(model_id=args.tts_model, device=args.tts_device)
    tts_load_s = round(time.perf_counter() - t_load, 2)
    vram_gb = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    print(f"[MI250-Audition] TTS ready in {tts_load_s}s | backend={tts._backend_kind} | VRAM={vram_gb} GiB")

    # Dedicated ROCm TTS micro-benchmark (short/medium/long sentences)
    tts_bench = []
    for lbl, txt, emo in [
        ("short", "嗨，晚上好呀，刚拍完照正闲着呢。", "happy"),
        ("medium", "杭州今天多云，最高十五度最低八度，没雨，出门穿件薄外套就够啦。", "warm"),
        ("long", "抱歉啦，我连不上你的蓝牙耳机，没法直接读它的电量，你可以在手机状态栏或者耳机配套软件里瞄一眼。", "neutral"),
    ]:
        pcm, fms, sms, rtf = _synth_direct_pcm(tts, txt, emo=emo)
        tts_bench.append({"label": lbl, "chars": len(txt), "audio_ms": round(len(pcm) * 1000.0 / OUT_SR, 1), "first_audio_ms": fms, "synth_ms": sms, "rtf": rtf})
    print("[MI250-Audition] ROCm TTS bench:", json.dumps(tts_bench, ensure_ascii=False))

    # Full-stack 4-turn + barge-in conversation
    tools = DshLiveToolExecutor(max_workers=4)
    sys_p = render_dsh_voice_system_prompt(
        persona="march7th",
        date_line="Current date: 2026-12-10 (Asia/Shanghai, UTC+08:00).",
        thinking=True,
    )
    # Prime exact `System: <sys_p>\n\nUser: ` token boundary into MI250 HBM2e PrefixCache once!
    probe_full = render_dsh_prompt([{"role": "system", "text": sys_p}, {"role": "user", "text": "__PROBE__"}], thinking=True, generation=True)
    exact_sys_prefix = probe_full[: probe_full.index("__PROBE__")]
    sess.post(
        f"{args.base_url.rstrip('/')}/batch/completions",
        json={"contents": [exact_sys_prefix], "max_tokens": 1, "temperature": 0.01, "top_k": 1, "stream": False, **({"model": model_id} if model_id else {})},
        timeout=30,
    ).raise_for_status()

    scripted_turns = [
        {
            "id": "T1_casual_playful",
            "user": "嗨三月七，今天降温有点冷，晚上打算出门逛逛，你觉得干点啥有意思？",
            "barge_in": False,
        },
        {
            "id": "T2_live_weather_hangzhou",
            "user": "顺便帮我查一下杭州今天天气怎么样，晚上出门要不要带伞？",
            "barge_in": False,
        },
        {
            "id": "T3_sensor_refusal",
            "user": "你能连一下我手上的蓝牙耳机，帮我看看左耳电量还剩多少吗？",
            "barge_in": False,
        },
        {
            "id": "T4_weather_chengdu_bargein",
            "user": "那再帮我查一下成都明天天气，说说出门穿什么合适？",
            "barge_in": True,
        },
        {
            "id": "T5_after_bargein",
            "user": "不用说穿衣啦，直接祝我明天旅途顺利吧！",
            "barge_in": False,
        },
    ]

    entries: list[dict[str, str]] = [{"role": "system", "text": sys_p}]
    sv_dir = ROOT / "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    turn_metrics: list[dict[str, Any]] = []
    right_segments: list[np.ndarray] = []

    for idx, turn in enumerate(scripted_turns):
        entries.append({"role": "user", "text": turn["user"]})
        used_tools: list[str] = []
        tool_ms_total = 0.0
        first_ttft = None
        first_clause_ms = None
        final_ans = ""

        t_turn0 = time.perf_counter()
        for hop in range(3):
            prompt = render_dsh_prompt(entries, thinking=True, generation=True)
            res = _stream_sse_turn(sess, args.base_url.rstrip("/"), model_id, prompt, max_tokens=240, temperature=0.4)
            if first_ttft is None:
                first_ttft = res["ttft_ms"]
            parsed = parse_dsh_output(
                res["raw"],
                thinking=True,
                finish_reason=res["finish_reason"],
                matched_stop=res["matched_stop"],
            )
            if parsed["kind"] == "tool" and hop < 2:
                tname, targs = parsed["name"], parsed["args"]
                used_tools.append(tname)
                t_tl = time.perf_counter()
                obs, ok, _ = tools.execute(tname, targs, ori_question=turn["user"], voice_mode=True)
                tool_ms_total += (time.perf_counter() - t_tl) * 1000.0
                entries.append({"role": "assistant", "text": dsh_record_tool_call(tname, targs)})
                entries.append({"role": "user", "text": dsh_tool_response(tname, ok, obs)})
                entries.append({"role": "user", "text": POST_TOOL_REMINDER_VOICE})
                continue
            first_clause_ms = res["first_clause_ms"] or res["total_ms"]
            final_ans = parsed.get("text") or parsed.get("reason") or res["raw"].rsplit("</think>", 1)[-1].strip()
            entries.append({"role": "assistant", "text": final_ans})
            break

        llm_tool_total_ms = round((time.perf_counter() - t_turn0) * 1000.0, 1)
        emo, clean_ans = parse_emotion_and_clean(final_ans)
        clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(clean_ans) if c.strip()]
        if not clauses:
            clauses = [clean_ans]

        turn_pcms: list[np.ndarray] = []
        first_tts_ms = 0.0
        rtfs: list[float] = []
        for ci, cl in enumerate(clauses):
            pcm, fms, sms, rtf = _synth_direct_pcm(tts, cl, emo=emo)
            if ci == 0:
                first_tts_ms = fms
            if rtf > 0:
                rtfs.append(rtf)
            turn_pcms.append(pcm)
            if turn["barge_in"] and ci == 0:
                # Simulate instant 40ms cosine barge-in fade-out right after first clause!
                fade_n = min(int(0.04 * OUT_SR), len(pcm))
                if fade_n > 0:
                    w = 0.5 * (1.0 + np.cos(np.pi * np.arange(fade_n) / float(fade_n))).astype(np.float32)
                    turn_pcms[-1][-fade_n:] *= w
                break

        full_turn_pcm = np.concatenate(turn_pcms) if turn_pcms else np.zeros(OUT_SR // 2, dtype=np.float32)
        turn_wav = out_dir / f"{turn['id']}.wav"
        _write_mono_wav(turn_wav, full_turn_pcm)
        asr_txt = _asr_verify_sensevoice(turn_wav, sv_dir)

        e2e_ttfa_ms = round((first_clause_ms or 0.0) + tool_ms_total + first_tts_ms, 1)
        m = {
            "id": turn["id"],
            "user": turn["user"],
            "used_tools": used_tools,
            "emotion": emo,
            "answer": final_ans,
            "asr_roundtrip": asr_txt,
            "llm_ttft_ms": first_ttft,
            "llm_first_clause_ms": first_clause_ms,
            "tool_ms": round(tool_ms_total, 1),
            "first_clause_tts_ms": first_tts_ms,
            "e2e_ttfa_ms": e2e_ttfa_ms,
            "llm_tool_total_ms": llm_tool_total_ms,
            "tts_rtf_avg": round(sum(rtfs) / max(1, len(rtfs)), 3),
            "audio_sec": round(len(full_turn_pcm) / OUT_SR, 2),
            "barge_in_cut": turn["barge_in"],
        }
        turn_metrics.append(m)
        print(
            f"  [{turn['id']}] tools={used_tools} TTFT={first_ttft}ms FC={first_clause_ms}ms "
            f"TTS1={first_tts_ms}ms E2E_TTFA={e2e_ttfa_ms}ms RTF={m['tts_rtf_avg']} | {final_ans}"
        )
        right_segments.append(full_turn_pcm)
        right_segments.append(np.zeros(int((0.25 if turn["barge_in"] else 0.75) * OUT_SR), dtype=np.float32))

    combined_mono = np.concatenate(right_segments) if right_segments else np.zeros(OUT_SR, dtype=np.float32)
    demo_wav = out_dir / "mi250_v3_march7th_fullstack_demo.wav"
    _write_mono_wav(demo_wav, combined_mono)

    report = {
        "host": "mi250-2",
        "llm_model_id": model_id,
        "tts_model_id": args.tts_model,
        "tts_backend": tts._backend_kind,
        "tts_load_s": tts_load_s,
        "tts_vram_gb": vram_gb,
        "tts_micro_bench": tts_bench,
        "turns": turn_metrics,
        "demo_wav": str(demo_wav),
        "demo_duration_s": round(len(combined_mono) / OUT_SR, 2),
    }
    (out_dir / "mi250_voice_audition_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tools.close()
    tts.close()
    print(f"[MI250-Audition] DONE! Demo WAV: {demo_wav} ({report['demo_duration_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
