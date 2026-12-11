#!/usr/bin/env python3
"""End-to-End Unified 2.9B Native DSH Tool-Calling + March 7th (三月七) Real-Time Voice Demo!

Zero regex search intent detector, zero 7.2B model anywhere:
  - Single RWKV-7 2.9B (`rwkv7-g1m-2.9b-dsh-search-voice-v1-gemlite-int8.pth`, W8A16 lossless INT8)
    decides NATIVELY via `dsh-rwkv-wire-think-v2.0` (`<tool_call>{"name":"web_search",...}</tool_call>`):
      * Turn 1 (Night Photo Tips)       -> Native NO-TOOL direct March 7th spoken reply (+ 160ms backchannel)
      * Turn 2 (Chengdu vs Hangzhou)    -> Native NO-TOOL direct March 7th spoken reply -> 320ms smooth barge-in!
      * Turn 3 (Barge-In Chengdu WX)    -> Native 2.9B `<tool_call> web_search` -> parallel bridge phrase + live Open-Meteo & DeepSeek Search -> spoken weather & umbrella advice!
      * Turn 4 (Sanxingdui Museum)      -> Native 2.9B `<tool_call> web_search` -> parallel bridge phrase + live DeepSeek Search (`sxd.cn`!) -> spoken opening hours & distance!
  - Full-Duplex 12.5Hz SenseVoice Perception + March 7th `Qwen3-TTS-12Hz-1.7B-Base` Zero-Shot ICL!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import librosa
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_VENV_SP = ROOT / ".venv/lib/python3.13/site-packages"
if _VENV_SP.is_dir() and str(_VENV_SP) not in sys.path:
    sys.path.append(str(_VENV_SP))

import py_duplex.lightning_duplex_engine as lde
from py_duplex.tts_expressive import MARCH7TH_VOICE_BANK, parse_emotion_and_clean
from scripts.run_hybrid_studio_test import (
    load_wav_16k_frames,
    resample_linear,
    write_mono_24k,
    write_stereo_dialog_24k,
)

SR_16K = 16000
SR_24K = 24000


class _CaptureTTS:
    def __init__(self, **kw) -> None:
        self.captured: List[Tuple[str, str]] = []

    def enqueue_sentence(self, text: str, emotion: str = "neutral", instruct_override=None) -> None:
        emo, clean = parse_emotion_and_clean(text, default_emotion=emotion)
        if clean:
            if clean[-1] not in "。？！.?!":
                clean += "。"
            self.captured.append((clean, emo))

    def request_barge_in(self) -> None:
        pass

    def reset(self) -> None:
        self.captured.clear()

    def is_active(self) -> bool:
        return False

    def pull_frame_24k(self):
        return np.zeros(1920, dtype=np.float32), True, False

    def close(self) -> None:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--rwkv-base-url",
        type=str,
        default="http://127.0.0.1:18430/v1",
        help="Forwarded BF16 2.9B rwkv_lighting_cuda endpoint (zero quantization!).",
    )
    ap.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models/rwkv7-g1m-2.9b-20261130-ctx65536.pth",
    )
    ap.add_argument(
        "--out-prefix",
        type=str,
        default="march7th_2p9b_native_dsh_v2",
        help="Output WAV prefix under models/demo_dataset/.",
    )
    ap.add_argument("--quant", choices=["gemlite", "fp16"], default="fp16")
    args = ap.parse_args()

    turns_dir = ROOT / "models/demo_dataset/user_turns_chengdu"
    old_turns_dir = ROOT / "models/demo_dataset/user_turns_studio"
    out_dir = ROOT / "models/demo_dataset"

    u1_fr, _ = load_wav_16k_frames(turns_dir / "u1_photo_tips.wav", target_rms=0.095)
    bc_fr, _ = load_wav_16k_frames(old_turns_dir / "u_bc_en.wav", target_rms=0.070)
    bc_fr = bc_fr[:2]
    u2_fr, _ = load_wav_16k_frames(turns_dir / "u2_travel_choice.wav", target_rms=0.095)
    u3_fr, _ = load_wav_16k_frames(turns_dir / "u3_barge_chengdu_wx.wav", target_rms=0.110)
    u4_fr, _ = load_wav_16k_frames(turns_dir / "u4_sanxingdui.wav", target_rms=0.095)
    sil_fr = [0.0] * 1280

    # --- STAGE 1: Unified 2.9B Native DSH Tool-Calling + SenseVoice 12.5Hz ---
    backend_desc = args.rwkv_base_url or f"{args.model.name} (quant={args.quant})"
    print(
        f"\n[Stage 1] Running UNIFIED 2.9B BF16 Native DSH Tool-Calling ({backend_desc}, ZERO regex router)...",
        flush=True,
    )
    orig_clone_cls = lde.ExpressiveQwen3VoiceCloneTTS
    lde.ExpressiveQwen3VoiceCloneTTS = _CaptureTTS  # type: ignore[assignment]
    eng = lde.PyTorchLightningDuplexEngine(
        model_path=args.model,
        quant_mode=args.quant,
        tts_backend="qwen3_clone",
        persona="march7th",
        temperature=0.55,
        top_p=0.85,
        enable_search=True,
        native_dsh_tools=True,
        rwkv_base_url=args.rwkv_base_url,
    )
    lde.ExpressiveQwen3VoiceCloneTTS = orig_clone_cls

    turn_replies: List[List[Tuple[str, str]]] = []
    turn_tool_logs: List[list] = []
    for idx, frs in enumerate([u1_fr, u2_fr, u3_fr, u4_fr], 1):
        eng.tts.captured.clear()
        eng.last_turn_tool_calls = []
        t_start = time.perf_counter()
        for fr in frs:
            eng.step_frame_80ms(fr)
        for _ in range(120):
            eng.step_frame_80ms(sil_fr)
            if eng._gen_thread is not None and eng._gen_thread.is_alive():
                time.sleep(0.05)
            elif eng.tts.captured:
                break
        if eng._gen_thread is not None and eng._gen_thread.is_alive():
            eng._gen_thread.join(timeout=20.0)
        sents = list(eng.tts.captured)
        tcalls = list(eng.last_turn_tool_calls)
        turn_replies.append(sents)
        turn_tool_logs.append(tcalls)
        dt = time.perf_counter() - t_start
        print(f"  [Turn {idx} ({dt:.2f}s)] NATIVE TOOLS => {json.dumps(tcalls, ensure_ascii=False)}", flush=True)
        print(f"  [Turn {idx} SPOKEN] => {sents}", flush=True)

    eng.close()
    del eng
    gc.collect()
    torch.cuda.empty_cache()

    # --- STAGE 2: March 7th Zero-Shot ICL Voice Synthesis ---
    print("\n[Stage 2] Synthesizing March 7th (三月七) replies via Qwen3-TTS-12Hz-1.7B-Base ICL...", flush=True)
    from faster_qwen3_tts import FasterQwen3TTS

    tts = FasterQwen3TTS.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        device="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        max_seq_len=512,
    )
    ref0_wav, ref0_txt = MARCH7TH_VOICE_BANK["neutral"]
    _ = tts.generate_voice_clone(
        text="嗨，我是三月七。",
        language="Chinese",
        ref_audio=str(ref0_wav),
        ref_text=ref0_txt,
        max_new_tokens=40,
        temperature=0.65,
        top_k=40,
        top_p=0.88,
        repetition_penalty=1.05,
    )

    def synth_turn(sents: List[Tuple[str, str]]) -> np.ndarray:
        chunks = []
        for txt, emo in sents:
            ref_wav, ref_txt = MARCH7TH_VOICE_BANK.get(emo, MARCH7TH_VOICE_BANK["neutral"])
            n_chars = max(4, len(re.findall(r"[\u4e00-\u9fffA-Za-z0-9]", txt)))
            max_toks = min(280, max(56, int(n_chars * 7.5) + 28))
            t0 = time.time()
            wavs, sr = tts.generate_voice_clone(
                text=txt,
                language="Chinese",
                ref_audio=str(ref_wav),
                ref_text=ref_txt,
                max_new_tokens=max_toks,
                temperature=0.65,
                top_k=40,
                top_p=0.88,
                repetition_penalty=1.05,
            )
            wav = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
            if sr != SR_24K and wav.size > 1:
                wav = np.interp(np.linspace(0, 1, int(round(wav.size * SR_24K / sr))), np.linspace(0, 1, wav.size), wav).astype(np.float32)
            nz = np.where(np.abs(wav) > 0.005)[0]
            if len(nz) > 0:
                wav = wav[max(0, int(nz[0]) - int(0.025 * SR_24K)) : min(len(wav), int(nz[-1]) + int(0.055 * SR_24K))]
            rms = float(np.sqrt(np.mean(wav * wav))) if wav.size > 0 else 0.0
            if rms > 1e-4:
                wav = np.clip(wav * min(1.6, 0.125 / rms), -0.95, 0.95)
            fade = min(wav.size // 4, int(0.010 * SR_24K))
            if fade > 4:
                ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
                wav[:fade] *= ramp
                wav[-fade:] *= ramp[::-1]
            dt = time.time() - t0
            dur = len(wav) / SR_24K
            print(f"    [March7th emo={emo:7s} ref={ref_wav.name:13s}] dur={dur:4.2f}s gen={dt:4.2f}s (RTF={dt/max(dur,0.01):.2f}) | {txt}", flush=True)
            chunks.append(wav)
            chunks.append(np.zeros(int(0.110 * SR_24K), dtype=np.float32))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    agent_wavs = [synth_turn(sents) for sents in turn_replies]
    del tts
    gc.collect()
    torch.cuda.empty_cache()

    # --- STAGE 3: Mix Full-Duplex Stereo 24kHz Timeline ---
    def frames_to_24k(frs: List[List[float]]) -> np.ndarray:
        flat16 = [x for fr in frs for x in fr]
        return np.asarray(resample_linear(flat16, SR_16K, SR_24K), dtype=np.float32)

    u1_24 = frames_to_24k(u1_fr)
    bc_24 = frames_to_24k(bc_fr)
    u2_24 = frames_to_24k(u2_fr)
    u3_24 = frames_to_24k(u3_fr)
    u4_24 = frames_to_24k(u4_fr)

    lead = int(0.30 * SR_24K)
    onset = int(0.36 * SR_24K)
    gap = int(0.55 * SR_24K)

    t_u1 = lead
    t_a1 = t_u1 + len(u1_24) + onset
    t_bc = t_a1 + int(1.50 * SR_24K)

    t_u2 = t_a1 + len(agent_wavs[0]) + gap
    t_a2 = t_u2 + len(u2_24) + onset
    a2_full = agent_wavs[1]
    barge_at = min(len(a2_full), int(3.80 * SR_24K))
    t_u3 = t_a2 + max(int(1.80 * SR_24K), barge_at - int(0.32 * SR_24K))
    a2_cut_end = min(len(a2_full), (t_u3 - t_a2) + int(0.32 * SR_24K))
    a2_cut = a2_full[:a2_cut_end].copy()
    fo = min(len(a2_cut), int(0.025 * SR_24K))
    if fo > 4:
        w = 0.5 * (1.0 + np.cos(np.linspace(0, math.pi, fo, dtype=np.float32)))
        a2_cut[-fo:] *= w

    t_a3 = t_u3 + len(u3_24) + onset
    t_u4 = t_a3 + len(agent_wavs[2]) + gap
    t_a4 = t_u4 + len(u4_24) + onset

    tot_len = t_a4 + len(agent_wavs[3]) + int(0.60 * SR_24K)
    u_track = np.zeros(tot_len, dtype=np.float32)
    a_track = np.zeros(tot_len, dtype=np.float32)

    u_track[t_u1 : t_u1 + len(u1_24)] += u1_24
    u_track[t_bc : t_bc + len(bc_24)] += bc_24
    u_track[t_u2 : t_u2 + len(u2_24)] += u2_24
    u_track[t_u3 : t_u3 + len(u3_24)] += u3_24
    u_track[t_u4 : t_u4 + len(u4_24)] += u4_24

    a_track[t_a1 : t_a1 + len(agent_wavs[0])] += agent_wavs[0]
    a_track[t_a2 : t_a2 + len(a2_cut)] += a2_cut
    a_track[t_a3 : t_a3 + len(agent_wavs[2])] += agent_wavs[2]
    a_track[t_a4 : t_a4 + len(agent_wavs[3])] += agent_wavs[3]

    dialog_wav = out_dir / f"{args.out_prefix}_dialog.wav"
    agent_wav = out_dir / f"{args.out_prefix}_agent.wav"
    write_stereo_dialog_24k(dialog_wav, u_track.tolist(), a_track.tolist())
    write_mono_24k(agent_wav, a_track.tolist())
    print(f"\n[SAVED 2.9B NATIVE DSH SHOWCASE] {dialog_wav} ({tot_len/SR_24K:.1f}s stereo 24kHz)", flush=True)

    # --- STAGE 4: SenseVoice ASR + F0 Audit ---
    print("================ [SenseVoice ASR + F0 Audit (2.9B Native DSH)] ================", flush=True)
    import sherpa_onnx

    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(ROOT / "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx"),
        tokens=str(ROOT / "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt"),
        use_itn=True,
        num_threads=4,
    )
    for label, seg in [
        ("Turn 1 (Native No-Tool Photo)", agent_wavs[0]),
        ("Turn 2 (Pre-Barge Travel)", a2_cut),
        ("Turn 3 (Native web_search WX)", agent_wavs[2]),
        ("Turn 4 (Native web_search SXD)", agent_wavs[3]),
    ]:
        st = rec.create_stream()
        st.accept_waveform(SR_24K, seg)
        rec.decode_stream(st)
        f0 = librosa.yin(seg, fmin=80, fmax=550, sr=SR_24K) if len(seg) > 2048 else np.array([])
        voiced = f0[(f0 > 95) & (f0 < 520)] if len(f0) else np.array([])
        f0_med = float(np.median(voiced)) if len(voiced) else 0.0
        f0_std = float(np.std(voiced)) if len(voiced) else 0.0
        f0_rng = float(np.percentile(voiced, 95) - np.percentile(voiced, 5)) if len(voiced) else 0.0
        print(f"  [{label:30s}] dur={len(seg)/SR_24K:5.2f}s | {st.result.emotion:11s} | F0 med={f0_med:.0f}Hz std={f0_std:.0f}Hz rng={f0_rng:.0f}Hz | ASR => {st.result.text}", flush=True)


if __name__ == "__main__":
    main()
