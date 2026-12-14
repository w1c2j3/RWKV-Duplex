#!/usr/bin/env python3
"""Generate clean 4-Turn Stereo 24kHz Full-Duplex Showcase in March 7th (三月七) Persona & Voice.

Pipeline:
  - Thinker : PyTorch `RWKV-Vibe/rwkv_lightning` RWKV-7 2.9B (GemLite INT8, 7.6ms/tok CUDA Graph)
  - Ear     : Streaming GPU SenseVoice-12.5Hz Soft-Semantic Bridge
  - Live Web: Async Open-Meteo real-time Beijing weather
  - Voice   : `Qwen/Qwen3-TTS-12Hz-1.7B-Base` Zero-Shot ICL Voice Clone (4-emotion 48kHz dry studio March 7th bank)
"""
from __future__ import annotations

import gc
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
    turns_dir = ROOT / "models/demo_dataset/user_turns_studio"
    out_dir = ROOT / "models/demo_dataset"

    u1_fr, _ = load_wav_16k_frames(turns_dir / "u1_intro_rwkv.wav", target_rms=0.095)
    bc_fr, _ = load_wav_16k_frames(turns_dir / "u_bc_en.wav", target_rms=0.075)
    bc_fr = bc_fr[:2]  # 160ms backchannel
    u2_fr, _ = load_wav_16k_frames(turns_dir / "u2_memory_food.wav", target_rms=0.095)
    u3_fr, _ = load_wav_16k_frames(turns_dir / "u3_barge_beijing.wav", target_rms=0.110)
    u4_fr, _ = load_wav_16k_frames(turns_dir / "u4_followup_tips.wav", target_rms=0.095)
    sil_fr = [0.0] * 1280

    # --- STAGE 1: Genuine RWKV-7 2.9B GemLite INT8 (March 7th persona) + SenseVoice-12.5Hz + Live Open-Meteo ---
    print("[Stage 1] Running RWKV-7 2.9B (GemLite INT8, March 7th persona) + SenseVoice-12.5Hz + Live Open-Meteo...", flush=True)
    orig_clone_cls = lde.ExpressiveQwen3VoiceCloneTTS
    lde.ExpressiveQwen3VoiceCloneTTS = _CaptureTTS  # type: ignore[assignment]
    eng = lde.PyTorchLightningDuplexEngine(
        model_path=ROOT / "models/rwkv7-g1m-2.9b-gemlite-int8.pth",
        quant_mode="gemlite",
        tts_backend="qwen3_clone",
        persona="march7th",
        temperature=0.50,
        top_p=0.82,
        enable_search=True,
    )
    lde.ExpressiveQwen3VoiceCloneTTS = orig_clone_cls

    turn_replies: List[List[Tuple[str, str]]] = []
    for idx, frs in enumerate([u1_fr, u2_fr, u3_fr, u4_fr], 1):
        eng.tts.captured.clear()
        for fr in frs:
            eng.step_frame_80ms(fr)
        for _ in range(80):
            eng.step_frame_80ms(sil_fr)
            if eng._gen_thread is not None and eng._gen_thread.is_alive():
                time.sleep(0.05)
            elif eng.tts.captured:
                break
        if eng._gen_thread is not None and eng._gen_thread.is_alive():
            eng._gen_thread.join(timeout=8.0)
        sents = list(eng.tts.captured)
        turn_replies.append(sents)
        print(f"  [Turn {idx} March7th RWKV-7] {sents}", flush=True)

    eng.close()
    del eng
    gc.collect()
    torch.cuda.empty_cache()

    # --- STAGE 2: FasterQwen3TTS 1.7B-Base Zero-Shot ICL Voice Clone (March 7th 48kHz Studio Dry Bank) ---
    print("\n[Stage 2] Synthesizing March 7th (三月七) 4-turn replies via Qwen3-TTS-12Hz-1.7B-Base ICL...", flush=True)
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
            max_toks = min(260, max(56, int(n_chars * 7.5) + 28))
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

    # --- STAGE 3: Mix exact Full-Duplex Stereo 24kHz Timeline (Left=User, Right=March 7th) ---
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
    t_bc = t_a1 + int(1.20 * SR_24K)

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

    dialog_wav = out_dir / "pytorch_lightning_march7th_dialog.wav"
    agent_wav = out_dir / "pytorch_lightning_march7th_agent.wav"
    write_stereo_dialog_24k(dialog_wav, u_track.tolist(), a_track.tolist())
    write_mono_24k(agent_wav, a_track.tolist())
    print(f"\n[SAVED MARCH 7TH SHOWCASE] {dialog_wav} ({tot_len/SR_24K:.1f}s stereo 24kHz)", flush=True)

    # --- STAGE 4: SenseVoice ASR + F0 Prosody Audit ---
    print("================ [SenseVoice ASR + F0 Audit (March 7th)] ================", flush=True)
    import sherpa_onnx

    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(ROOT / "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx"),
        tokens=str(ROOT / "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt"),
        use_itn=True,
        num_threads=4,
    )
    for label, seg in [
        ("Turn 1", agent_wavs[0]),
        ("Turn 2 (pre-barge)", a2_cut),
        ("Turn 3 (Live Beijing Weather)", agent_wavs[2]),
        ("Turn 4 (Beijing Tips)", agent_wavs[3]),
    ]:
        st = rec.create_stream()
        st.accept_waveform(SR_24K, seg)
        rec.decode_stream(st)
        f0 = librosa.yin(seg, fmin=80, fmax=550, sr=SR_24K) if len(seg) > 2048 else np.array([])
        voiced = f0[(f0 > 95) & (f0 < 520)] if len(f0) else np.array([])
        f0_med = float(np.median(voiced)) if len(voiced) else 0.0
        f0_std = float(np.std(voiced)) if len(voiced) else 0.0
        f0_rng = float(np.percentile(voiced, 95) - np.percentile(voiced, 5)) if len(voiced) else 0.0
        print(f"  [{label:28s}] dur={len(seg)/SR_24K:5.2f}s | {st.result.emotion:11s} | F0 med={f0_med:.0f}Hz std={f0_std:.0f}Hz rng={f0_rng:.0f}Hz | ASR => {st.result.text}", flush=True)


if __name__ == "__main__":
    main()
