#!/usr/bin/env python3
"""
High-Quality 1.0x Real-Time Full-Duplex Audition & Verification Suite
for Hybrid SenseVoice-12.5Hz (Soft-Semantic CUDA Bridge) + RWKV-7 2.9B + ZipVoice TTS.

Produces studio-quality 24 kHz stereo WAVs with clear User (left-center) and Agent (right-center)
voices covering:
  1) Turn 1: Self-intro ("小明") + technical Q&A + mid-speech 160ms user backchannel ("嗯")
             -> verifies Agent does NOT falsely cut off on short backchannel!
  2) Turn 2: Multi-turn O(1) memory recall ("还记得我叫什么名字吗？") + winter dish recommendation
  3) Turn 3: Real-time mid-sentence Barge-In interruption while Agent is answering Turn 2
             -> verifies <= 400ms fade-out cutoff + instant topic switch to Beijing winter clothes!
  4) Turn 4: Natural multi-turn follow-up on Beijing business trip tips
  5) Bonus: Unscripted real human studio recordings (AISHELL-1) -> stereo full-duplex dialog WAV
"""
from __future__ import annotations

import array
import gzip
import io
import json
import math
import struct
import sys
import tarfile
import time
import wave
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.accept as A


def resample_linear(samples: List[float], src_sr: int, dst_sr: int) -> List[float]:
    if src_sr == dst_sr or len(samples) <= 1:
        return list(samples)
    ratio = src_sr / float(dst_sr)
    out_n = int(round(len(samples) / ratio))
    last = len(samples) - 1
    out: List[float] = []
    for i in range(out_n):
        p = i * ratio
        idx = int(p)
        frac = p - idx
        a = samples[min(idx, last)]
        b = samples[min(idx + 1, last)]
        out.append(a * (1.0 - frac) + b * frac)
    return out


def load_wav_16k_frames(wav_path: Path, target_rms: float = 0.095) -> Tuple[List[List[float]], List[float]]:
    """Loads mono/stereo WAV -> (16kHz 1280-sample frames, clean 24kHz float samples for stereo mix)."""
    with wave.open(str(wav_path), "rb") as wf:
        ch, sr, nf = wf.getnchannels(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(nf)
    s = array.array("h")
    s.frombytes(raw)
    mono = [x / 32768.0 for x in (s[0::ch] if ch > 1 else s)]
    cur_rms = A.rms(mono)
    if cur_rms > 1e-4 and target_rms > 0:
        g = min(2.5, target_rms / cur_rms)
        mono = [max(-0.95, min(0.95, x * g)) for x in mono]
    pcm_16k = resample_linear(mono, sr, 16000)
    pcm_24k = resample_linear(mono, sr, 24000)
    frames: List[List[float]] = []
    for off in range(0, len(pcm_16k), 1280):
        chunk = pcm_16k[off : off + 1280]
        if len(chunk) < 1280:
            chunk = chunk + [0.0] * (1280 - len(chunk))
        frames.append(chunk)
    return frames, pcm_24k


def write_mono_24k(out_path: Path, samples_24k: List[float]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array("h", [int(round(max(-0.99, min(0.99, x)) * 32767.0)) for x in samples_24k])
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm.tobytes())


def write_stereo_dialog_24k(out_path: Path, user_24k: List[float], agent_24k: List[float]) -> None:
    """Comfortable table-pan stereo mix: User slightly left (0.82/0.35), Agent slightly right (0.35/0.85)."""
    n = min(len(user_24k), len(agent_24k))
    pcm = bytearray(n * 4)
    for i in range(n):
        u = user_24k[i] * 0.90
        a = agent_24k[i] * 0.98
        left = max(-0.99, min(0.99, 0.82 * u + 0.35 * a))
        right = max(-0.99, min(0.99, 0.35 * u + 0.85 * a))
        struct.pack_into("<hh", pcm, i * 4, int(round(left * 32767.0)), int(round(right * 32767.0)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(bytes(pcm))


def step_realtime(cli: A.StreamClient, fr_16k: List[float]) -> Tuple[dict, Tuple[float, ...]]:
    t0 = time.perf_counter()
    meta, pcm_24k = cli.step(fr_16k)
    dt = time.perf_counter() - t0
    if dt < 0.080:
        time.sleep(0.080 - dt)
    return meta, pcm_24k


def run_studio_4turn_showcase(cli: A.StreamClient, turns_dir: Path, out_dir: Path) -> None:
    print("\n================ [TEST 1: 4-Turn Studio Full-Duplex Showcase] ================", flush=True)
    u1_fr, _ = load_wav_16k_frames(turns_dir / "u1_intro_rwkv.wav", target_rms=0.095)
    bc_fr, _ = load_wav_16k_frames(turns_dir / "u_bc_en.wav", target_rms=0.075)
    bc_fr = bc_fr[:2]  # exact 160ms (2-frame) backchannel
    u2_fr, _ = load_wav_16k_frames(turns_dir / "u2_memory_food.wav", target_rms=0.095)
    u3_fr, _ = load_wav_16k_frames(turns_dir / "u3_barge_beijing.wav", target_rms=0.110)
    u4_fr, _ = load_wav_16k_frames(turns_dir / "u4_followup_tips.wav", target_rms=0.095)

    sil_fr = [0.0] * 1280
    cli.reset()

    user_16k_track: List[float] = []
    agent_24k_track: List[float] = []
    all_lat: List[float] = []
    turn_texts: List[str] = ["", "", "", ""]
    active_turn_idx = 0

    def cur_t() -> float:
        return (len(user_16k_track) // 1280) * 0.08

    def push(fr: List[float], label: str = "") -> Tuple[dict, Tuple[float, ...]]:
        t_s = cur_t()
        meta, pcm = step_realtime(cli, fr)
        user_16k_track.extend(fr)
        agent_24k_track.extend(pcm)
        all_lat.append(meta["lat_ms"])
        if label:
            print(f"  [t={t_s:6.2f}s] >>> {label}", flush=True)
        if meta["text"]:
            turn_texts[active_turn_idx] += meta["text"]
        if meta["fade_out"]:
            print(f"  [t={t_s:6.2f}s] <<< [Agent BARGE-IN SMOOTH FADE-OUT]", flush=True)
        return meta, pcm

    # Lead-in silence (0.24s)
    for _ in range(3):
        push(sil_fr)

    # --- TURN 1: Intro ("小明") + Technical Q + Mid-Speech 160ms Backchannel ---
    active_turn_idx = 0
    for i, fr in enumerate(u1_fr):
        push(fr, "USER Turn 1 START (自我介绍小明 + 语音对话关键点)" if i == 0 else "")
    t1_user_end = cur_t()
    print(f"  [t={t1_user_end:6.2f}s] --- USER Turn 1 END", flush=True)

    t1_first_tok = -1.0
    t1_first_aud = -1.0
    spoken_1 = 0
    injected_bc = False
    bc_cut_false = False
    quiet_1 = 0
    for _ in range(180):
        m, _ = push(sil_fr)
        if m["text"] and t1_first_tok < 0:
            t1_first_tok = cur_t() - t1_user_end
        if not m["is_silent"] and not m["fade_out"]:
            if t1_first_aud < 0:
                t1_first_aud = cur_t() - t1_user_end
            spoken_1 += 1
            quiet_1 = 0
            if spoken_1 == 10 and not injected_bc:
                injected_bc = True
                for bi, bfr in enumerate(bc_fr):
                    push(bfr, "USER 160ms Backchannel ('嗯') OVERLAID mid-speech!" if bi == 0 else "")
                m_chk, _ = push(sil_fr)
                if m_chk["is_silent"] or m_chk["fade_out"]:
                    bc_cut_false = True
                else:
                    print(f"  [t={cur_t():6.2f}s] [OK] Agent continued speaking cleanly after 160ms backchannel!", flush=True)
        else:
            if spoken_1 > 8:
                quiet_1 += 1
                if quiet_1 >= 10:
                    break
    print(
        f"  [TURN 1 DONE] first_tok={t1_first_tok*1000:.0f}ms | first_audio={t1_first_aud*1000:.0f}ms | "
        f"bc_ok={not bc_cut_false} | Agent: {turn_texts[0]}",
        flush=True,
    )

    # Brief natural breath pause (0.48s)
    for _ in range(6):
        push(sil_fr)

    # --- TURN 2: Multi-Turn Memory ("还记得我叫什么名字吗?") + Winter Dish ---
    active_turn_idx = 1
    for i, fr in enumerate(u2_fr):
        push(fr, "USER Turn 2 START (记忆回查'小明' + 冬天热乎菜)" if i == 0 else "")
    t2_user_end = cur_t()
    print(f"  [t={t2_user_end:6.2f}s] --- USER Turn 2 END", flush=True)

    # Wait until Agent has answered the name AND started recommending the dish (~3.6s of active audio),
    # THEN User interrupts mid-sentence (Turn 3 Barge-In)!
    spoken_2 = 0
    for _ in range(130):
        m, _ = push(sil_fr)
        if not m["is_silent"] and not m["fade_out"]:
            spoken_2 += 1
            if spoken_2 >= 42:  # ~3.36s into Turn 2 spoken audio -> interrupt right mid-sentence!
                break
    print(f"  [TURN 2 PRE-BARGE] spoken={spoken_2*0.08:.2f}s | Agent so far: {turn_texts[1]}", flush=True)

    # --- TURN 3: Real-Time Mid-Sentence Barge-In -> Beijing Winter Clothes ---
    active_turn_idx = 2
    barge_stop_frames = -1
    for i, fr in enumerate(u3_fr):
        m, pcm = push(fr, "USER Turn 3 BARGE-IN START (打断换话题：明天去北京出差穿什么)" if i == 0 else "")
        if barge_stop_frames < 0 and (m["fade_out"] or m["is_silent"] or A.rms(pcm) < 1e-4):
            barge_stop_frames = i + 1
    t3_user_end = cur_t()
    print(
        f"  [t={t3_user_end:6.2f}s] --- USER Turn 3 BARGE-IN END (Agent stopped in {barge_stop_frames * 80}ms!)",
        flush=True,
    )

    spoken_3 = 0
    quiet_3 = 0
    for _ in range(180):
        m, _ = push(sil_fr)
        if not m["is_silent"] and not m["fade_out"]:
            spoken_3 += 1
            quiet_3 = 0
        elif spoken_3 > 8:
            quiet_3 += 1
            if quiet_3 >= 10:
                break
    print(f"  [TURN 3 DONE] Agent: {turn_texts[2]}", flush=True)

    # Brief natural breath pause (0.48s)
    for _ in range(6):
        push(sil_fr)

    # --- TURN 4: Multi-Turn Follow-up on Beijing Business Trip ---
    active_turn_idx = 3
    for i, fr in enumerate(u4_fr):
        push(fr, "USER Turn 4 START (追问：北京出差实用建议)" if i == 0 else "")
    t4_user_end = cur_t()
    print(f"  [t={t4_user_end:6.2f}s] --- USER Turn 4 END", flush=True)

    spoken_4 = 0
    quiet_4 = 0
    for _ in range(180):
        m, _ = push(sil_fr)
        if not m["is_silent"] and not m["fade_out"]:
            spoken_4 += 1
            quiet_4 = 0
        elif spoken_4 > 8:
            quiet_4 += 1
            if quiet_4 >= 12:
                break
    print(f"  [TURN 4 DONE] Agent: {turn_texts[3]}", flush=True)

    # Trailing 0.4s tail
    for _ in range(5):
        push(sil_fr)

    user_24k_track = resample_linear(user_16k_track, 16000, 24000)
    dialog_wav = out_dir / "hybrid_rwkv7_studio_duplex_dialog.wav"
    user_wav = out_dir / "hybrid_rwkv7_studio_user_only.wav"
    agent_wav = out_dir / "hybrid_rwkv7_studio_agent_only.wav"
    write_stereo_dialog_24k(dialog_wav, user_24k_track, agent_24k_track)
    write_mono_24k(user_wav, user_24k_track)
    write_mono_24k(agent_wav, agent_24k_track)

    lat_s = sorted(all_lat)
    avg_ms = sum(lat_s) / max(1, len(lat_s))
    p95_ms = lat_s[int(0.95 * (len(lat_s) - 1))]
    dur_s = len(agent_24k_track) / 24000.0
    print(
        f"\n[SAVED STUDIO SHOWCASE] {dialog_wav} ({dur_s:.1f}s stereo 24kHz) | "
        f"avg={avg_ms:.1f}ms p95={p95_ms:.1f}ms | barge_stop={barge_stop_frames * 80}ms | bc_ok={not bc_cut_false}",
        flush=True,
    )


def run_real_human_aishell_test(cli: A.StreamClient, out_dir: Path) -> None:
    print("\n================ [TEST 2: Real Human Studio Recordings (AISHELL-1)] ================", flush=True)
    jsonl_p = ROOT / "models/datasets/cn_large/aishell/aishell_cuts_train.00000000.jsonl.gz"
    tar_p = ROOT / "models/datasets/cn_large/aishell/aishell_cuts_train.00000000.tar.gz"
    if not (jsonl_p.exists() and tar_p.exists()):
        print("[Skip] AISHELL archive not found.", flush=True)
        return

    text_map = {}
    with gzip.open(jsonl_p, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            rid = obj.get("recording", {}).get("id", "")
            sups = obj.get("supervisions", [])
            if rid and sups:
                text_map[rid] = sups[0].get("text", "")

    human_utts: List[Tuple[str, str, List[List[float]]]] = []
    with tarfile.open(tar_p, "r:gz") as tf:
        for m in tf:
            if not (m.isfile() and m.name.endswith(".wav")):
                continue
            rid = Path(m.name).stem
            txt = text_map.get(rid, "").replace(" ", "")
            if len(txt) < 12 or len(txt) > 26:
                continue
            raw_bytes = tf.extractfile(m).read()
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                sr = wf.getframerate()
                raw = wf.readframes(wf.getnframes())
            s = array.array("h")
            s.frombytes(raw)
            mono = [x / 32768.0 for x in s]
            if len(mono) < sr * 2.5 or len(mono) > sr * 6.0:
                continue
            rms_v = A.rms(mono)
            if rms_v < 0.015:
                continue
            g = min(2.5, 0.090 / rms_v)
            mono = [max(-0.95, min(0.95, x * g)) for x in mono]
            pcm_16k = resample_linear(mono, sr, 16000)
            frames: List[List[float]] = []
            for off in range(0, len(pcm_16k), 1280):
                ck = pcm_16k[off : off + 1280]
                if len(ck) < 1280:
                    ck = ck + [0.0] * (1280 - len(ck))
                frames.append(ck)
            human_utts.append((rid, txt, frames))
            if len(human_utts) >= 2:
                break

    sil_fr = [0.0] * 1280
    cli.reset()
    u_16k: List[float] = []
    a_24k: List[float] = []
    for _ in range(3):
        _, pcm = step_realtime(cli, sil_fr)
        u_16k.extend(sil_fr)
        a_24k.extend(pcm)

    for idx, (rid, gt_txt, u_fr) in enumerate(human_utts):
        print(f"  [Human Utt {idx + 1}] ({rid}) GT: {gt_txt}", flush=True)
        for fr in u_fr:
            _, pcm = step_realtime(cli, fr)
            u_16k.extend(fr)
            a_24k.extend(pcm)
        reply = ""
        spoken = 0
        quiet = 0
        for _ in range(160):
            m, pcm = step_realtime(cli, sil_fr)
            u_16k.extend(sil_fr)
            a_24k.extend(pcm)
            if m["text"]:
                reply += m["text"]
            if not m["is_silent"] and not m["fade_out"]:
                spoken += 1
                quiet = 0
            elif spoken > 8:
                quiet += 1
                if quiet >= 10:
                    break
        print(f"  [Agent Reply {idx + 1}] {reply}", flush=True)
        for _ in range(6):
            _, pcm = step_realtime(cli, sil_fr)
            u_16k.extend(sil_fr)
            a_24k.extend(pcm)

    out_wav = out_dir / "hybrid_rwkv7_real_human_dialog.wav"
    write_stereo_dialog_24k(out_wav, resample_linear(u_16k, 16000, 24000), a_24k)
    print(f"[SAVED REAL HUMAN DIALOG] {out_wav} ({len(a_24k)/24000.0:.1f}s stereo 24kHz)", flush=True)


def main() -> None:
    turns_dir = ROOT / "models/demo_dataset/user_turns_studio"
    out_dir = ROOT / "models/demo_dataset"
    cli = A.StreamClient(
        thinker_ckpt="",
        talker_backend="zipvoice",
        talker_ckpt="",
        kokoro_dir=str(ROOT / "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"),
        kokoro_sid=47,
        temp=0.55,
        top_p=0.85,
        rep_pen=1.15,
        conv_mode=False,
        thinker_model=str(ROOT / "models/rwkv7-g1m-2.9b-20261130-ctx65536.pth"),
        sensevoice_enc=str(ROOT / "models/sensevoice_enc_12p5hz"),
    )
    try:
        run_studio_4turn_showcase(cli, turns_dir, out_dir)
        run_real_human_aishell_test(cli, out_dir)
    finally:
        cli.close()


if __name__ == "__main__":
    main()
