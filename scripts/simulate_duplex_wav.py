#!/usr/bin/env python3
"""
End-to-End 1.0x Real-Time Full-Duplex Simulation Recorder (Zero Web Server Required).

Feeds real human user utterances into `build/duplex_s2s_cli --stream-stdio` at exact 1.0x
real-time 12.5 Hz (80 ms/frame) and produces ready-to-audition stereo WAVs with:
  - Immediate start at t = 0.24s (zero long leading dead air),
  - Natural stereo table-pan (User left-center, Agent right-center) so both sides of the
    full-duplex conversation are clearly audible on speakers or headphones,
  - Event-driven multi-turn flow demonstrating:
      1) Turn-1 real human question -> prompt, fluent Agent answer,
      2) Short 160ms user backchannel mid-sentence -> Agent continues smoothly without cutting,
      3) Turn-2 question -> Agent starts speaking -> User interrupts mid-sentence (Barge-in) ->
         Agent stops in <= 400ms with smooth fade-out and answers the new question!
"""

from __future__ import annotations

import argparse
import struct
import sys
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


def write_comfortable_stereo_24k(
    out_path: Path,
    user_16k: List[float],
    agent_24k: List[float],
) -> None:
    user_24k = resample_linear(user_16k, 16000, 24000)
    n = min(len(user_24k), len(agent_24k))
    pcm = bytearray(n * 4)
    for i in range(n):
        u = user_24k[i] * 0.85
        a = agent_24k[i] * 0.95
        left = max(-0.99, min(0.99, 0.80 * u + 0.32 * a))
        right = max(-0.99, min(0.99, 0.32 * u + 0.80 * a))
        struct.pack_into("<hh", pcm, i * 4, int(round(left * 32767.0)), int(round(right * 32767.0)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(bytes(pcm))


def extract_clean_real_user_turns() -> Tuple[List[List[float]], List[List[float]], List[List[float]], List[List[float]]]:
    """Auto-locate 3 contiguous >=2.5s real-human user speech turns + 1 short backchannel from held-out dc_val."""
    found: List[List[List[float]]] = []
    for widx in range(10):
        wp = A.VAL_DIR / f"{widx}.wav"
        if not wp.exists():
            continue
        all_fr = A.load_user_16k_frames(wp, max_sec=28.0)
        beg = -1
        sil_gap = 0
        for i, fr in enumerate(all_fr):
            if A.rms(fr) >= 0.020:
                if beg < 0:
                    beg = i
                sil_gap = 0
            elif beg >= 0:
                sil_gap += 1
                if sil_gap >= 8:  # >=0.64s pause ends utterance
                    end = i - sil_gap + 1
                    dur_fr = end - beg
                    if 32 <= dur_fr <= 65:  # 2.5s .. 5.2s natural spoken turn
                        seg = all_fr[beg:end]
                        flat = [x for f in seg for x in f]
                        gain = min(1.5, 0.042 / max(1e-4, A.rms(flat)))
                        found.append([[max(-0.95, min(0.95, x * gain)) for x in f] for f in seg])
                        break
                    beg = -1
                    sil_gap = 0
        if len(found) >= 3:
            break

    assert len(found) >= 3, f"Expected >=3 real user turns in dc_val, got {len(found)}"
    turn1, turn2, turn3_raw = found[0], found[1], found[2]
    # Make turn3 foreground-loud (~0.085 RMS) so it cleanly triggers <=400ms barge-in
    r3 = A.rms([x for f in turn3_raw for x in f])
    g3 = min(3.0, 0.085 / max(1e-4, r3))
    turn3_barge = [[max(-0.95, min(0.95, x * g3)) for x in f] for f in turn3_raw]
    # Make 2-frame backchannel clearly audible (~0.065 RMS) to prove 160ms does NOT falsely abort speech
    bc_2fr = [[max(-0.95, min(0.95, x * 1.55)) for x in f] for f in turn1[:2]]
    return turn1, bc_2fr, turn2, turn3_barge


def step_realtime(cli: A.StreamClient, fr: List[float]) -> Tuple[dict, Tuple[float, ...]]:
    t0 = time.perf_counter()
    meta, pcm = cli.step(fr)
    elapsed = time.perf_counter() - t0
    if elapsed < 0.080:
        time.sleep(0.080 - elapsed)
    return meta, pcm


def run_event_driven_duplex_showcase(cli: A.StreamClient, out_dir: Path) -> Path:
    print("[sim 1/2] Running 1.0x real-time multi-turn Full-Duplex showcase (Q&A + Backchannel + Mid-Sentence Barge-In)...", flush=True)
    u1, bc_2fr, u2, u3_barge = extract_clean_real_user_turns()
    sil_fr = [0.0] * 1280

    cli.reset()
    user_16k_all: List[float] = []
    agent_24k_all: List[float] = []
    timeline: List[str] = []

    def push(fr: List[float], note: str = "") -> Tuple[dict, Tuple[float, ...]]:
        t_sec = (len(user_16k_all) // 1280) * 0.08
        meta, pcm = step_realtime(cli, fr)
        user_16k_all.extend(fr)
        agent_24k_all.extend(pcm)
        if note:
            timeline.append(f"  t={t_sec:5.2f}s [{note}]")
        if meta["text"]:
            timeline.append(f"  t={t_sec:5.2f}s Agent+={meta['text']!r}")
        if meta["fade_out"]:
            timeline.append(f"  t={t_sec:5.2f}s [Agent smooth fade-out]")
        return meta, pcm

    # 0.24s lead-in (zero dead waiting!)
    for _ in range(3):
        push(sil_fr)

    # --- Stage 1: User asks Turn-1 question -> Agent starts answering -> 160ms Backchannel mid-speech ---
    for idx, fr in enumerate(u1):
        push(fr, "USER Turn-1 Question START" if idx == 0 else "")
    timeline.append(f"  t={(len(user_16k_all)//1280)*0.08:5.2f}s [USER Turn-1 Question END]")

    spoken_1 = 0
    injected_bc = False
    quiet_after_1 = 0
    for _ in range(110):  # max 8.8s for Turn-1 reply
        m, _ = push(sil_fr)
        if not m["is_silent"]:
            spoken_1 += 1
            quiet_after_1 = 0
            if spoken_1 == 12 and not injected_bc:
                injected_bc = True
                push(bc_2fr[0], "USER 160ms Backchannel mid-speech (must NOT cut Agent)")
                if len(bc_2fr) > 1:
                    push(bc_2fr[1])
        elif spoken_1 > 0:
            quiet_after_1 += 1
            if quiet_after_1 >= 8:  # 0.64s natural pause after Turn-1 reply finishes -> immediately next turn!
                break

    # --- Stage 2: User asks Turn-2 -> Agent speaks -> User INTERRUPTS MID-SENTENCE (Barge-in)! ---
    for idx, fr in enumerate(u2):
        push(fr, "USER Turn-2 Question START" if idx == 0 else "")
    timeline.append(f"  t={(len(user_16k_all)//1280)*0.08:5.2f}s [USER Turn-2 Question END]")

    active_streak = 0
    for _ in range(75):
        m, _ = push(sil_fr)
        if not m["is_silent"] and not m["fade_out"]:
            active_streak += 1
            if active_streak >= 14:  # Agent is 1.12s deep into active speech -> interrupt RIGHT NOW!
                break
        else:
            active_streak = 0

    # --- Stage 3: Mid-Sentence Barge-In! ---
    barge_stop_frames = -1
    for idx, fr in enumerate(u3_barge):
        m, pcm = push(fr, "USER MID-SENTENCE BARGE-IN START" if idx == 0 else "")
        if barge_stop_frames < 0 and (m["is_silent"] or m["fade_out"] or A.rms(pcm) < 1e-4):
            barge_stop_frames = idx + 1
    timeline.append(
        f"  t={(len(user_16k_all)//1280)*0.08:5.2f}s [USER BARGE-IN END | Agent stopped in {barge_stop_frames*80}ms]"
    )

    # Let Agent answer the barge-in turn + crisp 2.0s quiet tail
    spoken_3 = 0
    quiet_after_3 = 0
    for _ in range(110):
        m, _ = push(sil_fr)
        if not m["is_silent"]:
            spoken_3 += 1
            quiet_after_3 = 0
        elif spoken_3 > 0:
            quiet_after_3 += 1
            if quiet_after_3 >= 25:  # 2.0s clean quiet tail
                break

    out_mix = out_dir / "sim_full_duplex_dialog.wav"
    write_comfortable_stereo_24k(out_mix, user_16k_all, agent_24k_all)
    print(f"[sim 1/2] Saved {out_mix} ({len(agent_24k_all)/24000:.1f}s)", flush=True)
    for line in timeline:
        if "Agent+=" not in line:
            print(line)
    agent_chars = [line.split("Agent+=")[1].strip("'") for line in timeline if "Agent+=" in line]
    print(f"  [Turn-1..3 Agent total text]: {''.join(agent_chars)}", flush=True)
    return out_mix


def run_real_continuous_conv(cli: A.StreamClient, wav_idx: int, out_dir: Path, max_sec: float = 26.0) -> Path:
    print(f"[sim 2/2] Running 1.0x real-time unedited held-out conversation ({wav_idx}.wav, leading silence trimmed)...", flush=True)
    raw_frames = A.load_user_16k_frames(A.VAL_DIR / f"{wav_idx}.wav", max_sec + 6.0)
    first_active = 0
    for i, fr in enumerate(raw_frames):
        if A.rms(fr) >= 0.018:
            first_active = max(0, i - 3)
            break
    frames = raw_frames[first_active : first_active + int(max_sec / 0.08)]

    cli.reset()
    user_16k_all: List[float] = []
    agent_24k_all: List[float] = []
    txts: List[str] = []
    for fr in frames:
        meta, pcm = step_realtime(cli, fr)
        user_16k_all.extend(fr)
        agent_24k_all.extend(pcm)
        if meta["text"]:
            txts.append(meta["text"])

    out_mix = out_dir / f"sim_real_human_{wav_idx}.wav"
    write_comfortable_stereo_24k(out_mix, user_16k_all, agent_24k_all)
    print(f"[sim 2/2] Saved {out_mix} ({len(agent_24k_all)/24000:.1f}s) | Agent text: {''.join(txts)}", flush=True)
    return out_mix


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thinker-ckpt", default=str(ROOT / "models/checkpoints/thinker_s2_clean_pure.pth"))
    ap.add_argument("--talker-backend", choices=["zipvoice", "kokoro", "rwkv"], default="zipvoice")
    ap.add_argument("--out-dir", default=str(ROOT / "models/datasets/dc_val"))
    args = ap.parse_args()

    cli = A.StreamClient(
        args.thinker_ckpt,
        args.talker_backend,
        str(ROOT / "models/checkpoints/talker_aplus_s3b_b.pth"),
        str(ROOT / "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"),
        47,
        0.68,
        0.88,
        1.15,
    )
    try:
        out_dir = Path(args.out_dir)
        run_real_continuous_conv(cli, 4, out_dir, max_sec=26.0)
        run_event_driven_duplex_showcase(cli, out_dir)
    finally:
        cli.close()


if __name__ == "__main__":
    main()
