#!/usr/bin/env python3
"""Unified 4-Metric Full-Duplex Acceptance Suite (runs against exact live --stream-stdio engine).

Outputs 4 clear PASS/FAIL lines:
  [1/4] 听得懂 (Auditory Conditioning) : Distinct input-conditioned replies across held-out user audio (>= 80%)
  [2/4] 会回答 (Substantive Reply)     : >= 80% reply rate (>=4 non-filler chars), non-filler >= 80%, 0 event tags
  [3/4] 会双工 (Full-Duplex Dynamics)  : (a) 8s silence quiet, (b) barge-in stop <= 400ms, (c) 200ms backchannel no false cut
  [4/4] 够实时 (Real-Time & Audio)     : End-to-end Thinker+Talker+Mimi avg < 80ms & p95 < 80ms, clean 24kHz audio

Usage:
  python3 scripts/accept.py --thinker-ckpt models/checkpoints/thinker_s2_clean.pth \
                            --talker-ckpt models/checkpoints/talker_aplus_s3b_b.pth
"""
import argparse
import math
import re
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
VAL_DIR = ROOT / "models/datasets/dc_val"
FILLER = set("嗯啊哦呃对哎呀诶哈嘿唉哇呢吧嘛哟喔额")
EVENT_TAGS = ("咂嘴", "吸气", "吸鼻", "迟疑", "笑声", "杂音", "清嗓", "叹气", "口水", "咳嗽")
CJK = re.compile(r"[\u4e00-\u9fff]")


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError(f"Engine closed early ({len(buf)}/{n} bytes)")
        buf.extend(chunk)
    return bytes(buf)


class StreamClient:
    def __init__(
        self,
        thinker_ckpt: str,
        talker_backend: str,
        talker_ckpt: str,
        kokoro_dir: str,
        kokoro_sid: int,
        temp: float,
        top_p: float,
        rep_pen: float,
        conv_mode: bool = False,
        thinker_model: str = "",
        talker_model: str = "",
        sensevoice_enc: str = "",
        ignore_thinker_hidden: bool = False,
    ):
        eff_thinker = thinker_model or str(ROOT / "models/rwkv7-g1m-2.9b-20261130-ctx65536.pth")
        eff_talker = talker_model or str(ROOT / "models/rwkv7-g1d-0.4b-20260210-ctx8192.pth")
        if conv_mode:
            mdir = kokoro_dir
            if talker_backend == "kokoro" and "zipvoice" in mdir:
                mdir = str(ROOT / "models/kokoro-multi-lang-v1_1")
            cmd = [
                str(ROOT / "build/duplex_s2s_cli"),
                "--conv-mode",
                "--stream-stdio",
                "--thinker", eff_thinker,
                "--vocab", str(ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--talker-kokoro", mdir,
                "--kokoro-sid", str(kokoro_sid),
                "--temperature", str(temp),
                "--top-p", str(top_p),
                "--rep-penalty", str(rep_pen),
                "--seed", "42",
            ]
        else:
            cmd = [
                str(ROOT / "build/duplex_s2s_cli"),
                "--stream-stdio",
                "--thinker", eff_thinker,
                "--vocab", str(ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"),
                "--temperature", str(temp),
                "--top-p", str(top_p),
                "--rep-penalty", str(rep_pen),
                "--seed", "42",
            ]
            if thinker_ckpt:
                cmd += ["--thinker-ckpt", thinker_ckpt]
            if sensevoice_enc:
                cmd += ["--sensevoice-enc", sensevoice_enc]
            if not (sensevoice_enc and talker_backend in ("zipvoice", "kokoro")):
                cmd += ["--mimi", str(ROOT / "models/mimi/model.safetensors")]
            if talker_backend in ("zipvoice", "kokoro"):
                mdir = kokoro_dir
                if talker_backend == "kokoro" and "zipvoice" in mdir:
                    mdir = str(ROOT / "models/kokoro-multi-lang-v1_1")
                cmd += ["--talker-kokoro", mdir, "--kokoro-sid", str(kokoro_sid)]
            else:
                cmd += [
                    "--talker", eff_talker,
                    "--talker-ckpt", talker_ckpt,
                    "--talker-continuous",
                    "--talker-temp", "0.0",
                    "--talker-top-k", "1",
                ]
                if ignore_thinker_hidden:
                    cmd.append("--talker-ignore-thinker-hidden")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        magic, self.in_sr, self.out_sr, self.in_f, self.out_f = struct.unpack("<4siiii", read_exact(self.proc.stdout, 20))
        if magic != b"RDX1":
            raise RuntimeError(f"Bad handshake: {magic!r}")

    def reset(self) -> None:
        self.proc.stdin.write(b"\x02")
        self.proc.stdin.flush()
        if read_exact(self.proc.stdout, 1) != b"\x02":
            raise RuntimeError("Bad reset ack")

    def step(self, pcm_1280: List[float]) -> Tuple[dict, Tuple[float, ...]]:
        self.proc.stdin.write(b"\x01" + struct.pack(f"<{self.in_f}f", *pcm_1280))
        self.proc.stdin.flush()
        msg_type, is_sil, fade, _, tok_id, tool_tok, lat_ms, tlen = struct.unpack(
            "<BBBBiifI", read_exact(self.proc.stdout, 20)
        )
        if msg_type != 1:
            raise RuntimeError(f"Unexpected msg_type={msg_type}")
        txt = read_exact(self.proc.stdout, tlen).decode("utf-8", "replace") if tlen > 0 else ""
        pcm_out = struct.unpack(f"<{self.out_f}f", read_exact(self.proc.stdout, self.out_f * 4))
        return {
            "is_silent": bool(is_sil),
            "fade_out": bool(fade),
            "tok_id": tok_id,
            "lat_ms": float(lat_ms),
            "text": txt,
        }, pcm_out

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"\x00")
                self.proc.stdin.flush()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()


def load_user_16k_frames(wav_path: Path, max_sec: float = 28.0, frame_len: int = 1280) -> List[List[float]]:
    with wave.open(str(wav_path), "rb") as w:
        ch, sr, nf = w.getnchannels(), w.getframerate(), w.getnframes()
        take = min(nf, int(max_sec * sr))
        raw = w.readframes(take)
    ints = struct.unpack(f"<{take * ch}h", raw)
    right = [v / 32768.0 for v in (ints[1::2] if ch >= 2 else ints)]
    if sr != 16000 and len(right) > 1:
        ratio = sr / 16000.0
        out_n = int(len(right) / ratio)
        last = len(right) - 1
        res = []
        for i in range(out_n):
            p = i * ratio
            idx = int(p)
            frac = p - idx
            res.append(right[min(idx, last)] * (1.0 - frac) + right[min(idx + 1, last)] * frac)
        right = res
    rem = len(right) % frame_len
    if rem:
        right.extend([0.0] * (frame_len - rem))
    return [right[i : i + frame_len] for i in range(0, len(right), frame_len)]


def save_wav_24k(path: Path, samples: List[float]) -> None:
    ints = [max(-32768, min(32767, int(round(v * 32767.0)))) for v in samples]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(struct.pack(f"<{len(ints)}h", *ints))


def rms(vals) -> float:
    return math.sqrt(sum(v * v for v in vals) / max(1, len(vals)))


def char_ngrams(s: str, n: int = 2) -> set:
    c = "".join(CJK.findall(s))
    if len(c) < n:
        return {c} if c else set()
    return {c[i : i + n] for i in range(len(c) - n + 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--conv-mode", action="store_true", help="Test Route-1 Real Conversational Full-Duplex mode")
    ap.add_argument("--thinker-model", default="")
    ap.add_argument("--thinker-ckpt", default="")
    ap.add_argument("--sensevoice-enc", default="")
    ap.add_argument("--talker-model", default="")
    ap.add_argument("--talker-backend", choices=["zipvoice", "kokoro", "rwkv"], default="zipvoice")
    ap.add_argument("--talker-ckpt", default=str(ROOT / "models/checkpoints/talker_aplus_s3b_b.pth"))
    ap.add_argument("--ignore-thinker-hidden", action="store_true")
    ap.add_argument("--kokoro-dir", default=str(ROOT / "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"))
    ap.add_argument("--kokoro-sid", type=int, default=47)
    ap.add_argument("--n-convs", type=int, default=6)
    ap.add_argument("--max-sec", type=float, default=28.0)
    ap.add_argument("--temperature", type=float, default=0.60)
    ap.add_argument("--top-p", type=float, default=0.85)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    args = ap.parse_args()
    if not args.conv_mode and not args.thinker_ckpt and not args.sensevoice_enc:
        args.conv_mode = True

    th_label = (
        "rwkv7-2.9b-conv-duplex"
        if args.conv_mode
        else (Path(args.thinker_ckpt).name if args.thinker_ckpt else "rwkv7-2.9b-soft-semantic-sv")
    )
    tk_label = args.talker_backend if args.talker_backend in ("zipvoice", "kokoro") else Path(args.talker_ckpt).name
    print(f"[accept] Starting unified 12.5Hz streaming engine ({th_label} + {tk_label})...", flush=True)
    cli = StreamClient(
        args.thinker_ckpt,
        args.talker_backend,
        args.talker_ckpt,
        args.kokoro_dir,
        args.kokoro_sid,
        args.temperature,
        args.top_p,
        args.rep_penalty,
        args.conv_mode,
        thinker_model=args.thinker_model,
        talker_model=args.talker_model,
        sensevoice_enc=args.sensevoice_enc,
        ignore_thinker_hidden=args.ignore_thinker_hidden,
    )
    pace_audio = args.talker_backend in ("zipvoice", "kokoro")

    all_lat: List[float] = []
    spoken_rms: List[float] = []
    silent_rms: List[float] = []
    replies: List[str] = []
    active_speech_frames_example: List[List[float]] = []

    try:
        # --- Metric 1 & 2: Held-out DuplexConv multi-turn conversations ---
        for idx in range(args.n_convs):
            wp = VAL_DIR / f"{idx}.wav"
            if not wp.exists():
                break
            frames = load_user_16k_frames(wp, args.max_sec)
            # Save loud user speech frames for barge-in test later
            for fr in frames:
                if rms(fr) >= 0.06 and len(active_speech_frames_example) < 25:
                    active_speech_frames_example.append(fr)

            cli.reset()
            txt_parts: List[str] = []
            pcm_all: List[float] = []
            for fr in frames:
                meta, pcm = cli.step(fr)
                all_lat.append(meta["lat_ms"])
                if meta["text"]:
                    txt_parts.append(meta["text"])
                r = rms(pcm)
                if meta["is_silent"]:
                    silent_rms.append(r)
                elif not meta["fade_out"]:
                    spoken_rms.append(r)
                if idx < 2:
                    pcm_all.extend(pcm)
                    if pace_audio:
                        time.sleep(0.055)
            hyp = "".join(txt_parts)
            replies.append(hyp)
            if idx < 2 and pcm_all:
                # Trim leading silence before Agent's first utterance (keep 0.25s clean lead-in)
                i0 = 0
                while i0 < len(pcm_all) and abs(pcm_all[i0]) < 0.002:
                    i0 += 1
                trimmed = pcm_all[max(0, i0 - 6000) :] if i0 < len(pcm_all) else pcm_all
                save_wav_24k(VAL_DIR / f"accept_out_{idx}.wav", trimmed)
            print(f"  [conv {idx}] ({len(frames)*0.08:.1f}s) -> {hyp[:90]}", flush=True)

        n_c = max(1, len(replies))
        substantive = 0
        tot_cjk = 0
        tot_nonfill = 0
        tag_leaks = 0
        for h in replies:
            cjk = CJK.findall(h)
            nonf = [c for c in cjk if c not in FILLER]
            tot_cjk += len(cjk)
            tot_nonfill += len(nonf)
            if len(nonf) >= 4:
                substantive += 1
            if any(t in h for t in EVENT_TAGS):
                tag_leaks += 1

        reply_rate = substantive / n_c
        nonfill_ratio = tot_nonfill / max(1, tot_cjk)

        # Pairwise distinctness (1 - Jaccard overlap of Chinese bigrams across non-empty replies)
        non_empty = [r for r in replies if len(CJK.findall(r)) >= 4]
        pair_dists: List[float] = []
        for i in range(len(non_empty)):
            for j in range(i + 1, len(non_empty)):
                a, b = char_ngrams(non_empty[i]), char_ngrams(non_empty[j])
                jacc = len(a & b) / max(1, len(a | b))
                pair_dists.append(1.0 - jacc)
        distinct_score = (sum(pair_dists) / len(pair_dists)) if pair_dists else 0.0

        # --- Metric 3: Full-Duplex Dynamics (3 scripted tests) ---
        # (3a) 8s pure silence / faint room floor -> must emit 0 chars and stay silent
        cli.reset()
        sil_frame = [1e-5 * ((i % 7) - 3) for i in range(1280)]
        sil_chars = 0
        sil_max_out = 0.0
        for _ in range(100):  # 8.0 seconds
            meta, pcm = cli.step(sil_frame)
            all_lat.append(meta["lat_ms"])
            sil_chars += len(CJK.findall(meta["text"]))
            sil_max_out = max(sil_max_out, rms(pcm))
        pass_3a = (sil_chars == 0) and (sil_max_out < 1e-3)

        # (3b) Barge-in stop latency <= 400ms (5 frames) & (3c) 2-frame (160ms) backchannel tolerance
        cli.reset()
        prompt_frames = load_user_16k_frames(VAL_DIR / "1.wav", 20.0)
        speaking_streak = 0
        tested_short_bc = False
        false_cut_on_bc = False
        barge_stop_frames = -1

        if len(active_speech_frames_example) < 10:
            active_speech_frames_example = [[0.08 * math.sin(2 * math.pi * 220 * i / 16000) for i in range(1280)]] * 12

        fi = 0
        while fi < len(prompt_frames):
            meta, _ = cli.step(prompt_frames[fi])
            all_lat.append(meta["lat_ms"])
            fi += 1
            if pace_audio:
                time.sleep(0.055)
            if not meta["is_silent"] and not meta["fade_out"]:
                speaking_streak += 1
            else:
                speaking_streak = 0

            # First time Agent speaks steadily: inject 2-frame (160ms) backchannel -> must NOT cut off!
            if speaking_streak == 2 and not tested_short_bc:
                tested_short_bc = True
                for bci in range(2):
                    m_bc, _ = cli.step(active_speech_frames_example[bci])
                    all_lat.append(m_bc["lat_ms"])
                m_after, _ = cli.step([0.0] * 1280)
                all_lat.append(m_after["lat_ms"])
                if m_after["is_silent"] or m_after["fade_out"]:
                    false_cut_on_bc = True
                speaking_streak = 3  # continue into barge-in test after 2 more clean frames

            # Once Agent is speaking steadily again: inject sustained user interruption -> measure stop latency!
            if tested_short_bc and speaking_streak >= 5 and barge_stop_frames < 0:
                for k in range(10):
                    m_int, pcm_int = cli.step(active_speech_frames_example[k % len(active_speech_frames_example)])
                    all_lat.append(m_int["lat_ms"])
                    if m_int["is_silent"] or m_int["fade_out"] or rms(pcm_int) < 1e-4:
                        barge_stop_frames = k + 1
                        break
                break

        barge_ms = barge_stop_frames * 80 if barge_stop_frames > 0 else 9999
        pass_3b = (0 < barge_ms <= 400)
        pass_3c = tested_short_bc and (not false_cut_on_bc)

    finally:
        cli.close()

    # --- Metric 4: Real-time latency & clean audio ---
    lat_sorted = sorted(all_lat)
    avg_ms = sum(lat_sorted) / max(1, len(lat_sorted))
    p95_ms = lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 999.0
    mean_spk_rms = sum(spoken_rms) / max(1, len(spoken_rms)) if spoken_rms else 0.0
    max_sil_rms = max(silent_rms) if silent_rms else 0.0

    pass_1 = (len(non_empty) >= max(3, int(0.8 * n_c))) and (distinct_score >= 0.75)
    pass_2 = (reply_rate >= 0.80) and (nonfill_ratio >= 0.80) and (tag_leaks == 0)
    pass_3 = pass_3a and pass_3b and pass_3c
    pass_4 = (avg_ms < 80.0) and (p95_ms < 80.0) and (mean_spk_rms >= 0.01) and (max_sil_rms < 1e-4)

    print("\n" + "=" * 76)
    print(f"[1/4] 听得懂 (输入区分度): {'PASS' if pass_1 else 'FAIL'} | 不同输入回复区分度={distinct_score:.1%} (阈值>=75%), 有效对话={len(non_empty)}/{n_c}")
    print(f"[2/4] 会回答 (实质无脏词): {'PASS' if pass_2 else 'FAIL'} | 回复率={reply_rate:.0%} (>=80%), 非语气词占比={nonfill_ratio:.1%} (>=80%), 标签泄露={tag_leaks}")
    print(f"[3/4] 会双工 (静默/打断) : {'PASS' if pass_3 else 'FAIL'} | 8s静默={sil_chars}字({'OK' if pass_3a else 'FAIL'}), 打断停声={barge_ms}ms({'<=400ms' if pass_3b else 'FAIL'}), 短附和不断={'OK' if pass_3c else 'FAIL'}")
    print(f"[4/4] 够实时 (延迟/音质) : {'PASS' if pass_4 else 'FAIL'} | avg={avg_ms:.1f}ms p95={p95_ms:.1f}ms (<80ms), 语音RMS={mean_spk_rms:.3f}, 静音底噪={max_sil_rms:.6f}")
    print("=" * 76)
    sys.exit(0 if (pass_1 and pass_2 and pass_3 and pass_4) else 1)


if __name__ == "__main__":
    main()
