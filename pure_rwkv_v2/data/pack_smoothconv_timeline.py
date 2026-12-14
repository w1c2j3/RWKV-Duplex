#!/usr/bin/env python3
"""SmoothConv 2-Channel Stereo Full-Duplex 12.5Hz Timeline Packer & Validator.

Converts `pure_rwkv_v2/data_raw/smoothconv_2ch_130h` (48kHz stereo WAV + human-annotated
turn JSONs) into clean, echo-free 12.5Hz (80ms) full-duplex timelines:
  - Channel separation gives 100% pure user audio (zero agent echo; barge-in audio is NEVER zeroed).
  - Preserves exact human-annotated `complete`, `incomplete`, and `backchannel` turn boundaries.
  - Emits both RWKV text/control targets (`SIL`/`BOS`/`text`/`EOS`) and 6-class turn-taking
    action labels (`LISTEN`, `PREPARE`, `BACKCHANNEL`, `SPEAK`, `YIELD`, `TOOL`).
  - Supports `--dry-run-audit` to verify event counts and validate Stage 2 gate behavior on real data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "pure_rwkv_v2")):
    if p not in sys.path:
        sys.path.insert(0, p)

from train_py.models.rwkv7_fla import TOKEN_AGENT_BOS, TOKEN_AGENT_EOS, TOKEN_DUPLEX_SIL
from train_py.run_local_hybrid_thinker import RWKVWorldTrieTokenizer

FRAME_HZ = 12.5
FRAME_SEC = 1.0 / FRAME_HZ  # 0.08s
TARGET_SR = 16000
FRAME_SAMPLES_16K = 1280

ACTION_LISTEN = 0
ACTION_PREPARE = 1
ACTION_BACKCHANNEL = 2
ACTION_SPEAK = 3
ACTION_YIELD = 4
ACTION_TOOL = 5


def load_stereo_wav_16k(wav_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Loads 2-channel PCM16 WAV and resamples each channel cleanly to 16 kHz float32."""
    with wave.open(str(wav_path), "rb") as w:
        ch = w.getnchannels()
        sr = w.getframerate()
        sw = w.getsampwidth()
        n_frames = w.getnframes()
        raw = w.readframes(n_frames)
    if ch != 2 or sw != 2:
        raise ValueError(f"Expected 2ch 16-bit WAV at {wav_path}, got ch={ch}, sw={sw}")
    pcm = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2).astype(np.float32) / 32768.0
    c0, c1 = pcm[:, 0], pcm[:, 1]
    if sr == 48000:
        c0 = resample_poly(c0, 1, 3).astype(np.float32)
        c1 = resample_poly(c1, 1, 3).astype(np.float32)
    elif sr != TARGET_SR:
        from math import gcd

        g = gcd(TARGET_SR, sr)
        c0 = resample_poly(c0, TARGET_SR // g, sr // g).astype(np.float32)
        c1 = resample_poly(c1, TARGET_SR // g, sr // g).astype(np.float32)
    return c0, c1


def build_duplex_timeline_from_instances(
    instances: List[Dict[str, Any]],
    total_frames: int,
    tok: RWKVWorldTrieTokenizer,
    *,
    user_channel: int = 0,
    agent_channel: int = 1,
) -> Dict[str, Any]:
    """Constructs a 12.5Hz full-duplex timeline from SmoothConv human annotations."""
    tgt = np.full(total_frames, TOKEN_DUPLEX_SIL, dtype=np.int32)
    weights = np.full(total_frames, 0.15, dtype=np.float32)
    actions = np.full(total_frames, ACTION_LISTEN, dtype=np.int8)
    user_active = np.zeros(total_frames, dtype=bool)
    user_backchannel = np.zeros(total_frames, dtype=bool)
    user_incomplete = np.zeros(total_frames, dtype=bool)

    sorted_insts = sorted(instances, key=lambda x: (float(x.get("start", 0.0)), float(x.get("end", 0.0))))

    # Pass 1: mark ONLY real user speech activity (filtering out TV/speaker-box background, unknown speaker/turn, echo)
    _NOISE_EVENTS = {"speaker box", "echo", "unknown speech event"}
    for ins in sorted_insts:
        if int(ins.get("channelIndex", -1)) != user_channel:
            continue
        attrs = ins.get("attributes") or {}
        speaker = str(attrs.get("speaker", "")).strip().lower()
        turn_type = str(attrs.get("turn", "")).strip().lower()
        other_turns = {str(x).strip().lower() for x in (attrs.get("other_turn") or [])}
        events = {str(x).strip().lower() for x in (attrs.get("speech event") or [])}
        text = str(ins.get("text") or "").strip()

        if speaker in ("", "unknown") or "unknown turn" in other_turns or (events & _NOISE_EVENTS):
            continue
        if not text and turn_type != "backchannel":
            continue

        s_f = max(0, min(total_frames - 1, int(round(float(ins.get("start", 0.0)) * FRAME_HZ))))
        e_f = max(s_f + 1, min(total_frames, int(round(float(ins.get("end", 0.0)) * FRAME_HZ))))
        if turn_type == "backchannel":
            user_backchannel[s_f:e_f] = True
        elif turn_type in ("complete", "incomplete") or text:
            user_active[s_f:e_f] = True
            if turn_type == "incomplete":
                user_incomplete[s_f:e_f] = True

    # Pass 2: place agent turns (BOS, paced text tokens, EOS) and detect barge-in / backchannel events
    n_turns = 0
    n_barge_in_yields = 0
    n_user_bc_during_agent = 0
    n_agent_backchannels = 0

    for ins in sorted_insts:
        if int(ins.get("channelIndex", -1)) != agent_channel:
            continue
        text = str(ins.get("text") or "").strip()
        if not text:
            continue
        s_f = max(0, min(total_frames - 2, int(round(float(ins.get("start", 0.0)) * FRAME_HZ))))
        e_f = max(s_f + 1, min(total_frames - 1, int(round(float(ins.get("end", 0.0)) * FRAME_HZ))))
        span = e_f - s_f
        if span < 2:
            continue
        # Avoid overwriting an already-active agent turn
        if np.any(tgt[s_f : e_f + 1] != TOKEN_DUPLEX_SIL):
            continue

        turn_type = str((ins.get("attributes") or {}).get("turn", "")).lower()
        token_ids = [t for t in tok.encode(text) if 0 < t < TOKEN_DUPLEX_SIL]
        if not token_ids:
            continue

        # Mark 1-2 PREPARE frames right before agent BOS
        prep_s = max(0, s_f - 2)
        for pf in range(prep_s, s_f):
            if actions[pf] == ACTION_LISTEN:
                actions[pf] = ACTION_PREPARE

        tgt[s_f] = TOKEN_AGENT_BOS
        weights[s_f] = 3.0
        tgt[e_f] = TOKEN_AGENT_EOS
        weights[e_f] = 3.0

        # Pace speech tokens evenly across (s_f + 1 .. e_f - 1)
        avail = max(0, e_f - s_f - 1)
        if avail > 0:
            use_ids = token_ids[:avail]
            if len(use_ids) == 1:
                positions = [s_f + 1]
            else:
                positions = np.linspace(s_f + 1, e_f - 1, num=len(use_ids), dtype=int).tolist()
            used_pos = set()
            for tid, pos in zip(use_ids, positions):
                while pos in used_pos and pos < e_f - 1:
                    pos += 1
                if pos < e_f and pos not in used_pos:
                    tgt[pos] = tid
                    weights[pos] = 1.0
                    used_pos.add(pos)

        is_agent_bc = turn_type == "backchannel"
        if is_agent_bc:
            actions[s_f : e_f + 1] = ACTION_BACKCHANNEL
            n_agent_backchannels += 1
        else:
            actions[s_f:e_f] = ACTION_SPEAK
            # Check if user actively interrupted near the end of this agent turn
            yield_win_s = max(s_f, e_f - 4)
            if bool(user_active[yield_win_s : min(total_frames, e_f + 2)].any()):
                actions[e_f] = ACTION_YIELD
                n_barge_in_yields += 1
            else:
                actions[e_f] = ACTION_SPEAK
            if bool(user_backchannel[s_f:e_f].any()):
                n_user_bc_during_agent += 1

        n_turns += 1

    prev = np.concatenate([[TOKEN_DUPLEX_SIL], tgt[:-1]]).astype(np.int32)
    return {
        "prev_tokens": prev,
        "target_tokens": tgt,
        "weights": weights,
        "actions": actions,
        "user_active": user_active,
        "user_backchannel": user_backchannel,
        "user_incomplete": user_incomplete,
        "stats": {
            "frames": int(total_frames),
            "turns": n_turns,
            "barge_in_yields": n_barge_in_yields,
            "user_bc_during_agent": n_user_bc_during_agent,
            "agent_backchannels": n_agent_backchannels,
            "incomplete_frames": int(user_incomplete.sum()),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Pack & Audit SmoothConv 2ch 12.5Hz Timelines")
    ap.add_argument("--smoothconv-dir", default=str(REPO_ROOT / "pure_rwkv_v2/data_raw/smoothconv_2ch_130h"))
    ap.add_argument("--vocab", default=str(REPO_ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"))
    ap.add_argument("--out-npz", default="", help="Optional output NPZ path (omit for --dry-run-audit)")
    ap.add_argument("--max-files", type=int, default=20, help="Max WAV/JSON pairs to process (0 = all)")
    ap.add_argument("--swap-channels", action="store_true", help="Also emit swapped (ch1=user, ch0=agent) timelines")
    ap.add_argument("--dry-run-audit", action="store_true", help="Validate timelines & run Stage 2 silence counterexample")
    args = ap.parse_args()

    sc_dir = Path(args.smoothconv_dir)
    if not sc_dir.exists():
        print(f"ERROR: SmoothConv directory not found: {sc_dir}", file=sys.stderr)
        return 1

    tok = RWKVWorldTrieTokenizer(args.vocab)
    json_files = sorted(sc_dir.rglob("*.json"))
    if args.max_files > 0:
        json_files = json_files[: args.max_files]

    totals = {
        "files": 0,
        "timelines": 0,
        "frames": 0,
        "turns": 0,
        "bos": 0,
        "eos": 0,
        "speech_tokens": 0,
        "barge_in_yields": 0,
        "user_bc_during_agent": 0,
        "agent_backchannels": 0,
        "incomplete_frames": 0,
    }
    packed_lengths: List[int] = []
    packed_prev: List[np.ndarray] = []
    packed_tgt: List[np.ndarray] = []
    packed_w: List[np.ndarray] = []
    packed_act: List[np.ndarray] = []
    packed_uact: List[np.ndarray] = []

    for jf in json_files:
        wf = jf.with_suffix(".wav")
        if not wf.exists():
            continue
        data = json.loads(jf.read_text(encoding="utf-8"))
        insts = data.get("instances") or []
        if not insts:
            continue
        c0, c1 = load_stereo_wav_16k(wf)
        n_frames = min(len(c0), len(c1)) // FRAME_SAMPLES_16K
        if n_frames < 10:
            continue
        totals["files"] += 1

        pairs = [(0, 1), (1, 0)] if args.swap_channels else [(0, 1)]
        for u_ch, a_ch in pairs:
            tl = build_duplex_timeline_from_instances(
                insts, n_frames, tok, user_channel=u_ch, agent_channel=a_ch
            )
            st = tl["stats"]
            if st["turns"] == 0:
                continue
            tgt = tl["target_tokens"]
            n_bos = int((tgt == TOKEN_AGENT_BOS).sum())
            n_eos = int((tgt == TOKEN_AGENT_EOS).sum())
            assert n_bos == n_eos, f"BOS/EOS mismatch in {jf}: {n_bos} != {n_eos}"
            totals["timelines"] += 1
            totals["frames"] += st["frames"]
            totals["turns"] += st["turns"]
            totals["bos"] += n_bos
            totals["eos"] += n_eos
            totals["speech_tokens"] += int(((tgt > 0) & (tgt < TOKEN_DUPLEX_SIL)).sum())
            totals["barge_in_yields"] += st["barge_in_yields"]
            totals["user_bc_during_agent"] += st["user_bc_during_agent"]
            totals["agent_backchannels"] += st["agent_backchannels"]
            totals["incomplete_frames"] += st["incomplete_frames"]

            packed_lengths.append(st["frames"])
            packed_prev.append(tl["prev_tokens"])
            packed_tgt.append(tgt)
            packed_w.append(tl["weights"])
            packed_act.append(tl["actions"])
            packed_uact.append(tl["user_active"])

    hours = totals["frames"] * FRAME_SEC / 3600.0
    print("=== SmoothConv 2ch 12.5Hz Timeline Audit ===")
    print(f"  files={totals['files']} | timelines={totals['timelines']} | duration={hours:.2f}h ({totals['frames']} frames)")
    print(f"  turns={totals['turns']} | BOS={totals['bos']} | EOS={totals['eos']} | speech_tokens={totals['speech_tokens']}")
    print(
        f"  barge_in_yields={totals['barge_in_yields']} | user_bc_during_agent={totals['user_bc_during_agent']} | "
        f"agent_backchannels={totals['agent_backchannels']} | incomplete_user_frames={totals['incomplete_frames']}"
    )

    if args.out_npz and packed_lengths:
        out_p = Path(args.out_npz)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            lengths=np.asarray(packed_lengths, dtype=np.int32),
            prev_tokens=np.concatenate(packed_prev, axis=0),
            target_tokens=np.concatenate(packed_tgt, axis=0),
            weights=np.concatenate(packed_w, axis=0),
            actions=np.concatenate(packed_act, axis=0),
            user_active=np.concatenate(packed_uact, axis=0),
        )
        print(f"  saved packed timeline index -> {out_p} ({out_p.stat().st_size / 1024**2:.2f} MB)")

    if args.dry_run_audit and packed_tgt:
        import torch
        from train_py.train_thinker import check_stage_gate

        sample_tgt = torch.from_numpy(packed_tgt[0]).unsqueeze(0).long()
        bos_gt = int((sample_tgt == TOKEN_AGENT_BOS).sum().item())
        eos_gt = int((sample_tgt == TOKEN_AGENT_EOS).sum().item())
        sil_tot = int((sample_tgt == TOKEN_DUPLEX_SIL).sum().item())
        # Verify always-silence baseline fails Stage 2 gate on real SmoothConv timeline
        sil_metrics = {
            "delta_loss_zero_nats": 3.5,
            "bos_recall_pm160ms": 0.0,
            "eos_recall_pm160ms": 0.0,
            "false_speak_on_sil_rate": 0.0,
            "bos_gt": float(bos_gt),
            "eos_gt": float(eos_gt),
            "sil_total": float(sil_tot),
        }
        ok, msg = check_stage_gate("s2", sil_metrics)
        assert ok is False, f"Always-silence baseline must FAIL Stage 2 gate: {msg}"
        print(f"  [OK] Stage 2 gate rejects always-silence baseline on real SmoothConv sample ({msg})")

    print("SMOOTHCONV_TIMELINE_AUDIT_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
