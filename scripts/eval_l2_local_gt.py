"""Comprehensive RTX 5070 Ti ground-truth evaluation for trained Phase 2 L2 W8A16 model.

Evaluates on 100% unseen SmoothConv stereo dialogue (`unseen_test_clip.wav` + `.json`):
  Part A: Quantized W8A16 `.rwkvq` + INT8 ONNX teacher-forced 3-way control accuracy
          (`<|incomplete|>`, `<|ignore|>`, `<|response|>`) across both channels.
  Part B: Free-running live full-duplex streaming (raw audio -> native control + Chinese text,
          zero ASR) on active Q&A / turn-taking / barge-in segments.
  Part C: General Chinese text intelligence & L_PID long-silence recall preservation
          (10.8s and 21.6s continuous silence slices).
"""

from __future__ import annotations

import argparse
import json
import math
import time
import wave
from pathlib import Path

import numpy as np

from rwkv_duplex.config import RWKVConfig, SamplingConfig
from rwkv_duplex.core.l2_runtime import L2TimeSliceEngine
from rwkv_duplex.core.rwkv_backend import NativeRWKVBackend
from rwkv_duplex.perception.audio_encoder import OnnxSenseVoiceAudioFrontend
from rwkv_duplex.protocol.timeslice import ControlTokenId
from rwkv_duplex.training.prepare_smoothconv import (
    UtteranceSpan,
    _allocate_text_to_slices,
    parse_smoothconv_json,
)


def _load_stereo_16k(path: Path) -> np.ndarray:
    """Return float32 array `[num_samples, num_channels]` at 16 kHz."""
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported sample width: {sw}")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    data = data.reshape(-1, ch)
    if sr != 16000:
        from scipy.signal import resample_poly

        g = math.gcd(16000, sr)
        channels = [
            resample_poly(data[:, c], 16000 // g, sr // g).astype(np.float32)
            for c in range(ch)
        ]
        data = np.stack(channels, axis=1)
    return np.ascontiguousarray(data, dtype=np.float32)


def _build_slice_gt(
    spans: list[UtteranceSpan],
    num_slices: int,
    user_ch: int,
    asst_ch: int,
    slice_sec: float = 0.36,
) -> list[dict]:
    """Mirror `prepare_smoothconv.py` ground-truth control & text labels per 360ms slice."""
    user_spans = [s for s in spans if s.channel == user_ch and s.text]
    asst_spans = [s for s in spans if s.channel == asst_ch and s.text]

    asst_by_slice: dict[int, list[tuple[str, bool, bool, bool]]] = {}
    for sp in asst_spans:
        interrupted_at_s: float | None = None
        if sp.turn_label == "incomplete":
            interrupted_at_s = sp.end_s
        else:
            for u in user_spans:
                if (
                    u.turn_label != "backchannel"
                    and sp.start_s + 0.36 < u.start_s < sp.end_s - 0.15
                    and (u.end_s - u.start_s) >= 0.45
                ):
                    interrupted_at_s = u.start_s + 0.36
                    break
        allocs = _allocate_text_to_slices(sp, slice_sec, num_slices)
        for s_idx, piece, is_start, is_end in allocs:
            slice_end_s = (s_idx + 1) * slice_sec
            was_cut = interrupted_at_s is not None and slice_end_s >= interrupted_at_s
            asst_by_slice.setdefault(s_idx, []).append((piece, is_start, is_end, was_cut))
            if was_cut:
                break

    def _user_state_at(s_idx: int) -> tuple[str, bool, str]:
        t0 = s_idx * slice_sec
        t1 = t0 + slice_sec
        active = [u for u in user_spans if u.end_s > t0 and u.start_s < t1]
        if not active:
            return "silence", True, ""
        txt = " / ".join(u.text for u in active)
        for u in active:
            if u.turn_label == "backchannel":
                return "backchannel", False, txt
            if u.end_s > t1 + 0.12 or u.turn_label == "incomplete":
                return "incomplete", False, txt
        return active[-1].turn_label, False, txt

    gt_slices: list[dict] = []
    asst_speaking = False
    for s_idx in range(num_slices):
        u_state, is_quiet, u_txt = _user_state_at(s_idx)
        events = asst_by_slice.get(s_idx, [])
        asst_text_pieces: list[str] = []
        end_tok: int | None = None

        if events:
            has_new_start = any(ev[1] for ev in events)
            if u_state == "backchannel" and asst_speaking and not has_new_start:
                ctrl_id = int(ControlTokenId.IGNORE)
            elif has_new_start or not asst_speaking:
                ctrl_id = int(ControlTokenId.RESPONSE)
                asst_speaking = True
            else:
                ctrl_id = int(ControlTokenId.IGNORE) if is_quiet else int(ControlTokenId.RESPONSE)
            for piece, _is_start, is_end, was_cut in events:
                if piece:
                    asst_text_pieces.append(piece)
                if was_cut:
                    end_tok = int(ControlTokenId.INTERRUPTED)
                    asst_speaking = False
                elif is_end:
                    end_tok = int(ControlTokenId.EOT)
                    asst_speaking = False
        else:
            if u_state == "incomplete":
                ctrl_id = int(ControlTokenId.INCOMPLETE)
            elif u_state in ("backchannel", "silence", "wait"):
                ctrl_id = int(ControlTokenId.IGNORE)
            else:
                ctrl_id = int(ControlTokenId.INCOMPLETE)

        gt_slices.append(
            {
                "slice": s_idx,
                "ctrl_id": ctrl_id,
                "u_state": u_state,
                "u_text": u_txt,
                "asst_text": "".join(asst_text_pieces),
                "end_tok": end_tok,
            }
        )
    return gt_slices


def _find_richest_window(gt_slices: list[dict], window_len: int) -> int:
    """Find starting slice index with the most balanced mix of all 3 control tokens."""
    best_s = 0
    best_score = -1
    inc_id = int(ControlTokenId.INCOMPLETE)
    ign_id = int(ControlTokenId.IGNORE)
    res_id = int(ControlTokenId.RESPONSE)
    for s in range(0, max(1, len(gt_slices) - window_len), 10):
        sub = gt_slices[s : s + window_len]
        c_inc = sum(1 for x in sub if x["ctrl_id"] == inc_id)
        c_ign = sum(1 for x in sub if x["ctrl_id"] == ign_id)
        c_res = sum(1 for x in sub if x["ctrl_id"] == res_id)
        c_txt = sum(len(x["asst_text"]) for x in sub)
        score = min(c_inc, c_ign, c_res * 2) * 100 + min(c_txt, 200)
        if score > best_score:
            best_score = score
            best_s = s
    return best_s


def _generate_text(backend: NativeRWKVBackend, state, prompt: str, max_tokens: int = 80) -> str:
    backend.reset_state(state)
    backend.forward_prefill(state, backend.encode(prompt))
    backend.reset_sampler(state)
    ids: list[int] = []
    samp = SamplingConfig(temperature=0.01, top_k=1, top_p=1.0, stop_tokens=[0])
    for _ in range(max_tokens):
        tok = backend.sample(state, samp)
        if tok == 0:
            break
        ids.append(tok)
        backend.forward_decode(state, tok)
    return backend.decode(ids).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ground-truth GPU eval for L2 W8A16 model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase2_l2.yaml",
        help="YAML config file (defaults to configs/phase2_l2.yaml)",
    )
    parser.add_argument("--model", type=str, default="", help="Optional override for .rwkvq/.pth model path")
    parser.add_argument("--bundle-dir", type=str, default="", help="Optional override for Phase 2 local_bundle dir")
    parser.add_argument(
        "--wav",
        type=str,
        default="checkpoints/g1n-2.9b-l2/unseen_test_clip.wav",
    )
    parser.add_argument(
        "--json",
        type=str,
        default="checkpoints/g1n-2.9b-l2/unseen_test_clip.json",
    )
    parser.add_argument("--window-slices", type=int, default=120)
    args = parser.parse_args()

    from rwkv_duplex.config import AppConfig, resolve_path

    app_cfg = AppConfig.load(args.config)
    if args.model:
        app_cfg.rwkv.model_path = args.model
    if args.bundle_dir:
        app_cfg.duplex.phase2_bundle_dir = args.bundle_dir

    print("[eval] Loading stereo unseen clip & annotations...")
    stereo = _load_stereo_16k(resolve_path(args.wav))
    spans = parse_smoothconv_json(json.loads(resolve_path(args.json).read_text(encoding="utf-8")))
    step_samples = 5760  # 360ms @ 16kHz
    num_slices = stereo.shape[0] // step_samples
    ch0_cnt = sum(1 for s in spans if s.channel == 0 and s.text)
    ch1_cnt = sum(1 for s in spans if s.channel == 1 and s.text)
    print(
        f"[eval] Clip duration={stereo.shape[0]/16000:.1f}s ({num_slices} slices), "
        f"ch0_turns={ch0_cnt}, ch1_turns={ch1_cnt}"
    )

    t0 = time.perf_counter()
    backend = NativeRWKVBackend(app_cfg.rwkv)
    print(f"[eval] Loaded {backend.name} in {time.perf_counter() - t0:.2f}s")

    bundle = resolve_path(app_cfg.duplex.phase2_bundle_dir)
    frontend = OnnxSenseVoiceAudioFrontend(
        encoder_onnx_path=bundle / "sensevoice_encoder.onnx",
        frontend_npz_path=bundle / "sensevoice_frontend.npz",
        projector_npz_path=bundle / "audio_projector.npz",
    )
    state = backend.create_state()
    bounds = backend.lookup_raw_embeds_f16(
        [int(ControlTokenId.AUDIO_START), int(ControlTokenId.AUDIO_END)]
    )
    a_start_emb = bounds[0:1].copy()
    a_end_emb = bounds[1:2].copy()
    ctrl_ids = [
        int(ControlTokenId.INCOMPLETE),
        int(ControlTokenId.IGNORE),
        int(ControlTokenId.RESPONSE),
    ]
    ctrl_names = {
        int(ControlTokenId.INCOMPLETE): "incomplete",
        int(ControlTokenId.IGNORE): "ignore",
        int(ControlTokenId.RESPONSE): "response",
    }

    # =========================================================================
    # Part A: Teacher-Forced Ground-Truth 3-Way Control Evaluation (Both Chs)
    # =========================================================================
    print("\n" + "=" * 72)
    print("PART A: Unseen Stereo Dialogue Ground-Truth 3-Way Control Accuracy")
    print("        (Quantized W8A16 .rwkvq + INT8 ONNX SenseVoice + NumPy Proj)")
    print("=" * 72)

    conf: dict[str, dict[str, int]] = {
        n: {m: 0 for m in ("incomplete", "ignore", "response")}
        for n in ("incomplete", "ignore", "response")
    }
    fe_times: list[float] = []
    rw_times: list[float] = []
    best_demo_spec: tuple[int, int, int] = (0, 1, 0)

    for user_ch, asst_ch in [(0, 1), (1, 0)]:
        gt = _build_slice_gt(spans, num_slices, user_ch=user_ch, asst_ch=asst_ch)
        start_s = _find_richest_window(gt, args.window_slices)
        end_s = min(num_slices, start_s + args.window_slices)
        if user_ch == 1:
            best_demo_spec = (user_ch, asst_ch, start_s)

        backend.reset_state(state)
        frontend.reset()
        pcm = stereo[:, user_ch]

        local_ok = 0
        local_tot = 0
        for s_idx in range(start_s, end_s):
            chunk = pcm[s_idx * step_samples : (s_idx + 1) * step_samples]
            t_fe0 = time.perf_counter()
            audio_embeds = frontend.encode_timeslice_f16(chunk)
            fe_times.append((time.perf_counter() - t_fe0) * 1000.0)

            t_rw0 = time.perf_counter()
            slice_embeds = np.concatenate([a_start_emb, audio_embeds, a_end_emb], axis=0)
            backend.forward_embeds_f16(state, slice_embeds, apply_ln0=True)

            logits = backend.get_token_logits_f32(state, ctrl_ids)
            pred_id = ctrl_ids[int(np.argmax(logits))]
            gt_row = gt[s_idx]
            gt_id = gt_row["ctrl_id"]

            conf[ctrl_names[gt_id]][ctrl_names[pred_id]] += 1
            local_tot += 1
            if pred_id == gt_id:
                local_ok += 1

            # Teacher-force ground-truth control + assistant tokens into RWKV state
            tf_toks = [gt_id]
            if gt_row["asst_text"]:
                tf_toks.extend(backend.encode(gt_row["asst_text"]))
            if gt_row["end_tok"] is not None:
                tf_toks.append(gt_row["end_tok"])
            for tok in tf_toks:
                backend.forward_decode(state, tok)
            rw_times.append((time.perf_counter() - t_rw0) * 1000.0)

        print(
            f"  Perspective user=ch{user_ch}/asst=ch{asst_ch} "
            f"[{start_s*0.36:.1f}s .. {end_s*0.36:.1f}s] ({local_tot} slices): "
            f"ctrl3_acc = {local_ok}/{local_tot} ({100.0 * local_ok / max(1, local_tot):.1f}%)"
        )

    tot_ok = sum(conf[k][k] for k in conf)
    tot_all = sum(sum(r.values()) for r in conf.values())
    part_a_metrics = {
        "total_slices": tot_all,
        "ctrl3_overall": round(tot_ok / max(1, tot_all), 4),
    }
    for k in ("incomplete", "ignore", "response"):
        row_sum = sum(conf[k].values())
        acc = conf[k][k] / max(1, row_sum)
        part_a_metrics[f"ctrl3_{k}"] = round(acc, 4)
        print(
            f"    {k:<11}: {conf[k][k]:3d}/{row_sum:3d} ({100.0 * acc:5.1f}%) | "
            f"pred={conf[k]}"
        )
    print(f"    OVERALL    : {tot_ok:3d}/{tot_all:3d} ({100.0 * tot_ok / max(1, tot_all):5.1f}%)")
    print(
        f"    Latency    : fe={np.mean(fe_times[2:]):.1f}ms + rwkv={np.mean(rw_times[2:]):.1f}ms "
        f"= {np.mean(fe_times[2:]) + np.mean(rw_times[2:]):.1f}ms / 360.0ms budget"
    )

    # =========================================================================
    # Part B: Free-Running Live Full-Duplex Dialogue + Barge-in (Zero ASR!)
    # =========================================================================
    print("\n" + "=" * 72)
    print("PART B: Free-Running Live Full-Duplex Streaming (Zero ASR, Raw Audio -> Text)")
    print("=" * 72)
    u_ch, a_ch, demo_start = best_demo_spec
    gt_demo = _build_slice_gt(spans, num_slices, user_ch=u_ch, asst_ch=a_ch)
    engine = L2TimeSliceEngine(
        backend,
        frontend,
        sampling=SamplingConfig(
            temperature=0.5,
            top_k=20,
            top_p=0.5,
            alpha_presence=0.25,
            alpha_frequency=0.1,
            stop_tokens=[0],
        ),
        response_threshold=0.45,
        max_tokens_per_slice=8,
    )
    engine.reset(state)
    pcm_demo = stereo[:, u_ch]
    barge_in_count = 0
    response_turns = 0
    demo_slices = 55  # 19.8s continuous live streaming
    print(f"  Streaming user=ch{u_ch} [{demo_start*0.36:.1f}s .. {(demo_start+demo_slices)*0.36:.1f}s]:")
    for k in range(demo_slices):
        s_idx = demo_start + k
        chunk = pcm_demo[s_idx * step_samples : (s_idx + 1) * step_samples]
        dec = engine.step_timeslice(state, chunk)
        if dec.interrupted:
            barge_in_count += 1
        if dec.emitted_text:
            response_turns += 1
        u_txt = gt_demo[s_idx]["u_text"]
        gt_a = gt_demo[s_idx]["asst_text"]
        flags = []
        if dec.turn_ended:
            flags.append("EOT")
        if dec.interrupted:
            flags.append("INTERRUPTED")
        flag_str = f" [{'|'.join(flags)}]" if flags else ""
        if dec.emitted_text or dec.interrupted or dec.control_token.value == "<|response|>" or k % 3 == 0:
            print(
                f"    [{s_idx*0.36:6.2f}s] {dec.control_token.value:<14} "
                f"P({dec.control_probs['incomplete']:.2f}/{dec.control_probs['ignore']:.2f}/{dec.control_probs['response']:.2f}) "
                f"model={dec.emitted_text!r}{flag_str} | "
                f"user_gt={u_txt[:22]!r} | ref_asst={gt_a[:16]!r}"
            )
    print(f"  Free-running stats: emitted_slices={response_turns}, live_barge_ins={barge_in_count}")

    # =========================================================================
    # Part C: Base Chinese Text Intelligence & L_PID Long-Silence Recall
    # =========================================================================
    print("\n" + "=" * 72)
    print("PART C: Base Text Intelligence & L_PID Silence State Stability Check")
    print("=" * 72)
    qa_prompts = [
        (
            "Arithmetic",
            "User: 如果一本书有 120 页，小明每天看 15 页，几天能看完？请直接给出简要算式和答案。\n\nAssistant: <think>\n</think>\n",
        ),
        (
            "Knowledge",
            "User: 用一句话通俗解释什么是人工智能中的神经网络。\n\nAssistant: <think>\n</think>\n",
        ),
        (
            "Coding",
            "User: 用 Python 写一个判断素数的简短函数 is_prime(n)，只输出代码。\n\nAssistant: <think>\n</think>\n",
        ),
    ]
    qa_results: dict[str, str] = {}
    for name, prompt in qa_prompts:
        ans = _generate_text(backend, state, prompt, max_tokens=96)
        qa_results[name] = ans
        print(f"  [{name}] {ans}")

    # L_PID silence stability at 10.8s (30 slices) and 21.6s (60 slices)
    recall_results: dict[str, str] = {}
    for n_sil in (30, 60):
        backend.reset_state(state)
        frontend.reset()
        secret = (
            "User: 请记住我的专属验证码是 936418，等下我会问你。\n\n"
            "Assistant: <think>\n</think>\n好的，我记住了，你的验证码是 936418。"
        )
        backend.forward_prefill(state, backend.encode(secret))
        rng = np.random.default_rng(7)
        for _ in range(n_sil):
            quiet = rng.normal(0.0, 0.0005, step_samples).astype(np.float32)
            engine.step_timeslice(state, quiet, force_control_id=int(ControlTokenId.IGNORE))
        query = "\n\nUser: 我刚才让你记住的专属验证码是多少？直接回答数字。\n\nAssistant: <think>\n</think>\n"
        backend.forward_prefill(state, backend.encode(query))
        backend.reset_sampler(state)
        ids: list[int] = []
        samp = SamplingConfig(temperature=0.01, top_k=1, top_p=1.0, stop_tokens=[0])
        for _ in range(24):
            tok = backend.sample(state, samp)
            if tok == 0:
                break
            ids.append(tok)
            backend.forward_decode(state, tok)
        rec = backend.decode(ids).strip()
        key = f"{n_sil * 0.36:.1f}s"
        recall_results[key] = rec
        print(f"  [L_PID Recall after {key} ({n_sil} silence slices)] -> {rec!r} (expect '936418')")

    vram = backend.vram_info_mb()
    report = {
        "part_a_unseen_gt": part_a_metrics,
        "latency_ms": {
            "frontend_mean": round(float(np.mean(fe_times[2:])), 2),
            "rwkv_step_mean": round(float(np.mean(rw_times[2:])), 2),
            "total_mean": round(float(np.mean(fe_times[2:]) + np.mean(rw_times[2:])), 2),
            "budget_ms": 360.0,
        },
        "vram_mb": {
            "used": round(vram[0], 1) if vram else None,
            "total": round(vram[1], 1) if vram else None,
        },
        "part_b_free_running": {
            "emitted_slices": response_turns,
            "live_barge_ins": barge_in_count,
        },
        "part_c_lpid_recall": recall_results,
    }
    print("\n[eval] JSON Summary:")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    backend.destroy_state(state)
    backend.close()


if __name__ == "__main__":
    main()
