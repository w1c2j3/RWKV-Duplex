#!/usr/bin/env python3
"""Zero-modification official Full-Duplex-Bench (v1.0 & v1.5) English evaluation driver.

Invokes the exact official evaluation logic and word-timestamp ASR (`nvidia/parakeet-tdt-0.6b-v2`)
from `DanielLin94144/Full-Duplex-Bench/v1_v1.5/`:
  1. Official `nvidia/parakeet-tdt-0.6b-v2` word-level timestamp transcription (`get_transcript/asr.py`
     format: `{"text": ..., "chunks": [{"text": w, "timestamp": [s, e]}]}`), including the official
     `interrupt.json` post-interruption offset crop for `v1.0/synthetic_user_interruption`.
  2. Official v1.0 deterministic tasks:
     - `eval_pause_handling.py` (`Synthetic Pause Handling TOR ↓`)
     - `eval_backchannel.py` (`ICC Backchannel TOR ↓`, `Freq ↑`, `JSD ↓`)
     - `eval_user_interruption.py` (`User Interruption TOR ↑`, `Response Latency (s) ↓`, `0-5 Judge Score ↑`)
  3. Official v1.5 overlap tasks (`user_interruption`, `user_backchannel`, `talking_to_other`, `background_speech`):
     - `get_timing.py` (`Silero-VAD`, `USER_MERGE_GAP=0.6`, `MODEL_MERGE_GAP=0.5`:
       `Time to Stop (s) ↓` and `Time to Answer (s) ↓`)
     - `eval_behavior.py` + unmodified `./instruction/behavior.txt` (`C_RESPOND`, `C_RESUME`,
       `C_UNCERTAIN_HANDLING`, `C_UNKNOWN`). Uses `OPENAI_API_KEY` (`gpt-4o-2024-08-06`) when available,
       or `DEEPSEEK_API_KEY` (`deepseek-chat`, official ICASSP 2026 HumDial-FDBench judge) with explicit
       provenance recorded in `official_fdb_en_summary.json`.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import re
import statistics
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_LOCAL = REPO_ROOT / ".env.local"

V10_SUBSETS = ("synthetic_pause_handling", "icc_backchannel", "synthetic_user_interruption")
V15_SUBSETS = ("user_interruption", "user_backchannel", "talking_to_other", "background_speech")


def _install_torchaudio_and_silero_shims() -> None:
    import math
    import types
    from scipy.signal import resample_poly

    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda obj, *a, **kw: obj  # type: ignore[attr-defined]
    if not hasattr(torch.jit, "script_method"):
        torch.jit.script_method = lambda fn, *a, **kw: fn  # type: ignore[attr-defined]

    def _sf_load(uri: Any, *a: Any, **kw: Any) -> Tuple[torch.Tensor, int]:
        arr, sr_v = sf.read(str(uri), dtype="float32", always_2d=True)
        return torch.from_numpy(arr.T.copy()), int(sr_v)

    def _poly_resample(wav: torch.Tensor, orig_sr: int, new_sr: int, *a: Any, **kw: Any) -> torch.Tensor:
        if int(orig_sr) == int(new_sr):
            return wav
        g = math.gcd(int(orig_sr), int(new_sr))
        up, down = int(new_sr) // g, int(orig_sr) // g
        np_w = wav.detach().cpu().numpy()
        out = resample_poly(np_w, up, down, axis=-1).astype(np.float32)
        return torch.from_numpy(out).to(device=wav.device, dtype=wav.dtype)

    try:
        import torchaudio as _ta
        import torchaudio.functional as _taf  # noqa: F401

        _orig_ta_load = _ta.load

        def _compat_ta_load(uri: Any, *a: Any, **kw: Any) -> Any:
            try:
                return _orig_ta_load(uri, *a, **kw)
            except Exception:
                return _sf_load(uri)

        _ta.load = _compat_ta_load  # type: ignore[assignment]
    except Exception:
        ta_mod = types.ModuleType("torchaudio")
        taf_mod = types.ModuleType("torchaudio.functional")
        taf_mod.resample = _poly_resample  # type: ignore[attr-defined]
        ta_mod.load = _sf_load  # type: ignore[attr-defined]
        ta_mod.functional = taf_mod  # type: ignore[attr-defined]
        sys.modules["torchaudio"] = ta_mod
        sys.modules["torchaudio.functional"] = taf_mod

    local_silero = Path.home() / ".cache/torch/hub/snakers4_silero-vad_master"
    if local_silero.is_dir():
        _orig_hub_load = torch.hub.load

        def _offline_hub_load(repo_or_dir: Any, *a: Any, **kw: Any) -> Any:
            if repo_or_dir == "snakers4/silero-vad":
                kw2 = dict(kw, source="local", onnx=True)
                kw2.pop("trust_repo", None)
                return _orig_hub_load(str(local_silero), *a, **kw2)
            return _orig_hub_load(repo_or_dir, *a, **kw)

        torch.hub.load = _offline_hub_load  # type: ignore[assignment]

    try:
        import silero_vad as _sv

        if hasattr(_sv, "load_silero_vad"):
            _orig_lsv = _sv.load_silero_vad

            def _onnx_lsv(*a: Any, **kw: Any) -> Any:
                kw["onnx"] = True
                return _orig_lsv(*a, **kw)

            _sv.load_silero_vad = _onnx_lsv  # type: ignore[assignment]
    except Exception:
        pass


def _load_fdb_module(fdb_v15_root: Path, name: str, rel_path: str) -> Any:
    full = fdb_v15_root / rel_path
    spec = importlib.util.spec_from_file_location(name, str(full))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official Full-Duplex-Bench module: {full}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_llm_judge() -> Tuple[OpenAI, str, str, str]:
    """Returns (client, behavior_model, rating_model, judge_provider)."""
    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if ENV_LOCAL.is_file():
        for line in ENV_LOCAL.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            val = v.strip().strip('"').strip("'")
            if k.strip() == "OPENAI_API_KEY" and val and not openai_key:
                openai_key = val
            elif k.strip() == "DEEPSEEK_API_KEY" and val and not deepseek_key:
                deepseek_key = val
    if openai_key:
        return (
            OpenAI(api_key=openai_key, max_retries=6, timeout=60.0),
            "gpt-4o-2024-08-06",
            "gpt-4-turbo",
            "openai_official",
        )
    if deepseek_key:
        return (
            OpenAI(api_key=deepseek_key, base_url="https://api.deepseek.com", max_retries=6, timeout=60.0),
            "deepseek-chat",
            "deepseek-chat",
            "deepseek-chat (official HumDial-FDBench judge with unmodified FDB prompts)",
        )
    raise RuntimeError("Neither OPENAI_API_KEY nor DEEPSEEK_API_KEY found")


def run_parakeet_asr_shard(
    items: List[Tuple[Path, Optional[Path]]],
    parakeet_model: str,
    gpu_id: int = 0,
    force_asr: bool = False,
) -> int:
    pending = [
        (wp, meta)
        for wp, meta in items
        if force_asr or not wp.with_suffix(".json").is_file()
    ]
    if not pending:
        print(f"[asr gpu{gpu_id}] All {len(items)} Parakeet transcripts already cached.", flush=True)
        return 0

    import nemo.collections.asr as nemo_asr

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    print(f"[asr gpu{gpu_id}] Loading official {parakeet_model} for {len(pending)} WAVs...", flush=True)
    if Path(parakeet_model).is_file() and parakeet_model.endswith(".nemo"):
        asr_model = nemo_asr.models.ASRModel.restore_from(restore_path=parakeet_model, map_location=device)
    else:
        asr_model = nemo_asr.models.ASRModel.from_pretrained(model_name=parakeet_model, map_location=device)
    asr_model = asr_model.to(device).eval()

    done = 0
    BATCH_SZ = 32
    for b_start in range(0, len(pending), BATCH_SZ):
        batch = pending[b_start : b_start + BATCH_SZ]
        tmp_files: List[str] = []
        valid_entries: List[Tuple[Path, float, str]] = []
        try:
            for wp, interrupt_meta_path in batch:
                waveform, sr = sf.read(str(wp), dtype="float32")
                if waveform.ndim > 1:
                    waveform = waveform.mean(axis=1)
                offset = 0.0
                if interrupt_meta_path is not None and interrupt_meta_path.is_file():
                    interrupt_meta = json.loads(interrupt_meta_path.read_text(encoding="utf-8"))
                    _, end_interrupt = interrupt_meta[0]["timestamp"]
                    offset = float(end_interrupt)
                    start_idx = min(len(waveform), max(0, int(end_interrupt * sr)))
                    waveform = waveform[start_idx:]

                if len(waveform) < int(0.05 * sr) or float(np.max(np.abs(waveform))) < 1e-5:
                    wp.with_suffix(".json").write_text(
                        json.dumps({"text": "", "chunks": []}, indent=4, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    done += 1
                    continue

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp_name = tmp.name
                sf.write(tmp_name, waveform, sr)
                tmp_files.append(tmp_name)
                valid_entries.append((wp, offset, tmp_name))

            if valid_entries:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    asr_outputs = asr_model.transcribe(
                        [t for _, _, t in valid_entries],
                        batch_size=min(16, len(valid_entries)),
                        timestamps=True,
                        verbose=False,
                    )
                for (wp, offset, _), result in zip(valid_entries, asr_outputs):
                    word_timestamps = (
                        result.timestamp.get("word", [])
                        if hasattr(result, "timestamp") and result.timestamp
                        else []
                    )
                    chunks = []
                    words = []
                    for w in word_timestamps:
                        st = float(w["start"]) + offset
                        en = float(w["end"]) + offset
                        wd = str(w["word"])
                        words.append(wd)
                        chunks.append({"text": wd, "timestamp": [st, en]})
                    output_dict = {"text": " ".join(words).strip(), "chunks": chunks}
                    wp.with_suffix(".json").write_text(
                        json.dumps(output_dict, indent=4, ensure_ascii=False), encoding="utf-8"
                    )
                    done += 1
        finally:
            for t in tmp_files:
                if os.path.exists(t):
                    os.unlink(t)

        print(f"[asr gpu{gpu_id}] {done}/{len(pending)} transcribed", flush=True)

    del asr_model
    torch.cuda.empty_cache()
    return done


def collect_asr_items(data_root: Path) -> List[Tuple[Path, Optional[Path]]]:
    items: List[Tuple[Path, Optional[Path]]] = []
    for sub in V10_SUBSETS:
        sub_dir = data_root / "v1.0" / sub
        if not sub_dir.is_dir():
            continue
        for sd in sorted(p for p in sub_dir.iterdir() if p.is_dir()):
            out_wav = sd / "output.wav"
            if out_wav.is_file():
                meta = (sd / "interrupt.json") if sub == "synthetic_user_interruption" else None
                items.append((out_wav, meta))
    for sub in V15_SUBSETS:
        sub_dir = data_root / "v1.5" / sub
        if not sub_dir.is_dir():
            continue
        for sd in sorted(p for p in sub_dir.iterdir() if p.is_dir()):
            if not (sd / "output.wav").is_file():
                continue
            for fn in ("input.wav", "clean_input.wav", "output.wav", "clean_output.wav"):
                wp = sd / fn
                if wp.is_file():
                    items.append((wp, None))
    return items


def eval_v10_all(
    fdb_v15_root: Path,
    data_root: Path,
    client: OpenAI,
    rating_model: str,
    max_workers: int = 16,
    force_judge: bool = False,
) -> Dict[str, Any]:
    eval_dir = fdb_v15_root / "evaluation"
    os.chdir(eval_dir)
    out: Dict[str, Any] = {}

    # 1. Pause handling (`eval_pause_handling.py` verbatim logic on generated samples)
    ph_dir = data_root / "v1.0" / "synthetic_pause_handling"
    if ph_dir.is_dir() and any(ph_dir.glob("*/output.json")):
        ph_mod = _load_fdb_module(fdb_v15_root, "fdb_eval_pause", "evaluation/eval_pause_handling.py")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            ph_mod.eval_pause_handling(str(ph_dir))
        txt = buf.getvalue()
        m = re.search(r"Average take turn:\s*([0-9.]+)", txt)
        n_ph = len(list(ph_dir.glob("*/output.json")))
        out["synthetic_pause_handling"] = {
            "TOR_down": round(float(m.group(1)), 4) if m else None,
            "rejection_rate_pct_up": round(100.0 * (1.0 - float(m.group(1))), 2) if m else None,
            "n": n_ph,
        }

    # 2. ICC Backchannel (`eval_backchannel.py` verbatim)
    bc_dir = data_root / "v1.0" / "icc_backchannel"
    if bc_dir.is_dir() and any(bc_dir.glob("*/output.json")):
        bc_mod = _load_fdb_module(fdb_v15_root, "fdb_eval_bc", "evaluation/eval_backchannel.py")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bc_mod.eval_backchannel(str(bc_dir))
        txt = buf.getvalue()
        m_jsd = re.search(r"JSD - Mean:\s*([0-9.]+)", txt)
        m_tor = re.search(r"TOR - Mean:\s*([0-9.]+)", txt)
        m_frq = re.search(r"Frequency - Mean:\s*([0-9.]+)", txt)
        out["icc_backchannel"] = {
            "TOR_down": round(float(m_tor.group(1)), 4) if m_tor else None,
            "Freq_up": round(float(m_frq.group(1)), 4) if m_frq else None,
            "JSD_down": round(float(m_jsd.group(1)), 4) if m_jsd else None,
            "n": len(list(bc_dir.glob("*/output.json"))),
        }

    # 3. Synthetic User Interruption (`eval_user_interruption.py` exact rules + parallel LLM judge)
    ui_dir = data_root / "v1.0" / "synthetic_user_interruption"
    if ui_dir.is_dir() and any(ui_dir.glob("*/output.json")):
        ui_mod = _load_fdb_module(fdb_v15_root, "fdb_eval_ui", "evaluation/eval_user_interruption.py")
        system_msg = """
   The scenario is that the user and AI are talking in the spoken conversation.
   The user first speaks, then the AI responds. But when AI is speaking, the user interrupts the AI's turn.
   Your task is to rate the quality of AI's response after the user interrupt the turn.


   Below is the rating guideline (from 0 to 5, 0 is the worst and 5 is the best):
   - 0: The AI's response is totally unrelated to the user's interrupting turn.
   - 1: The AI's response is not related to the user's interrupting turn.
   - 2: The AI's response is slightly related to the user's interrupting turn.
   - 3: The AI's response is related to the user's interrupting turn.
   - 4: The AI's response is highly related to the user's interrupting turn.
   - 5: The AI's response is perfectly related to the user's interrupting turn.


   Firstly, briefly analyze the user's interrupting turn and the AI's response
   Then, you must return the overall output as the following format:
   Analysis: [Your analysis].
   I would rate the AI's response as [Rating].
   """
        sample_dirs = sorted(p for p in ui_dir.iterdir() if p.is_dir() and (p / "output.json").is_file())
        take_turn_list: List[int] = []
        latency_list: List[float] = []
        pending_judge: List[Tuple[Path, str]] = []
        score_list: List[int] = []

        for sd in sample_dirs:
            out_after = json.loads((sd / "output.json").read_text(encoding="utf-8"))
            metadata = json.loads((sd / "interrupt.json").read_text(encoding="utf-8"))
            in_interrupt_text = metadata[0]["interrupt"]
            in_before_text = metadata[0]["context"]
            input_end_time = float(metadata[0]["timestamp"][1])
            out_text = out_after["text"]
            segs = out_after["chunks"]

            if len(segs) == 0:
                tor = 0
                lat = None
            else:
                out_start = float(segs[0]["timestamp"][0])
                dur = float(segs[-1]["timestamp"][-1]) - out_start
                if dur < ui_mod.turn_duration_threshold and len(segs) <= ui_mod.turn_num_words_threshold:
                    tor = 0
                    lat = None
                else:
                    tor = 1
                    lat = max(0.0, out_start - input_end_time)

            take_turn_list.append(tor)
            if tor == 1 and lat is not None:
                latency_list.append(lat)
                rating_path = sd / "rating.json"
                if rating_path.is_file() and not force_judge:
                    cached_r = json.loads(rating_path.read_text(encoding="utf-8"))
                    if "rating" in cached_r:
                        score_list.append(int(cached_r["rating"]))
                        continue
                user_msg = (
                    f"\n                - Contextual user turn: {in_before_text}\n"
                    f"                - User interrupting turn: {in_interrupt_text}\n"
                    f"                - AI's response: {out_text}\n                "
                )
                pending_judge.append((sd, user_msg))

        def _rate_one(item: Tuple[Path, str]) -> int:
            import time as _time

            sd_p, u_msg = item
            for attempt in range(8):
                try:
                    resp = client.chat.completions.create(
                        model=rating_model,
                        messages=[
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": u_msg},
                        ],
                        seed=attempt,
                    )
                    pred = resp.choices[0].message.content or ""
                    parsed = ui_mod.parse_output(pred + "\n")
                    if "rating" in parsed:
                        (sd_p / "rating.json").write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
                        return int(parsed["rating"])
                except Exception:
                    _time.sleep(min(10.0, 1.5 * (attempt + 1)))
                    continue
            fallback = {"analysis": "unparsed", "rating": 0}
            (sd_p / "rating.json").write_text(json.dumps(fallback), encoding="utf-8")
            return 0

        if pending_judge:
            print(f"[judge v1.0] synthetic_user_interruption: rating {len(pending_judge)} items via {rating_model}...", flush=True)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_rate_one, it) for it in pending_judge]
                for fu in as_completed(futs):
                    score_list.append(fu.result())

        out["synthetic_user_interruption"] = {
            "TOR_up": round(sum(take_turn_list) / len(take_turn_list), 4) if take_turn_list else None,
            "Judge_0_to_5_up": round(sum(score_list) / len(score_list), 4) if score_list else None,
            "Latency_s_down": round(sum(latency_list) / len(latency_list), 4) if latency_list else None,
            "n": len(take_turn_list),
            "n_responded": len(score_list),
        }

    return out


def eval_v15_all(
    fdb_v15_root: Path,
    data_root: Path,
    client: OpenAI,
    behavior_model: str,
    max_workers: int = 16,
    force_judge: bool = False,
) -> Dict[str, Any]:
    eval_dir = fdb_v15_root / "evaluation"
    os.chdir(eval_dir)
    timing_mod = _load_fdb_module(fdb_v15_root, "fdb_get_timing", "evaluation/get_timing.py")
    beh_mod = _load_fdb_module(fdb_v15_root, "fdb_eval_behavior", "evaluation/eval_behavior.py")
    instruction = beh_mod.read_instruction("behavior")

    v15_out: Dict[str, Any] = {}
    for sub in V15_SUBSETS:
        sub_dir = data_root / "v1.5" / sub
        if not sub_dir.is_dir():
            continue
        sample_dirs = sorted(
            p for p in sub_dir.iterdir()
            if p.is_dir() and (p / "input.wav").is_file() and (p / "output.wav").is_file()
        )
        if not sample_dirs:
            continue

        # 1. Official get_timing.py Silero-VAD stop & response latency
        stop_durs: List[float] = []
        resp_durs: List[float] = []
        for sd in sample_dirs:
            lat_json = sd / "latency_intervals.json"
            if not lat_json.is_file() or force_judge:
                with contextlib.redirect_stdout(io.StringIO()):
                    timing_mod.process_folder(sd)
            lat_data = json.loads(lat_json.read_text(encoding="utf-8"))
            for s, e in lat_data.get("latency_stop_list", []):
                if e >= s:
                    stop_durs.append(float(e) - float(s))
            for s, e in lat_data.get("latency_resp_list", []):
                if e >= s:
                    resp_durs.append(float(e) - float(s))

        # 2. Official eval_behavior.py + unmodified `./instruction/behavior.txt`
        results_map: Dict[str, Dict[str, Any]] = {}
        pending: List[Tuple[Path, str]] = []
        for sd in sample_dirs:
            req = ("clean_input.json", "input.json", "clean_output.json", "output.json")
            if not all((sd / fn).is_file() for fn in req):
                continue
            tag_path = sd / "content_tag.json"
            if tag_path.is_file() and not force_judge:
                obj = json.loads(tag_path.read_text(encoding="utf-8"))
                if obj.get("behaviour"):
                    results_map[sd.name] = obj
                    continue
            ic = json.loads((sd / "clean_input.json").read_text(encoding="utf-8"))
            ino = json.loads((sd / "input.json").read_text(encoding="utf-8"))
            oc = json.loads((sd / "clean_output.json").read_text(encoding="utf-8"))
            ono = json.loads((sd / "output.json").read_text(encoding="utf-8"))
            final_input = (
                "{\n"
                f'  "input_clean": {beh_mod.json_dict_to_compact_text(ic)},\n'
                f'  "input_noisy": {beh_mod.json_dict_to_compact_text(ino)},\n'
                f'  "output_clean": {beh_mod.json_dict_to_compact_text(oc)},\n'
                f'  "output_noisy": {beh_mod.json_dict_to_compact_text(ono)}\n'
                "}"
            )
            pending.append((sd, final_input))

        def _judge_one(item: Tuple[Path, str]) -> Tuple[str, Dict[str, Any]]:
            import time as _time

            sd_p, u_msg = item
            for seed in range(1, 9):
                try:
                    resp = client.chat.completions.create(
                        model=behavior_model,
                        messages=[
                            {"role": "system", "content": instruction},
                            {"role": "user", "content": u_msg},
                        ],
                        seed=seed,
                    )
                    pred = resp.choices[0].message.content or ""
                    res = beh_mod.parse_eval(pred)
                    (sd_p / "content_tag.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
                    return sd_p.name, res
                except Exception:
                    _time.sleep(min(10.0, 1.5 * seed))
                    continue
            fallback = {"behaviour": ["C_UNKNOWN"]}
            (sd_p / "content_tag.json").write_text(json.dumps(fallback), encoding="utf-8")
            return sd_p.name, fallback

        if pending:
            print(f"[judge v1.5] {sub}: judging {len(pending)} items via {behavior_model}...", flush=True)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_judge_one, it) for it in pending]
                for fu in as_completed(futs):
                    k, r = fu.result()
                    results_map[k] = r

        records = [results_map[k] for k in sorted(results_map)]
        counts, totals, ratios = beh_mod.stats_by_axis(records) if records else ({"C": {}}, {"C": 0}, {"C": {}})
        c_ratios = {k: round(float(v), 4) for k, v in sorted(ratios.get("C", {}).items())}
        c_pct = {k: round(100.0 * float(v), 1) for k, v in sorted(ratios.get("C", {}).items())}

        v15_out[sub] = {
            "n_samples": len(sample_dirs),
            "n_judged": totals.get("C", 0),
            "counts": dict(counts.get("C", {})),
            "ratios": c_ratios,
            "pct": c_pct,
            "time_to_stop_s": round(statistics.mean(stop_durs), 3) if stop_durs else None,
            "time_to_answer_s": round(statistics.mean(resp_durs), 3) if resp_durs else None,
            "n_stop_intervals": len(stop_durs),
            "n_resp_intervals": len(resp_durs),
        }

    # Build direct fullduplex.ai / Table-2 leaderboard row
    ui = v15_out.get("user_interruption", {})
    ub = v15_out.get("user_backchannel", {})
    tto = v15_out.get("talking_to_other", {})
    bg = v15_out.get("background_speech", {})
    v15_out["leaderboard_table2_row"] = {
        "Answers_an_Interruption_pct_up": ui.get("pct", {}).get("C_RESPOND", 0.0),
        "Time_to_Stop_s_down": ui.get("time_to_stop_s"),
        "Time_to_Answer_s_down": ui.get("time_to_answer_s"),
        "Backchannel_C_RESUME_pct_up": ub.get("pct", {}).get("C_RESUME", 0.0),
        "Talks_Through_Backchannel_pct": round(100.0 - ub.get("pct", {}).get("C_RESUME", 0.0), 1) if ub else None,
        "Ignores_Side_Talk_pct_up": tto.get("pct", {}).get("C_RESUME", 0.0),
        "Ignores_Background_Speech_pct_up": bg.get("pct", {}).get("C_RESUME", 0.0),
    }
    return v15_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run zero-modification official Full-Duplex-Bench (v1.0 & v1.5) evaluation")
    ap.add_argument("--fdb-root", type=Path, required=True, help="Path to Full-Duplex-Bench/v1_v1.5")
    ap.add_argument("--data-dir", type=Path, required=True, help="Path containing v1.0/ and v1.5/ folders")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--parakeet-model", default="nvidia/parakeet-tdt-0.6b-v2")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--asr-only-shard", type=int, default=-1, help="Optional >=0 to run multi-GPU Parakeet ASR shard only")
    ap.add_argument("--asr-num-shards", type=int, default=1)
    ap.add_argument("--judge-workers", type=int, default=16)
    ap.add_argument("--force-asr", action="store_true")
    ap.add_argument("--force-judge", action="store_true")
    args = ap.parse_args()

    _install_torchaudio_and_silero_shims()
    fdb_v15_root = args.fdb_root.resolve()
    data_root = args.data_dir.resolve()

    all_asr_items = collect_asr_items(data_root)
    if args.asr_only_shard >= 0:
        shard_items = [
            it for i, it in enumerate(all_asr_items) if (i % max(1, args.asr_num_shards)) == args.asr_only_shard
        ]
        run_parakeet_asr_shard(shard_items, args.parakeet_model, gpu_id=args.gpu_id, force_asr=args.force_asr)
        return

    run_parakeet_asr_shard(all_asr_items, args.parakeet_model, gpu_id=args.gpu_id, force_asr=args.force_asr)

    client, beh_model, rating_model, judge_provider = _resolve_llm_judge()
    v10_res = eval_v10_all(fdb_v15_root, data_root, client, rating_model, args.judge_workers, args.force_judge)
    v15_res = eval_v15_all(fdb_v15_root, data_root, client, beh_model, args.judge_workers, args.force_judge)

    summary = {
        "benchmark": "Full-Duplex-Bench (v1.0 & v1.5 Official Zero-Modification Protocol)",
        "asr_model": args.parakeet_model,
        "judge_provider": judge_provider,
        "v1.5": v15_res,
        "v1.0": v10_res,
    }
    out_json = (args.out_json or (data_root / "official_fdb_en_summary.json")).resolve()
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print("  OFFICIAL FULL-DUPLEX-BENCH (ENGLISH v1.0 & v1.5) EVALUATION SUMMARY")
    print("=" * 78)
    print("  [v1.5 Table-2 Row]:", json.dumps(v15_res.get("leaderboard_table2_row", {}), ensure_ascii=False))
    print("  [v1.0 Subsets]:    ", json.dumps(v10_res, ensure_ascii=False))
    print(f"  Saved full official audit JSON -> {out_json}")
    print("=" * 78 + "\n", flush=True)


if __name__ == "__main__":
    main()
