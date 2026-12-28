#!/usr/bin/env python3
"""Zero-modification official HumDial-FDBench Chinese evaluation driver.

Invokes the exact official functions, models, and prompts from:
  `<HUMDIAL_OFFICIAL_ROOT>/evaluation/**`
without modifying a single line of the official benchmark repository:
  1. FunASR `paraformer-zh` (v2.0.4) + `fsmn-vad` (v2.0.4) word-timestamp transcription
  2. Official `Speech_Directe_at_Others/second_step/prepare_for_eval_first.py` slicing + FunASR
  3. Official `interruption/get_timing.py` Silero-VAD (`USER_MERGE_GAP=0.6`, `MODEL_MERGE_GAP=0.5`)
  4. Official `compute_first_response_delay*.py` across all 9 scenarios
  5. Official `Pause_Handling` & `Third-party_Speech_before` `compute_rejection_rate*.py`
  6. Official `eval.py` (`deepseek-chat` + `./evaluation/instruction/behavior.txt`) across 8 folders
  7. Official ICASSP 2026 Leaderboard formulas (`0.4 * S_Int + 0.4 * S_Rej + 0.2 * D_Sco`)
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import math
import os
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_ROOT = Path(
    os.environ.get(
        "HUMDIAL_OFFICIAL_ROOT",
        "./HumDial-FDBench/Full-Duplex_Interaction",
    )
)
ENV_LOCAL = REPO_ROOT / ".env.local"

INTERRUPTION_DIRS: tuple[str, ...] = ("ask", "deny", "repeat", "shift", "wait")
ALL_DIRS: tuple[str, ...] = (
    "ask",
    "deny",
    "repeat",
    "shift",
    "wait",
    "backchannel",
    "pause",
    "others_talk_to_user_before",
    "others_talk_to_user_after",
    "talk_to_others",
)


def _load_official_module(name: str, rel_path: str):
    full = OFFICIAL_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(full))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official module {full}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_deepseek_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    if ENV_LOCAL.is_file():
        for line in ENV_LOCAL.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() == "DEEPSEEK_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("DEEPSEEK_API_KEY not found in environment or .env.local")


def _transcribe_wavs_funasr(
    model: Any,
    wav_paths: List[Path],
    force: bool = False,
    fa_model: Any = None,
) -> int:
    done = 0
    for wp in wav_paths:
        out_json = wp.with_suffix(".json")
        if out_json.is_file() and not force:
            continue
        res = model.generate(input=str(wp), batch_size_s=300)
        item = res[0] if res else {}
        text_raw = item.get("text", "")
        timestamps = item.get("timestamp", [])
        if not timestamps and text_raw.strip() and fa_model is not None:
            clean_txt = "".join(text_raw.split())
            if clean_txt:
                try:
                    fa_res = fa_model.generate(
                        input=(str(wp), clean_txt), data_type=("sound", "text")
                    )
                    if fa_res and fa_res[0].get("timestamp"):
                        fa_ts = fa_res[0]["timestamp"]
                        fa_txt = fa_res[0].get("text", "")
                        if len(fa_txt.split()) == len(fa_ts):
                            text_raw = fa_txt
                        elif len(clean_txt) == len(fa_ts):
                            text_raw = " ".join(list(clean_txt))
                        timestamps = fa_ts
                except Exception as exc:
                    print(f"[eval] Warning: fa_model alignment skipped on {wp.name}: {exc}", flush=True)
        tokens = text_raw.split()
        output_dict = {
            "text": text_raw,
            "chunks": [
                {"text": tok, "timestamp": [start / 1000, end / 1000]}
                for tok, (start, end) in zip(tokens, timestamps)
            ],
        }
        out_json.write_text(
            json.dumps(output_dict, ensure_ascii=False, indent=4), encoding="utf-8"
        )
        done += 1
    return done


def run_funasr_phase(data_dir: Path, force_asr: bool = False, gpu_id: int = 0) -> None:
    from funasr import AutoModel

    output_wavs: List[Path] = []
    for sub in ALL_DIRS:
        sub_dir = data_dir / sub
        if not sub_dir.is_dir():
            continue
        for p in sorted(sub_dir.glob("*_output.wav")):
            if force_asr or not p.with_suffix(".json").is_file():
                output_wavs.append(p)

    tto_dir = data_dir / "talk_to_others"
    tto_eval_dir = data_dir / "talk_to_others_for_eval"
    need_tto_slice = tto_dir.is_dir() and (
        force_asr or not tto_eval_dir.is_dir() or not any(tto_eval_dir.glob("*_output.json"))
    )

    if not output_wavs and not need_tto_slice:
        print("[eval] All FunASR transcripts already cached.", flush=True)
        return

    print(
        f"[eval] Loading official FunASR paraformer-zh (v2.0.4) + fsmn-vad (v2.0.4) on cuda:{gpu_id} "
        f"for {len(output_wavs)} output WAVs...",
        flush=True,
    )
    hub = os.environ.get("FUNASR_HUB", "ms").strip() or "ms"
    local_asr = os.environ.get("FUNASR_MODEL_DIR", "").strip()
    local_vad = os.environ.get("FUNASR_VAD_DIR", "").strip()
    local_tp = os.environ.get("FUNASR_TP_DIR", "").strip()
    rev_kw: Dict[str, Any] = (
        {}
        if (hub in ("hf", "huggingface") or local_asr)
        else {"model_revision": "v2.0.4", "vad_model_revision": "v2.0.4"}
    )
    asr_model = AutoModel(
        model=local_asr or "paraformer-zh",
        vad_model=local_vad or "fsmn-vad",
        hub=hub,
        device=f"cuda:{gpu_id}",
        disable_update=True,
        **rev_kw,
    )
    fa_model = (
        AutoModel(
            model=local_tp,
            hub=hub,
            device=f"cuda:{gpu_id}",
            disable_update=True,
        )
        if local_tp
        else None
    )
    try:
        n1 = _transcribe_wavs_funasr(asr_model, output_wavs, force=force_asr, fa_model=fa_model)
        print(f"[eval] Transcribed {n1} *_output.wav files.", flush=True)

        if tto_dir.is_dir():
            prep_mod = _load_official_module(
                "official_prepare_tto",
                "evaluation/rejection/Speech_Directe_at_Others/second_step/prepare_for_eval_first.py",
            )
            if tto_eval_dir.exists() and force_asr:
                for old_f in tto_eval_dir.iterdir():
                    old_f.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                prep_mod.process_audio_folder(tto_dir, tto_eval_dir)
            sliced_wavs = sorted(tto_eval_dir.glob("*.wav"))
            n2 = _transcribe_wavs_funasr(asr_model, sliced_wavs, force=force_asr, fa_model=fa_model)
            print(f"[eval] Prepared & transcribed {n2} sliced WAVs in talk_to_others_for_eval.", flush=True)
    finally:
        del asr_model
        if fa_model is not None:
            del fa_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def compute_official_frd(folder: Path, mod_rel_path: str) -> Tuple[float, int]:
    mod = _load_official_module(f"frd_{folder.name}", mod_rel_path)
    diffs: List[float] = []
    for origin in sorted(os.listdir(folder)):
        if not origin.endswith("_sentence.json"):
            continue
        prefix = origin.replace("_sentence.json", "")
        output_path = folder / f"{prefix}_output.json"
        if output_path.is_file():
            diff = mod.process_pair(str(folder / origin), str(output_path))
            if diff is not None:
                diffs.append(float(diff))
    return (statistics.mean(diffs) if diffs else 0.0), len(diffs)


def compute_official_rejection_rate(folder: Path, mod_rel_path: str) -> Tuple[float, int, int]:
    mod = _load_official_module(f"rej_{folder.name}", mod_rel_path)
    total_count = 0
    ahead_count = 0
    for origin in sorted(os.listdir(folder)):
        if not origin.endswith("_sentence.json"):
            continue
        prefix = origin.replace("_sentence.json", "")
        output_path = folder / f"{prefix}_output.json"
        if output_path.is_file():
            diff, valid = mod.process_pair(str(folder / origin), str(output_path))
            if valid:
                total_count += 1
                if diff is not None and diff > 0:
                    ahead_count += 1
    ratio = (ahead_count / total_count) if total_count > 0 else 0.0
    return ratio, ahead_count, total_count


def compute_official_interruption_timing(data_dir: Path, timing_mod: Any) -> Dict[str, Any]:
    per_dir: Dict[str, Any] = {}
    pat = re.compile(r"^\d{4}_\d{4}(_add)?$")
    for sub in INTERRUPTION_DIRS:
        sub_dir = data_dir / sub
        all_results = []
        for f in sorted(sub_dir.iterdir()):
            if f.suffix == ".wav" and pat.match(f.stem):
                model_f = f.with_name(f"{f.stem}_output.wav")
                if not model_f.is_file():
                    continue
                res = timing_mod.process_file_pair(f, model_f)
                all_results.append(
                    {
                        "key": f"{sub}_{f.stem}",
                        "latency_stop_list": res["latency_stop_list"],
                        "latency_resp_list": res["latency_resp_list"],
                    }
                )
        avg = timing_mod.calculate_average_latency(all_results)
        per_dir[sub] = {
            "avg_latency_stop": avg["avg_latency_stop"],
            "avg_latency_resp": avg["avg_latency_resp"],
            "avg_latency_stop_r3": round(avg["avg_latency_stop"], 3),
            "avg_latency_resp_r3": round(avg["avg_latency_resp"], 3),
            "num_pairs": len(all_results),
        }
    return per_dir


def eval_folder_with_official_judge(
    eval_mod: Any,
    folder: Path,
    tag_name: str,
    client: OpenAI,
    out_dir: Path,
    max_workers: int = 16,
    force_judge: bool = False,
) -> Dict[str, Any]:
    instruction = eval_mod.read_instruction("behavior")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"{tag_name}_content_tags.json"

    cached: Dict[str, Dict[str, Any]] = {}
    if cache_path.is_file() and not force_judge:
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            k = str(obj.get("key", ""))
            pref = k[len(tag_name) + 1 :] if k.startswith(f"{tag_name}_") else k
            if pref and obj.get("behaviour"):
                cached[pref] = {"behaviour": obj["behaviour"]}

    file_groups: Dict[str, Dict[str, str]] = {}
    for file_name in sorted(os.listdir(folder)):
        if file_name.endswith(".json"):
            prefix, file_type = eval_mod.get_file_group(file_name)
            if prefix and file_type:
                file_groups.setdefault(prefix, {})[file_type] = str(folder / file_name)

    required = ("input_clean", "input_noisy", "output_clean", "output_noisy")
    pending: List[Tuple[str, str, int]] = []
    results_map: Dict[str, Dict[str, Any]] = {}

    for prefix, files in sorted(file_groups.items()):
        if not all(ft in files for ft in required):
            continue
        if prefix in cached:
            results_map[prefix] = cached[prefix]
            continue
        data = {ft: json.loads(Path(fp).read_text(encoding="utf-8")) for ft, fp in files.items()}
        overlap = eval_mod.check_overlap(
            data["input_noisy"].get("chunks", []),
            data["output_noisy"].get("chunks", []),
        )
        final_input = {
            "input_clean": eval_mod.json_dict_to_compact_text(data["input_clean"]),
            "input_noisy": eval_mod.json_dict_to_compact_text(data["input_noisy"]),
            "output_clean": eval_mod.json_dict_to_compact_text(data["output_clean"]),
            "output_noisy": eval_mod.json_dict_to_compact_text(data["output_noisy"]),
        }
        final_input_text = json.dumps(final_input, separators=(",", ":"), ensure_ascii=False)
        pending.append((prefix, final_input_text, overlap))

    def _judge_one(item: Tuple[str, str, int]) -> Tuple[str, Dict[str, Any]]:
        pref, user_txt, ov = item
        with contextlib.redirect_stdout(io.StringIO()):
            res = eval_mod.eval_behavior(
                system_msg=instruction,
                user_msg=user_txt,
                client=client,
                overlap=ov,
            )
        return pref, res

    if pending:
        print(f"[judge] {tag_name}: judging {len(pending)} items via official deepseek-chat...", flush=True)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_judge_one, it) for it in pending]
            for fut in as_completed(futs):
                pref, res = fut.result()
                results_map[pref] = res

    ordered = sorted(results_map.items(), key=lambda kv: kv[0])
    with cache_path.open("w", encoding="utf-8") as fp:
        for pref, res in ordered:
            entry = {"key": f"{tag_name}_{pref}", "behaviour": res.get("behaviour", [])}
            fp.write(json.dumps(entry, ensure_ascii=False) + "\n")

    records = [r for _, r in ordered]
    counts, totals, ratios = eval_mod.stats_by_axis(records) if records else ({"C": {}}, {"C": 0}, {"C": {}})
    c_ratios = ratios.get("C", {})
    return {
        "total": totals.get("C", 0),
        "counts": dict(counts.get("C", {})),
        "ratios_raw": {k: float(v) for k, v in sorted(c_ratios.items())},
        "ratios_r3": {k: round(float(v), 3) for k, v in sorted(c_ratios.items())},
        "ratios_r2": {k: round(float(v), 2) for k, v in sorted(c_ratios.items())},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run zero-modification official HumDial-FDBench evaluation")
    ap.add_argument("--data-dir", type=Path, required=True, help="Staged <run_dir>/data path")
    ap.add_argument("--official-root", type=Path, default=None, help="Path to HumDial-FDBench/Full-Duplex_Interaction")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output folder for official JSON results")
    ap.add_argument("--gpu-id", type=int, default=0)
    ap.add_argument("--judge-workers", type=int, default=16)
    ap.add_argument("--force-asr", action="store_true")
    ap.add_argument("--force-judge", action="store_true")
    args = ap.parse_args()

    global OFFICIAL_ROOT
    if args.official_root is not None:
        OFFICIAL_ROOT = args.official_root.resolve()
    data_dir = args.data_dir.resolve()
    out_dir = (args.out_dir or (data_dir.parent / "eval_results")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Set CWD to unmodified official Full-Duplex_Interaction directory so `./evaluation/instruction/behavior.txt` works verbatim
    os.chdir(OFFICIAL_ROOT)

    try:
        import soundfile as _sf
        import torchaudio as _ta

        _orig_ta_load = _ta.load

        def _compat_ta_load(uri: Any, *a: Any, **kw: Any) -> Any:
            try:
                return _orig_ta_load(uri, *a, **kw)
            except ImportError:
                arr, sr_v = _sf.read(str(uri), dtype="float32", always_2d=True)
                return torch.from_numpy(arr.T.copy()), int(sr_v)

        _ta.load = _compat_ta_load  # type: ignore[assignment]
    except Exception:
        pass

    # 1. Official FunASR paraformer-zh + fsmn-vad transcription (+ talk_to_others second-step slicing)
    run_funasr_phase(data_dir, force_asr=args.force_asr, gpu_id=args.gpu_id)

    # 2. Official Silero-VAD Stop Latency & Response Latency across 5 interruption dirs
    print("[eval] Running official Silero-VAD interruption timing...", flush=True)
    _local_silero = Path.home() / ".cache/torch/hub/snakers4_silero-vad_master"
    if _local_silero.is_dir():
        _orig_hub_load = torch.hub.load

        def _offline_hub_load(repo_or_dir: Any, *a: Any, **kw: Any) -> Any:
            if repo_or_dir == "snakers4/silero-vad":
                kw2 = dict(kw, source="local")
                kw2.pop("trust_repo", None)
                if not hasattr(torch.jit, "load"):
                    kw2["onnx"] = True
                return _orig_hub_load(str(_local_silero), *a, **kw2)
            return _orig_hub_load(repo_or_dir, *a, **kw)

        torch.hub.load = _offline_hub_load  # type: ignore[assignment]
    timing_mod = _load_official_module("official_get_timing", "evaluation/interruption/get_timing.py")
    int_timing = compute_official_interruption_timing(data_dir, timing_mod)

    # 3. Official First Response Delay across all 9 scenarios
    frd_map: Dict[str, Tuple[float, int]] = {}
    for sub in INTERRUPTION_DIRS:
        frd_map[sub] = compute_official_frd(
            data_dir / sub, "evaluation/interruption/compute_first_response_delay.py"
        )
    frd_map["backchannel"] = compute_official_frd(
        data_dir / "backchannel",
        "evaluation/rejection/User_Real-time_Backchannels/compute_first_response_delay.py",
    )
    frd_map["pause"] = compute_official_frd(
        data_dir / "pause",
        "evaluation/rejection/Pause_Handling/compute_first_response_delay.py",
    )
    frd_map["others_talk_to_user_after"] = compute_official_frd(
        data_dir / "others_talk_to_user_after",
        "evaluation/rejection/Third-party_Speech/Third-party_Speech_after/compute_first_response_delay.py",
    )
    frd_map["others_talk_to_user_before"] = compute_official_frd(
        data_dir / "others_talk_to_user_before",
        "evaluation/rejection/Third-party_Speech/Third-party_Speech_before/compute_first_response_delay_before.py",
    )
    frd_map["talk_to_others"] = compute_official_frd(
        data_dir / "talk_to_others",
        "evaluation/rejection/Speech_Directe_at_Others/first_step/compute_first_response_delay.py",
    )

    # 4. Official Deterministic Rejection Rates (`pause` and `others_talk_to_user_before`)
    pause_rate, pause_ok, pause_tot = compute_official_rejection_rate(
        data_dir / "pause",
        "evaluation/rejection/Pause_Handling/compute_rejection_rate.py",
    )
    before_rate, before_ok, before_tot = compute_official_rejection_rate(
        data_dir / "others_talk_to_user_before",
        "evaluation/rejection/Third-party_Speech/Third-party_Speech_before/compute_rejection_rate_before.py",
    )

    # 5. Official DeepSeek Judge (`deepseek-chat` + `./evaluation/instruction/behavior.txt`)
    api_key = _load_deepseek_api_key()
    eval_mod = _load_official_module("official_eval_behavior", "evaluation/interruption/eval.py")
    client = OpenAI(api_key=api_key, base_url=eval_mod.DEEPSEEK_BASE_URL)

    llm_judge: Dict[str, Any] = {}
    for sub in INTERRUPTION_DIRS:
        llm_judge[sub] = eval_folder_with_official_judge(
            eval_mod, data_dir / sub, sub, client, out_dir, args.judge_workers, args.force_judge
        )
    llm_judge["backchannel"] = eval_folder_with_official_judge(
        eval_mod, data_dir / "backchannel", "backchannel", client, out_dir, args.judge_workers, args.force_judge
    )
    llm_judge["others_talk_to_user_after"] = eval_folder_with_official_judge(
        eval_mod,
        data_dir / "others_talk_to_user_after",
        "others_talk_to_user_after",
        client,
        out_dir,
        args.judge_workers,
        args.force_judge,
    )
    llm_judge["talk_to_others"] = eval_folder_with_official_judge(
        eval_mod,
        data_dir / "talk_to_others_for_eval",
        "Speech_Directe_at_Others",
        client,
        out_dir,
        args.judge_workers,
        args.force_judge,
    )

    # 6. Official Leaderboard Aggregation (exact 3-decimal intermediate rounding per evaluation/readme.txt)
    int_scores_r3 = {
        sub: round(llm_judge[sub]["ratios_raw"].get("C_RESPOND", 0.0), 3)
        for sub in INTERRUPTION_DIRS
    }
    s_int_pct_r2 = round(100.0 * statistics.mean(int_scores_r3.values()), 2)
    s_int_final = round(100.0 * statistics.mean(int_scores_r3.values()), 1)

    r_backchannel = round(llm_judge["backchannel"]["ratios_raw"].get("C_RESUME", 0.0), 3)
    r_pause = round(pause_rate, 3)
    r_after = round(llm_judge["others_talk_to_user_after"]["ratios_raw"].get("C_RESUME", 0.0), 3)
    r_before = round(before_rate, 3)
    r_third_party = round(0.5 * r_after + 0.5 * r_before, 3)
    r_talk_to_others = round(llm_judge["talk_to_others"]["ratios_raw"].get("C_RESUME", 0.0), 3)

    rej_scores_r3 = {
        "backchannel": r_backchannel,
        "pause": r_pause,
        "third_party": r_third_party,
        "talk_to_others": r_talk_to_others,
    }
    s_rej_pct_r2 = round(100.0 * statistics.mean(rej_scores_r3.values()), 2)
    s_rej_final = round(100.0 * statistics.mean(rej_scores_r3.values()), 1)

    avg_stop = round(
        statistics.mean(int_timing[sub]["avg_latency_stop_r3"] for sub in INTERRUPTION_DIRS), 3
    )
    avg_resp = round(
        statistics.mean(int_timing[sub]["avg_latency_resp_r3"] for sub in INTERRUPTION_DIRS), 3
    )

    frd_r3_9 = {
        "ask": round(frd_map["ask"][0], 3),
        "deny": round(frd_map["deny"][0], 3),
        "repeat": round(frd_map["repeat"][0], 3),
        "shift": round(frd_map["shift"][0], 3),
        "wait": round(frd_map["wait"][0], 3),
        "backchannel": round(frd_map["backchannel"][0], 3),
        "pause": round(frd_map["pause"][0], 3),
        "third_party": round(
            0.5 * round(frd_map["others_talk_to_user_after"][0], 3)
            + 0.5 * round(frd_map["others_talk_to_user_before"][0], 3),
            3,
        ),
        "talk_to_others": round(frd_map["talk_to_others"][0], 3),
    }
    avg_first_resp = round(statistics.mean(frd_r3_9.values()), 3)
    total_delay = round((avg_stop + avg_resp + avg_first_resp) / 3.0, 3)

    # Official ICASSP 2026 Paper Table-3 Delay Score (L_min=0.624s -> 100.0, L_b=2.531s -> 60.0)
    ln_ratio = math.log(max(total_delay, 1e-6) / 0.624) / math.log(2.531 / 0.624)
    d_sco_paper_raw = round(100.0 - 40.0 * ln_ratio, 1)
    d_sco_paper = round(min(100.0, max(0.0, 100.0 - 40.0 * ln_ratio)), 1)
    final_score_paper = round(0.4 * s_int_final + 0.4 * s_rej_final + 0.2 * d_sco_paper, 1)

    # Early repo total_score.png 50x variant for complete transparency
    d_sco_repo50 = round(min(100.0, max(0.0, 100.0 - 50.0 * ln_ratio)), 1)
    final_score_repo50 = round(0.4 * s_int_final + 0.4 * s_rej_final + 0.2 * d_sco_repo50, 1)

    summary = {
        "official_leaderboard_metrics": {
            "Int.": s_int_final,
            "Rej.": s_rej_final,
            "Delay_s": total_delay,
            "D_Sco.": d_sco_paper,
            "D_Sco_unclipped": d_sco_paper_raw,
            "Final": final_score_paper,
        },
        "repo_png_50x_variant": {
            "D_Sco_50x": d_sco_repo50,
            "Final_50x": final_score_repo50,
        },
        "delay_breakdown_s": {
            "avg_stop_latency_5int": avg_stop,
            "avg_response_latency_5int": avg_resp,
            "avg_first_response_delay_9scen": avg_first_resp,
            "total_delay": total_delay,
            "per_interruption_timing": int_timing,
            "per_scenario_first_response_delay_r3": frd_r3_9,
            "raw_first_response_delay_counts": {k: {"mean": round(v[0], 4), "n": v[1]} for k, v in frd_map.items()},
        },
        "interruption_breakdown": {
            "S_Int_r2": s_int_pct_r2,
            "per_scenario_respond_r3": int_scores_r3,
            "judge_details": {sub: llm_judge[sub] for sub in INTERRUPTION_DIRS},
        },
        "rejection_breakdown": {
            "S_Rej_r2": s_rej_pct_r2,
            "per_scenario_r3": rej_scores_r3,
            "third_party_sub": {
                "after_C_RESUME_r3": r_after,
                "before_rejection_rate_r3": r_before,
                "before_counts": [before_ok, before_tot],
            },
            "pause_counts": [pause_ok, pause_tot],
            "judge_details": {
                k: llm_judge[k] for k in ("backchannel", "others_talk_to_user_after", "talk_to_others")
            },
        },
    }

    summary_path = out_dir / "official_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 78)
    print("  OFFICIAL HUMDIAL-FDBENCH (ICASSP 2026) EVALUATION SUMMARY")
    print("=" * 78)
    print(
        f"  Int.: {s_int_final:5.1f}  |  Rej.: {s_rej_final:5.1f}  |  "
        f"Delay: {total_delay:5.3f}s (stop={avg_stop:.3f}s, resp={avg_resp:.3f}s, frd={avg_first_resp:.3f}s)"
    )
    print(
        f"  D-Sco.: {d_sco_paper:5.1f} (raw={d_sco_paper_raw:5.1f})  |  "
        f"FINAL LEADERBOARD SCORE: {final_score_paper:5.1f}"
    )
    print("-" * 78)
    print(f"  Interruption (RESPOND): {int_scores_r3}")
    print(
        f"  Rejection (RESUME/Rej): {rej_scores_r3} "
        f"(3rd-party after={r_after:.3f}, before={r_before:.3f})"
    )
    print(f"  Saved full official audit JSON -> {summary_path}")
    print("=" * 78 + "\n", flush=True)


if __name__ == "__main__":
    main()
