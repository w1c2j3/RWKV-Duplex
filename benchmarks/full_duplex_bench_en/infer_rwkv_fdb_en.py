#!/usr/bin/env python3
"""Strictly causal frame-by-frame streaming runner for RWKV-Duplex on Full-Duplex-Bench (v1.0 & v1.5).

Uses the exact same causal 80 ms (1280-sample @ 16 kHz) zero-lookahead streaming engine
(`CausalDuplexRunner`) as `benchmarks/humdial_fdbench/infer_rwkv_duplex.py`, adapted ONLY for
Full-Duplex-Bench's per-sample directory structure:
  - v1.0 (`synthetic_pause_handling`, `icc_backchannel`, `synthetic_user_interruption`):
      `{task}/{sample_id}/input.wav` -> `{task}/{sample_id}/output.wav`
  - v1.5 (`user_interruption`, `user_backchannel`, `talking_to_other`, `background_speech`):
      `{task}/{sample_id}/input.wav` -> `{task}/{sample_id}/output.wav`
      `{task}/{sample_id}/clean_input.wav` -> `{task}/{sample_id}/clean_output.wav`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.humdial_fdbench.infer_rwkv_duplex import CausalDuplexRunner, build_parser

V10_TASKS: tuple[str, ...] = (
    "v1.0/synthetic_pause_handling",
    "v1.0/icc_backchannel",
    "v1.0/synthetic_user_interruption",
)
V15_TASKS: tuple[str, ...] = (
    "v1.5/user_interruption",
    "v1.5/user_backchannel",
    "v1.5/talking_to_other",
    "v1.5/background_speech",
)
ALL_FDB_TASKS: tuple[str, ...] = V15_TASKS + V10_TASKS


def collect_fdb_wavs(
    data_root: Path,
    tasks: List[str],
    max_per_task: int = 0,
    include_clean: bool = True,
    overwrite: bool = False,
) -> List[Tuple[str, Path, Path]]:
    todo: List[Tuple[str, Path, Path]] = []
    for task in tasks:
        task_dir = data_root / task
        if not task_dir.is_dir():
            continue
        sample_dirs = sorted(
            p for p in task_dir.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
        if max_per_task > 0:
            sample_dirs = sample_dirs[:max_per_task]
        is_v15 = task.startswith("v1.5/") or any((sd / "clean_input.wav").is_file() for sd in sample_dirs[:3])
        for sd in sample_dirs:
            inp = sd / "input.wav"
            out = sd / "output.wav"
            if inp.is_file() and (overwrite or not out.is_file()):
                todo.append((task, inp, out))
            if is_v15 and include_clean:
                cinp = sd / "clean_input.wav"
                cout = sd / "clean_output.wav"
                if cinp.is_file() and (overwrite or not cout.is_file()):
                    todo.append((task, cinp, cout))
    return todo


def main() -> None:
    ap = build_parser()
    ap.description = "Causal RWKV-Duplex streaming runner for English Full-Duplex-Bench (v1.0 & v1.5)"
    ap.add_argument(
        "--tasks",
        default=",".join(ALL_FDB_TASKS),
        help="Comma-separated Full-Duplex-Bench tasks relative to --data-dir",
    )
    ap.add_argument("--max-per-task", type=int, default=0, help="0 = all samples in each task")
    ap.add_argument("--skip-clean", action="store_true", help="Skip clean_input.wav in v1.5")
    ap.add_argument("--shard-idx", type=int, default=0, help="0-based worker shard index")
    ap.add_argument("--num-shards", type=int, default=1, help="Total parallel GPU shards")
    args = ap.parse_args()

    data_root = Path(args.data_dir).resolve()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    all_todo = collect_fdb_wavs(
        data_root,
        tasks,
        max_per_task=args.max_per_task,
        include_clean=not args.skip_clean,
        overwrite=args.overwrite,
    )
    todo = [item for i, item in enumerate(all_todo) if (i % max(1, args.num_shards)) == args.shard_idx]
    print(
        f"[fdb-en shard {args.shard_idx}/{args.num_shards}] Queued {len(todo)} / {len(all_todo)} WAVs on GPU {args.gpu_id}",
        flush=True,
    )
    if not todo:
        return

    runner = CausalDuplexRunner(args)
    t_begin = time.perf_counter()
    agg_stats: List[Dict[str, Any]] = []
    try:
        for idx, (task, wp, out_wp) in enumerate(todo, 1):
            t_file = time.perf_counter()
            st = runner.process_wav(wp, out_wp)
            el_file = time.perf_counter() - t_file
            st.update(
                {
                    "task": task,
                    "sample": wp.parent.name,
                    "wav": wp.name,
                    "compute_s": round(el_file, 3),
                }
            )
            agg_stats.append(st)
            if idx == 1 or idx % 10 == 0 or idx == len(todo):
                elapsed = time.perf_counter() - t_begin
                rate = idx / max(elapsed, 1e-3)
                eta = (len(todo) - idx) / max(rate, 1e-6)
                print(
                    f"[fdb-en gpu{args.gpu_id} {idx:4d}/{len(todo):4d}] {task}/{wp.parent.name}/{wp.name} | "
                    f"turns={st['turns_started']} bi={st['barge_ins']} bc={st['backchannels_ignored']} | "
                    f"{el_file:.2f}s/wav | ETA {eta/60:.1f}m",
                    flush=True,
                )
    finally:
        runner.close()

    log_path = (
        Path(args.stats_out)
        if args.stats_out
        else (data_root / f"inference_stats_shard{args.shard_idx}.json")
    )
    log_path.write_text(json.dumps(agg_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[fdb-en gpu{args.gpu_id}] Completed {len(agg_stats)} WAVs in {(time.perf_counter() - t_begin)/60:.2f} min -> {log_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
