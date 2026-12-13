"""Strict Zero-Trust 4-Stage All-RWKV7 Curriculum Coordinator (Single Strictest Oracle Mode Only).

Security Guarantees (Zero Legacy `DKR1` / `RWKV_VAULT_SOCK` Fallbacks):
  1. `private.pem`, `zero_trust_morph.key`, and ALL master shard secrets `K_shard` remain 100% on your
     LOCAL workstation (`LocalKeyOracle`).
  2. Reserves raw SSH `stdin/stdout` (`fd 0 / fd 1`) exclusively for binary `ZTOR` RPCs and redirects
     `fd 1 -> fd 2 (stderr)` so no print/NCCL log ever touches the binary stream.
  3. Spawns all 4x RTX 4090 DDP ranks directly with unnamed `AF_UNIX` `socketpair()` FDs and a
     millisecond-0 `PR_SET_DUMPABLE=0` + `RLIMIT_CORE=0` bootstrap BEFORE `import torch`.
  4. Base morphed models (`--thinker-base`, `--talker-base`) and all stage checkpoints are encrypted
     `RWKVPWE2` (`RWKVSFT1` zero-pickle safe-tensor) containers verified with role-bound `AAD` and
     live SPKI SHA-256 public-key pinning.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

from train_py.crypto.rwkvdpe2_vault import RemoteOracleMultiplexer, spawn_zero_env_ddp_workers
from train_py.data.vault_io import harden_process_memory

STAGE_ORDER = ["s1", "s1_5", "s2", "s3a", "s3b"]


class _TeeLogger:
    def __init__(self, stream, log_path: Optional[Path]) -> None:
        self._stream = stream
        self._file = None
        if log_path is not None:
            fd = os.open(str(log_path), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
            self._file = os.fdopen(fd, "a", encoding="utf-8")

    def write(self, data: str) -> int:
        self._stream.write(data)
        self._stream.flush()
        if self._file is not None:
            self._file.write(data)
            self._file.flush()
        return len(data)

    def flush(self) -> None:
        self._stream.flush()
        if self._file is not None:
            self._file.flush()


def run_stage(
    stage_label: str,
    nproc: int,
    port: int,
    module: str,
    module_args: List[str],
    multiplexer: RemoteOracleMultiplexer,
) -> None:
    t0 = time.time()
    print(f"\n==================== [START {stage_label}] ====================", flush=True)
    print(f"[ZERO-ENV SPAWN {nproc}xGPU] python -m {module} {' '.join(module_args)}", flush=True)
    rc = spawn_zero_env_ddp_workers(
        nproc=nproc,
        master_port=port,
        module=module,
        module_args=module_args,
        multiplexer=multiplexer,
    )
    dt = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"[{stage_label}] FAILED with exit code {rc} after {dt:.1f}s")
    print(f"==================== [DONE {stage_label} in {dt / 60.0:.1f} min] ====================\n", flush=True)


def require_promoted_checkpoint(stage_dir: Path, stage_name: str) -> Path:
    ckpt = stage_dir / f"thinker_{stage_name}_best.pth.enc"
    gate_file = stage_dir / f"thinker_{stage_name}_gate.json"
    if gate_file.exists():
        info = json.loads(gate_file.read_text(encoding="utf-8"))
        if not info.get("any_gate_passed", False):
            raise RuntimeError(
                f"Refusing to promote stage '{stage_name}': gate did not pass ({info.get('last_gate_msg', '')})"
            )
    if not ckpt.exists():
        raise RuntimeError(
            f"Refusing to promote stage '{stage_name}': promoted checkpoint not found at {ckpt}"
        )
    return ckpt


def _build_curriculum_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strict Zero-Trust 4x4090 All-RWKV7 Curriculum Coordinator")
    parser.add_argument("--start-stage", choices=STAGE_ORDER, default="s1")
    parser.add_argument("--end-stage", choices=STAGE_ORDER, default="s3b")
    parser.add_argument("--nproc", type=int, default=4)
    parser.add_argument("--vault-dir", default="/dev/shm/rwkv_zt_vault")
    parser.add_argument("--ckpt-dir", default="/home/rwkv/.zt_vault/ckpts")
    parser.add_argument("--pubkey", default="/home/rwkv/.zt_vault/public.pem")
    parser.add_argument(
        "--thinker-base",
        default="/home/rwkv/.zt_vault/bases/thinker_2.9b_zt.pth.enc",
        help="Encrypted RWKVPWE2 morphed Thinker base (.pth.enc)",
    )
    parser.add_argument(
        "--talker-base",
        default="/home/rwkv/.zt_vault/bases/talker_0.4b_zt.pth.enc",
        help="Encrypted RWKVPWE2 morphed Talker base (.pth.enc)",
    )
    parser.add_argument("--batch-size-thinker", type=int, default=6)
    parser.add_argument("--batch-size-talker", type=int, default=8)
    parser.add_argument("--tbptt-win", type=int, default=256)
    parser.add_argument("--s1-resume-enc", default="")
    parser.add_argument("--s2-resume-enc", default="AUTO", help="Path to s1_5 ckpt, or NONE if folded into base")
    parser.add_argument("--s1-epochs", type=int, default=4)
    parser.add_argument("--s15-epochs", type=int, default=6)
    parser.add_argument("--s2-epochs", type=int, default=7)
    parser.add_argument("--s3a-epochs", type=int, default=12)
    parser.add_argument("--s3b-epochs", type=int, default=24)
    parser.add_argument("--log-file", default="", help="Mirror logs to restricted 0600 file")
    return parser


def run_with_existing_multiplexer(multiplexer: RemoteOracleMultiplexer, raw_argv: List[str]) -> None:
    args = _build_curriculum_parser().parse_args(raw_argv)
    harden_process_memory()
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(ckpt_dir, 0o700)

    if args.log_file:
        lp = Path(args.log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        sys.stdout = _TeeLogger(sys.stderr, lp)  # type: ignore[assignment]

    print(
        "[curriculum-ZT] Strict Zero-Code Sealed-Memfd Zygote Multiplexer active "
        "(0 master DEKs on server, 0 disk imports across stages, 0ns PR_SET_DUMPABLE=0 fork!)",
        flush=True,
    )

    start_idx = STAGE_ORDER.index(args.start_stage)
    end_idx = STAGE_ORDER.index(args.end_stage)
    vault = Path(args.vault_dir)
    s1_out = ckpt_dir / "s1"
    s15_out = ckpt_dir / "s1_5"
    s2_out = ckpt_dir / "s2"
    s3a_out = ckpt_dir / "s3a"
    s3b_out = ckpt_dir / "s3b"
    s3_hid_tr = vault / "s3_train_hid"
    s3_hid_va = vault / "s3_val_hid"

    try:
        if start_idx <= STAGE_ORDER.index("s1") <= end_idx:
            s1_args = [
                "--stage",
                "s1",
                "--base-pth",
                args.thinker_base,
                "--train-shards",
                str(vault / "s1_train"),
                "--val-shards",
                str(vault / "s1_val"),
                "--pubkey",
                args.pubkey,
                "--out-dir",
                str(s1_out),
                "--batch-size",
                str(args.batch_size_thinker),
                "--tbptt-win",
                str(args.tbptt_win),
                "--epochs",
                str(args.s1_epochs),
                "--require-gate-pass",
            ]
            if args.s1_resume_enc and Path(args.s1_resume_enc).exists():
                s1_args.extend(["--resume-enc", args.s1_resume_enc])
            run_stage(
                "Stage 1: RWKV-7 2.9B AudioAdapter + LoRA ASR Alignment (Zero-Trust)",
                args.nproc,
                29541,
                "train_py.train_thinker",
                s1_args,
                multiplexer=multiplexer,
            )

        if start_idx <= STAGE_ORDER.index("s1_5") <= end_idx:
            s1_best = require_promoted_checkpoint(s1_out, "s1")
            run_stage(
                "Stage 1.5: RWKV-7 2.9B SpokenQA Anti-Deafening LoRA (Zero-Trust)",
                args.nproc,
                29542,
                "train_py.train_thinker",
                [
                    "--stage",
                    "s1_5",
                    "--base-pth",
                    args.thinker_base,
                    "--resume-enc",
                    str(s1_best),
                    "--train-shards",
                    str(vault / "s1_5_train"),
                    "--val-shards",
                    str(vault / "s1_5_val"),
                    "--pubkey",
                    args.pubkey,
                    "--out-dir",
                    str(s15_out),
                    "--batch-size",
                    str(args.batch_size_thinker),
                    "--tbptt-win",
                    str(args.tbptt_win),
                    "--epochs",
                    str(args.s15_epochs),
                    "--require-gate-pass",
                ],
                multiplexer=multiplexer,
            )

        if start_idx <= STAGE_ORDER.index("s2") <= end_idx:
            s2_args = [
                "--stage",
                "s2",
                "--base-pth",
                args.thinker_base,
                "--train-shards",
                str(vault / "s2_train"),
                "--val-shards",
                str(vault / "s2_val"),
                "--pubkey",
                args.pubkey,
                "--out-dir",
                str(s2_out),
                "--batch-size",
                str(args.batch_size_thinker),
                "--tbptt-win",
                str(args.tbptt_win),
                "--epochs",
                str(args.s2_epochs),
                "--require-gate-pass",
            ]
            if args.s2_resume_enc == "AUTO":
                if start_idx <= STAGE_ORDER.index("s1_5"):
                    cand = require_promoted_checkpoint(s15_out, "s1_5")
                    s2_args.extend(["--resume-enc", str(cand)])
                else:
                    cand = s15_out / "thinker_s1_5_best.pth.enc"
                    if cand.exists():
                        s2_args.extend(["--resume-enc", str(cand)])
            elif args.s2_resume_enc and args.s2_resume_enc != "NONE":
                s2_args.extend(["--resume-enc", args.s2_resume_enc])

            run_stage(
                "Stage 2: RWKV-7 2.9B Stateful Multi-Turn Full-Duplex (Zero-Trust)",
                args.nproc,
                29543,
                "train_py.train_thinker",
                s2_args,
                multiplexer=multiplexer,
            )

        if start_idx <= STAGE_ORDER.index("s3a") <= end_idx:
            s2_best = require_promoted_checkpoint(s2_out, "s2")
            s3_src_tr = vault / "s3_train" if (vault / "s3_train").exists() else (vault / "s2_train")
            s3_src_va = vault / "s3_val" if (vault / "s3_val").exists() else (vault / "s2_val")

            run_stage(
                "Stage 2->3: Extract Real Thinker post-ln_out Hidden States (Train, RWKVDPE2)",
                args.nproc,
                29544,
                "train_py.extract_thinker_hidden",
                [
                    "--base-pth",
                    args.thinker_base,
                    "--thinker-enc",
                    str(s2_best),
                    "--in-shards",
                    str(s3_src_tr),
                    "--out-dir",
                    str(s3_hid_tr),
                    "--pubkey",
                    args.pubkey,
                ],
                multiplexer=multiplexer,
            )
            run_stage(
                "Stage 2->3: Extract Real Thinker post-ln_out Hidden States (Val, RWKVDPE2)",
                args.nproc,
                29545,
                "train_py.extract_thinker_hidden",
                [
                    "--base-pth",
                    args.thinker_base,
                    "--thinker-enc",
                    str(s2_out / "thinker_s2_best.pth.enc"),
                    "--in-shards",
                    str(s3_src_va),
                    "--out-dir",
                    str(s3_hid_va),
                    "--pubkey",
                    args.pubkey,
                ],
                multiplexer=multiplexer,
            )

            run_stage(
                "Stage 3A: RWKV-7 0.4B Talker + 4L SwiGLU Depth Acoustic Pre-Alignment (Zero-Trust)",
                args.nproc,
                29546,
                "train_py.train_talker",
                [
                    "--stage",
                    "s3a",
                    "--talker-base-pth",
                    args.talker_base,
                    "--train-shards",
                    str(s3_hid_tr),
                    "--val-shards",
                    str(s3_hid_va),
                    "--pubkey",
                    args.pubkey,
                    "--out-dir",
                    str(s3a_out),
                    "--batch-size",
                    str(args.batch_size_talker),
                    "--tbptt-win",
                    str(args.tbptt_win),
                    "--epochs",
                    str(args.s3a_epochs),
                ],
                multiplexer=multiplexer,
            )

        if start_idx <= STAGE_ORDER.index("s3b") <= end_idx:
            run_stage(
                "Stage 3B: Thinker-Conditioned RWKV-7 0.4B Talker + 4L Depth Head (Zero-Trust)",
                args.nproc,
                29547,
                "train_py.train_talker",
                [
                    "--stage",
                    "s3b",
                    "--talker-base-pth",
                    args.talker_base,
                    "--resume-enc",
                    str(s3a_out / "talker_s3a_best.pth.enc"),
                    "--train-shards",
                    str(s3_hid_tr),
                    "--val-shards",
                    str(s3_hid_va),
                    "--pubkey",
                    args.pubkey,
                    "--out-dir",
                    str(s3b_out),
                    "--batch-size",
                    str(args.batch_size_talker),
                    "--tbptt-win",
                    str(args.tbptt_win),
                    "--lr-backbone",
                    "1.5e-5",
                    "--epochs",
                    str(args.s3b_epochs),
                ],
                multiplexer=multiplexer,
            )

        (ckpt_dir / "CURRICULUM_COMPLETED").write_text("ALL_4_STAGES_SUCCESS\n", encoding="utf-8")
        print("[curriculum-ZT] ALL STAGES COMPLETED SUCCESSFULLY! Encrypted RWKVPWE2 .pth.enc ready in:", ckpt_dir, flush=True)
    finally:
        pass


def main() -> None:
    _build_curriculum_parser().parse_args()
    harden_process_memory()
    raw_argv = sys.argv[1:]
    oracle_in_fd = os.dup(0)
    oracle_out_fd = os.dup(1)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.dup2(2, 1)
    os.close(devnull)
    os.set_inheritable(oracle_in_fd, False)
    os.set_inheritable(oracle_out_fd, False)

    multiplexer = RemoteOracleMultiplexer(upstream_in_fd=oracle_in_fd, upstream_out_fd=oracle_out_fd)
    try:
        run_with_existing_multiplexer(multiplexer, raw_argv)
    finally:
        multiplexer.close()


if __name__ == "__main__":
    main()
