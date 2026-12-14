"""Strict Zero-Trust 4x RTX 4090 DDP Launcher (`SSH ZTOR Oracle -> Unnamed socketpair -> 4 DDP GPUs`).

Usage from your LOCAL workstation (private.pem & zero_trust_morph.key NEVER leave your local machine):
  python3 -m train_py.crypto.pack_local_zerotrust run-ssh-oracle \\
      --privkey ~/.duplex_keys/private.pem \\
      --host user@4x4090-server \\
      --remote-enc-paths "/dev/shm/rwkv_zt_vault,/models/zt_morphed" \\
      -- python3 -m train_py.launch_4x4090_vault \\
          --nproc 4 \\
          --ephemeral-shm \\
          --stage-to-shm /dev/shm/rwkv_zt_vault \\
          --module train_py.train_thinker -- \\
          --stage s2 \\
          --base-pth /models/zt_morphed/thinker_2.9b_s15_zt.pth.enc \\
          --train-shards "/dev/shm/rwkv_zt_vault/s2_*.dpe2.duplex.enc" \\
          --pubkey /models/public.pem \\
          --out-dir /dev/shm/rwkv_zt_vault/ckpts_s2

Security Guarantees (Single Strictest Mode — Zero Legacy `DKR1` / `RWKV_VAULT_SOCK` Fallbacks):
  1. Reserves raw SSH `stdin/stdout` exclusively for binary `ZTOR` per-record subkey RPCs (`0` master
     keys in server RAM, `0` secrets in `/proc/<pid>/environ`, `0` named sockets in `/proc/net/unix`).
  2. Spawns DDP workers with millisecond-0 `PR_SET_DUMPABLE=0` + `RLIMIT_CORE=0` BEFORE `import torch`.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
from pathlib import Path
from typing import List

from train_py.crypto.rwkvdpe2_vault import RemoteOracleMultiplexer, spawn_zero_env_ddp_workers
from train_py.data.vault_io import harden_process_memory


def stage_ciphertext_to_shm(src_glob: str, shm_dir: Path) -> None:
    shm_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(shm_dir, 0o700)
    files: List[str] = []
    for pat in src_glob.split(","):
        pat = pat.strip()
        if pat:
            files.extend(sorted(glob.glob(pat)))
    if not files:
        raise FileNotFoundError(f"No encrypted files matched --stage-src {src_glob!r}")
    for fpath in files:
        src = Path(fpath)
        dst = shm_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
            os.chmod(dst, 0o600)
    print(f"[launch_4x4090_vault] Staged {len(files)} RWKVDPE2 ciphertext shards into {shm_dir} (0700)", file=sys.stderr)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Strict Zero-Trust 4x4090 DDP Launcher (Unnamed socketpair)")
    parser.add_argument("--nproc", type=int, default=4, help="Number of GPUs (default: 4)")
    parser.add_argument("--master-port", type=int, default=29517)
    parser.add_argument("--stage-src", default="", help="Optional glob of .duplex.enc shards to stage into /dev/shm")
    parser.add_argument("--stage-to-shm", default="", help="Target /dev/shm directory (chmod 0700)")
    parser.add_argument("--ephemeral-shm", action="store_true", help="Wipe --stage-to-shm directory after run exits")
    parser.add_argument("--module", required=True, help="Target Python module, e.g. train_py.train_thinker")
    parser.add_argument("script_args", nargs=argparse.REMAINDER, help="Arguments after '--' forwarded to module")
    return parser


def run_with_existing_multiplexer(multiplexer: RemoteOracleMultiplexer, raw_argv: List[str]) -> None:
    args = _build_parser().parse_args(raw_argv)
    shm_path = Path(args.stage_to_shm) if args.stage_to_shm else None
    if args.stage_src and shm_path is not None:
        stage_ciphertext_to_shm(args.stage_src, shm_path)

    fwd_args = list(args.script_args)
    if fwd_args and fwd_args[0] == "--":
        fwd_args = fwd_args[1:]

    rc = 1
    try:
        rc = spawn_zero_env_ddp_workers(
            nproc=args.nproc,
            master_port=args.master_port,
            module=args.module,
            module_args=fwd_args,
            multiplexer=multiplexer,
        )
    finally:
        if args.ephemeral_shm and shm_path is not None and shm_path.exists():
            shutil.rmtree(shm_path, ignore_errors=True)
            print(f"[launch_4x4090_vault] Wiped ephemeral /dev/shm directory {shm_path}", file=sys.stderr)
    if rc != 0:
        sys.exit(rc)


def main() -> None:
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
