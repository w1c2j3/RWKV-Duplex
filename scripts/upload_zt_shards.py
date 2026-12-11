#!/usr/bin/env python3
"""Uploads all local Zero-Trust Vault v3 RWKVDPE2 shards to rwkv-125:/dev/shm/rwkv_zt_vault via ProxyJump."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.parallel_ssh_upload import upload_file


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--local-dir", default="models/zt_morphed_v3/real_shards")
    p.add_argument("--host", default="rwkv-125")
    p.add_argument("--remote-dir", default="/dev/shm/rwkv_zt_vault")
    p.add_argument("--jump", default="mi250-1")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk-mb", type=int, default=8)
    args = p.parse_args()

    local_root = Path(args.local_dir)
    files = sorted(local_root.rglob("*.dpe2.duplex.enc"))
    if not files:
        raise FileNotFoundError(f"No .dpe2.duplex.enc shards found under {local_root}")

    total_mb = sum(f.stat().st_size for f in files) / (1024 * 1024)
    print(f"[upload-shards] Uploading {len(files)} RWKVDPE2 shards ({total_mb:.1f} MiB) -> {args.host}:{args.remote_dir}", flush=True)
    for idx, f in enumerate(files, start=1):
        rel = f.relative_to(local_root).as_posix()
        remote_p = f"{args.remote_dir.rstrip('/')}/{rel}"
        print(f"\n[upload-shards] ({idx}/{len(files)}) {rel} ({f.stat().st_size / 1024**2:.1f} MiB)", flush=True)
        upload_file(f, args.host, remote_p, args.jump, args.workers, args.chunk_mb)
    print(f"\n[upload-shards] ALL {len(files)} RWKVDPE2 SHARDS VERIFIED ON {args.host}:{args.remote_dir}!", flush=True)


if __name__ == "__main__":
    main()
