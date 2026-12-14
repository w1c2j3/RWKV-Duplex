#!/usr/bin/env python3
"""Resumable parallel multi-stream chunked SSH uploader via ProxyJump (bypasses UDP QoS)."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def run_ssh(host: str, jump: str, remote_cmd: str, input_bytes: bytes | None = None, timeout: int = 180) -> subprocess.CompletedProcess:
    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ControlMaster=no",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15",
        "-o", "ServerAliveCountMax=6",
    ]
    if jump:
        cmd.extend(["-J", jump])
    cmd.extend([host, remote_cmd])
    return subprocess.run(cmd, input=input_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)


def upload_file(local_path: Path, host: str, remote_path: str, jump: str, workers: int, chunk_mb: int) -> None:
    total_bytes = local_path.stat().st_size
    chunk_bytes = chunk_mb * 1024 * 1024
    num_chunks = (total_bytes + chunk_bytes - 1) // chunk_bytes
    remote_tmp = f"{remote_path}.part"
    remote_dir = os.path.dirname(remote_path)

    print(
        f"[upload] {local_path} ({total_bytes / 1024**2:.1f} MiB, {num_chunks} x {chunk_mb}MiB chunks) "
        f"-> {host}:{remote_path} (jump={jump or 'direct'}, workers={workers})",
        flush=True,
    )

    # Check if remote file already matches SHA-256
    local_sha = sha256_file(local_path)
    chk = run_ssh(
        host,
        jump,
        f"mkdir -p {shlex.quote(remote_dir)} && chmod 0700 {shlex.quote(remote_dir)} && "
        f"if [ -f {shlex.quote(remote_path)} ]; then sha256sum {shlex.quote(remote_path)} | awk '{{print $1}}'; fi",
        timeout=120,
    )
    if chk.returncode == 0 and chk.stdout.decode().strip() == local_sha:
        print(f"[upload] ALREADY PRESENT & VERIFIED (sha256={local_sha[:16]}...)! Skipping.", flush=True)
        return

    # Pre-allocate remote temp file with 0600 permissions
    prep = run_ssh(
        host,
        jump,
        f"umask 077 && truncate -s {total_bytes} {shlex.quote(remote_tmp)} && chmod 0600 {shlex.quote(remote_tmp)}",
        timeout=60,
    )
    if prep.returncode != 0:
        raise RuntimeError(f"Remote prepare failed: {prep.stderr.decode(errors='ignore')}")

    # Check existing chunk hashes on remote_tmp for resume support
    done_chunks = set()
    probe_py = (
        f"import hashlib, os, sys; p={remote_tmp!r}; cb={chunk_bytes}; n={num_chunks}\n"
        f"if os.path.exists(p) and os.path.getsize(p)=={total_bytes}:\n"
        f"  with open(p,'rb') as f:\n"
        f"    for i in range(n):\n"
        f"      b=f.read(cb)\n"
        f"      print(i, hashlib.md5(b).hexdigest())\n"
    )
    r_probe = run_ssh(host, jump, f"python3 -c {shlex.quote(probe_py)}", timeout=180)
    if r_probe.returncode == 0 and r_probe.stdout:
        remote_md5 = {}
        for line in r_probe.stdout.decode().splitlines():
            parts = line.strip().split()
            if len(parts) == 2:
                remote_md5[int(parts[0])] = parts[1]
        with open(local_path, "rb") as lf:
            for i in range(num_chunks):
                b = lf.read(chunk_bytes)
                if remote_md5.get(i) == hashlib.md5(b).hexdigest():
                    done_chunks.add(i)
        if done_chunks:
            print(f"[upload] Resuming: {len(done_chunks)}/{num_chunks} chunks already match!", flush=True)

    todo = [i for i in range(num_chunks) if i not in done_chunks]
    lock = threading.Lock()
    bytes_sent = [0]
    chunks_done = [len(done_chunks)]
    t0 = time.time()

    def _send_chunk(idx: int) -> None:
        off = idx * chunk_bytes
        length = min(chunk_bytes, total_bytes - off)
        with open(local_path, "rb") as lf:
            lf.seek(off)
            data = lf.read(length)
        expected_md5 = hashlib.md5(data).hexdigest()

        # Python remote writer verifies exact length + MD5 before confirming
        writer_py = (
            f"import hashlib, os, sys; data = sys.stdin.buffer.read()\n"
            f"if len(data) != {length}: sys.exit(2)\n"
            f"if hashlib.md5(data).hexdigest() != {expected_md5!r}: sys.exit(3)\n"
            f"fd = os.open({remote_tmp!r}, os.O_WRONLY)\n"
            f"try:\n"
            f"  os.pwrite(fd, data, {off})\n"
            f"finally:\n"
            f"  os.close(fd)\n"
        )
        remote_cmd = f"python3 -c {shlex.quote(writer_py)}"
        for attempt in range(1, 8):
            try:
                res = run_ssh(host, jump, remote_cmd, input_bytes=data, timeout=max(90, chunk_mb * 20))
                if res.returncode == 0:
                    with lock:
                        bytes_sent[0] += length
                        chunks_done[0] += 1
                        dt = max(1e-3, time.time() - t0)
                        rate = bytes_sent[0] / dt / (1024 * 1024)
                        rem_bytes = (num_chunks - chunks_done[0]) * chunk_bytes
                        eta_min = (rem_bytes / max(1e-3, bytes_sent[0] / dt)) / 60.0
                        if chunks_done[0] % 8 == 0 or chunks_done[0] == num_chunks or chunks_done[0] <= 4:
                            print(
                                f"[upload] {chunks_done[0]}/{num_chunks} chunks "
                                f"({100.0 * chunks_done[0] / num_chunks:.1f}%) | "
                                f"{rate:.2f} MiB/s | ETA {eta_min:.1f} min",
                                flush=True,
                            )
                    return
                err = res.stderr.decode(errors="ignore").strip()
                print(f"[upload] chunk {idx} attempt {attempt} failed rc={res.returncode}: {err[:120]}", flush=True)
            except Exception as e:
                print(f"[upload] chunk {idx} attempt {attempt} exc: {e}", flush=True)
            time.sleep(min(10, attempt * 2))
        raise RuntimeError(f"Chunk {idx} failed after 7 retries!")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_send_chunk, i) for i in todo]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    # Final atomic verify & move
    fin = run_ssh(
        host,
        jump,
        f"rsha=$(sha256sum {shlex.quote(remote_tmp)} | awk '{{print $1}}'); "
        f"if [ \"$rsha\" != {shlex.quote(local_sha)} ]; then echo \"SHA MISMATCH $rsha\"; exit 4; fi; "
        f"chmod 0600 {shlex.quote(remote_tmp)} && mv -f {shlex.quote(remote_tmp)} {shlex.quote(remote_path)} && echo VERIFIED",
        timeout=240,
    )
    if fin.returncode != 0 or "VERIFIED" not in fin.stdout.decode():
        raise RuntimeError(f"Final SHA-256 verification failed: {fin.stdout.decode()} {fin.stderr.decode()}")

    dt_tot = time.time() - t0
    print(
        f"[upload] SUCCESS! {local_path.name} -> {host}:{remote_path} "
        f"(sha256={local_sha[:16]}..., elapsed={dt_tot/60:.1f} min, avg={bytes_sent[0]/max(1e-3,dt_tot)/1024**2:.2f} MiB/s)",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--local", required=True)
    p.add_argument("--host", required=True)
    p.add_argument("--remote", required=True)
    p.add_argument("--jump", default="rwkv-pro8")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--chunk-mb", type=int, default=8)
    args = p.parse_args()
    upload_file(Path(args.local), args.host, args.remote, args.jump, args.workers, args.chunk_mb)


if __name__ == "__main__":
    main()
