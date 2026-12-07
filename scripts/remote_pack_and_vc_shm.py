#!/usr/bin/env python3
"""
Zero-SSD, 0%-Local-GPU 4x4090 Data Pipeline on remote server (rwkv-125):
  1. `pack-asr`: Streams balanced Chinese ASR WAV batches into remote /dev/shm (RAM tmpfs),
     packs `.duplex` across remote GPUs, encrypts immediately in RAM with public.pem -> `.duplex.enc`,
     pulls `.duplex.enc` back locally, and wipes remote /dev/shm.
  2. `vc-pack-stereo`: Streams SmoothConv stereo WAV+JSON batches into remote /dev/shm,
     runs Seed-VC across remote GPUs to unify Left (Agent) channel to ONE fixed voice (`nahida_anchor.wav`)
     while keeping Right (User) channel 100% original multi-speaker human speech,
     packs `.duplex` with MimiCodec, encrypts immediately with public.pem -> `.duplex.enc`,
     pulls `.duplex.enc` (+ a few sample WAVs for local auditioning) back locally, and wipes remote /dev/shm.
"""

import argparse
import concurrent.futures
import os
import secrets
import shlex
import subprocess
import tarfile
import tempfile
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent


def ssh_run(host: str, cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, cmd], check=check)


def pack_one_asr_manifest(
    host: str,
    gpu_id: int,
    tsv_path: Path,
    out_enc_local: Path,
    pubkey_local: Path,
    remote_repo: str,
    max_frames: int = 384,
) -> None:
    if out_enc_local.exists() and out_enc_local.stat().st_size > 1024:
        print(f"[pack-asr GPU{gpu_id}] Skip existing {out_enc_local.name}", flush=True)
        return

    lines = [l for l in tsv_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    shm_dir = f"/dev/shm/.asr_{secrets.token_hex(6)}_g{gpu_id}"
    print(f"[pack-asr GPU{gpu_id}] Staging {len(lines)} WAVs for {tsv_path.name} -> {host}:{shm_dir}...", flush=True)

    try:
        ssh_run(host, f"umask 077 && mkdir -p {shlex.quote(shm_dir)}/wavs && chmod 700 {shlex.quote(shm_dir)}")

        # Build local tar containing WAVs + rewritten remote TSV + public.pem, stream over SSH directly into /dev/shm
        rewritten: List[str] = []
        with tempfile.TemporaryDirectory(prefix=f"asr_tar_g{gpu_id}_") as td:
            tsv_remote_local = Path(td) / "manifest.tsv"
            wav_items: List[Tuple[Path, str]] = []
            for idx, line in enumerate(lines):
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                sid, wpath_s, txt = parts[0], parts[1], parts[2]
                wp = Path(wpath_s)
                if not wp.exists():
                    continue
                rel = f"wavs/{idx:06d}.wav"
                wav_items.append((wp, rel))
                rewritten.append(f"{sid}\t{shm_dir}/{rel}\t{txt}")

            tsv_remote_local.write_text("\n".join(rewritten) + "\n", encoding="utf-8")

            # Stream tar over SSH directly into remote /dev/shm (zero disk touch on remote!)
            proc = subprocess.Popen(
                ["ssh", "-o", "BatchMode=yes", host, f"tar -xf - -C {shlex.quote(shm_dir)}"],
                stdin=subprocess.PIPE,
            )
            assert proc.stdin is not None
            with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
                tf.add(tsv_remote_local, arcname="manifest.tsv")
                tf.add(pubkey_local, arcname="public.pem")
                for wp, rel in wav_items:
                    tf.add(wp, arcname=rel)
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError(f"SSH tar stream failed for {tsv_path.name}")

        print(f"[pack-asr GPU{gpu_id}] Packing + encrypting {len(rewritten)} clips on {host} GPU {gpu_id}...", flush=True)
        remote_cmd = (
            f"set -e; cd {shlex.quote(remote_repo)}; "
            f"CUDA_VISIBLE_DEVICES={gpu_id} ./build/duplex_wav_pack "
            f"--mimi models/mimi/model.safetensors "
            f"--asr-manifest {shlex.quote(shm_dir)}/manifest.tsv "
            f"--vocab src/rwkv/rwkv_vocab_v20230424.txt "
            f"--max-frames {max_frames} "
            f"--out-shard {shlex.quote(shm_dir)}/out.duplex; "
            f"python3 scripts/duplex_vault.py encrypt-shard "
            f"--in {shlex.quote(shm_dir)}/out.duplex "
            f"--out {shlex.quote(shm_dir)}/out.duplex.enc "
            f"--pubkey {shlex.quote(shm_dir)}/public.pem; "
            f"rm -f {shlex.quote(shm_dir)}/out.duplex"
        )
        ssh_run(host, remote_cmd)

        out_enc_local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-aP", f"{host}:{shm_dir}/out.duplex.enc", str(out_enc_local)],
            check=True,
        )
        print(f"[pack-asr GPU{gpu_id}] DONE -> {out_enc_local} ({out_enc_local.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
    finally:
        ssh_run(host, f"rm -rf {shlex.quote(shm_dir)}", check=False)


def vc_and_pack_one_stereo_batch(
    host: str,
    gpu_id: int,
    wav_paths: List[Path],
    ref_wav_local: Path,
    out_enc_local: Path,
    pubkey_local: Path,
    remote_repo: str,
    sample_out_dir: Path | None = None,
    diffusion_steps: int = 20,
    window_frames: int = 128,
) -> None:
    if out_enc_local.exists() and out_enc_local.stat().st_size > 1024:
        print(f"[vc-stereo GPU{gpu_id}] Skip existing {out_enc_local.name}", flush=True)
        return

    shm_dir = f"/dev/shm/.vc_{secrets.token_hex(6)}_g{gpu_id}"
    print(f"[vc-stereo GPU{gpu_id}] Streaming {len(wav_paths)} stereo convs -> {host}:{shm_dir}...", flush=True)

    try:
        ssh_run(
            host,
            f"umask 077 && mkdir -p {shlex.quote(shm_dir)}/in {shlex.quote(shm_dir)}/vc && chmod 700 {shlex.quote(shm_dir)}",
        )
        proc = subprocess.Popen(
            ["ssh", "-o", "BatchMode=yes", host, f"tar -xf - -C {shlex.quote(shm_dir)}"],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
            tf.add(ref_wav_local, arcname="ref_voice.wav")
            tf.add(pubkey_local, arcname="public.pem")
            for wp in wav_paths:
                jp = wp.with_suffix(".json")
                if not jp.exists():
                    continue
                tf.add(wp, arcname=f"in/{wp.name}")
                tf.add(jp, arcname=f"in/{jp.name}")
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"SSH tar stream failed for stereo batch {out_enc_local.name}")

        print(f"[vc-stereo GPU{gpu_id}] Running Seed-VC (Nahida timbre) + Mimi pack + encrypt on GPU {gpu_id}...", flush=True)
        remote_cmd = (
            f"set -e; cd {shlex.quote(remote_repo)}; "
            f"export HF_ENDPOINT=https://hf-mirror.com; "
            f"CUDA_VISIBLE_DEVICES={gpu_id} .venv-vc/bin/python scripts/unify_agent_timbre_vc.py "
            f"--seed-vc-dir third_party/seed-vc "
            f"--python {shlex.quote(remote_repo)}/.venv-vc/bin/python "
            f"--ref-wav {shlex.quote(shm_dir)}/ref_voice.wav "
            f"--stereo-in-dir {shlex.quote(shm_dir)}/in "
            f"--stereo-out-dir {shlex.quote(shm_dir)}/vc "
            f"--diffusion-steps {diffusion_steps}; "
            f"rm -rf {shlex.quote(shm_dir)}/in; "
            f"CUDA_VISIBLE_DEVICES={gpu_id} ./build/duplex_wav_pack "
            f"--mimi models/mimi/model.safetensors "
            f"--stereo-dir {shlex.quote(shm_dir)}/vc "
            f"--vocab src/rwkv/rwkv_vocab_v20230424.txt "
            f"--window-frames {window_frames} --start-index 0 --max-files {len(wav_paths) + 10} "
            f"--out-shard {shlex.quote(shm_dir)}/out.duplex; "
            f"python3 scripts/duplex_vault.py encrypt-shard "
            f"--in {shlex.quote(shm_dir)}/out.duplex "
            f"--out {shlex.quote(shm_dir)}/out.duplex.enc "
            f"--pubkey {shlex.quote(shm_dir)}/public.pem; "
            f"rm -f {shlex.quote(shm_dir)}/out.duplex"
        )
        ssh_run(host, remote_cmd)

        out_enc_local.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-aP", f"{host}:{shm_dir}/out.duplex.enc", str(out_enc_local)],
            check=True,
        )
        if sample_out_dir is not None and wav_paths:
            sample_out_dir.mkdir(parents=True, exist_ok=True)
            first_name = wav_paths[0].name
            subprocess.run(
                ["rsync", "-a", f"{host}:{shm_dir}/vc/{first_name}", str(sample_out_dir / f"{out_enc_local.stem}_{first_name}")],
                check=False,
            )
        print(f"[vc-stereo GPU{gpu_id}] DONE -> {out_enc_local} ({out_enc_local.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
    finally:
        ssh_run(host, f"rm -rf {shlex.quote(shm_dir)}", check=False)


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-SSD 4x4090 remote packing + Seed-VC pipeline")
    sub = p.add_subparsers(dest="mode", required=True)

    pa = sub.add_parser("pack-asr")
    pa.add_argument("--host", default="rwkv-125")
    pa.add_argument("--remote-repo", default="/home/rwkv/rwkv-speechchat")
    pa.add_argument("--pubkey", default="~/.duplex_keys/public.pem")
    pa.add_argument("--tsvs", required=True, help="Comma-separated local ASR TSV manifests")
    pa.add_argument("--out-dir", default="models/datasets/cn_large/shards_enc")
    pa.add_argument("--gpus", default="0,1,2,3")
    pa.add_argument("--max-frames", type=int, default=384)

    pv = sub.add_parser("vc-pack-stereo")
    pv.add_argument("--host", default="rwkv-125")
    pv.add_argument("--remote-repo", default="/home/rwkv/rwkv-speechchat")
    pv.add_argument("--pubkey", default="~/.duplex_keys/public.pem")
    pv.add_argument("--ref-wav", required=True, help="Local Nahida anchor WAV")
    pv.add_argument("--stereo-dir", required=True, help="Local stereo WAV+JSON dir")
    pv.add_argument("--out-dir", default="models/datasets/cn_large/shards_enc")
    pv.add_argument("--prefix", default="cn_nahida_duplex")
    pv.add_argument("--sample-out-dir", default="models/datasets/cn_large/nahida_vc_samples")
    pv.add_argument("--start-index", type=int, default=0)
    pv.add_argument("--max-files", type=int, default=200)
    pv.add_argument("--batch-size", type=int, default=50)
    pv.add_argument("--diffusion-steps", type=int, default=20)
    pv.add_argument("--gpus", default="0,1,2,3")

    args = p.parse_args()
    pubkey = Path(args.pubkey).expanduser()
    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]

    if args.mode == "pack-asr":
        tsvs = [Path(t.strip()) for t in args.tsvs.split(",") if t.strip()]
        out_dir = Path(args.out_dir)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            futs = []
            for i, tsv in enumerate(tsvs):
                gid = gpus[i % len(gpus)]
                out_enc = out_dir / (tsv.stem + ".duplex.enc")
                futs.append(ex.submit(
                    pack_one_asr_manifest, args.host, gid, tsv, out_enc, pubkey, args.remote_repo, args.max_frames
                ))
            for fut in futs:
                fut.result()

    elif args.mode == "vc-pack-stereo":
        sdir = Path(args.stereo_dir)
        wavs = sorted(sdir.glob("*.wav"), key=lambda x: int(x.stem) if x.stem.isdigit() else x.stem)
        wavs = wavs[args.start_index : args.start_index + args.max_files]
        batches = [wavs[i : i + args.batch_size] for i in range(0, len(wavs), args.batch_size)]
        out_dir = Path(args.out_dir)
        samp_dir = Path(args.sample_out_dir) if args.sample_out_dir else None
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
            futs = []
            for bi, batch in enumerate(batches):
                gid = gpus[bi % len(gpus)]
                out_enc = out_dir / f"{args.prefix}_{bi:02d}.duplex.enc"
                futs.append(ex.submit(
                    vc_and_pack_one_stereo_batch,
                    args.host, gid, batch, Path(args.ref_wav), out_enc, pubkey,
                    args.remote_repo, samp_dir, args.diffusion_steps,
                ))
            for fut in futs:
                fut.result()


if __name__ == "__main__":
    main()
