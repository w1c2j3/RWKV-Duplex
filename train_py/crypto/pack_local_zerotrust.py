"""Local Zero-Trust Dataset/Model Morpher & Live SSH Domain-Separated Ephemeral Key Oracle Launcher.

Security Guarantees (ALL secret keys `~/.duplex_keys/{private.pem, zero_trust_morph.key}` stay strictly LOCAL):
  1. `pack-local`:
     Reads local `.duplex` shards, applies:
       - `AudioFeatureMorpher` (`GL(512)` double-Haar scaled orthogonal + shift + DP micro-dither)
       - `MimiCodebookMorpher` (8 independent `S_2048` codebook permutations)
       - `RWKV7GaugeAndVocabMorpher` (`147,456` full-coverage Dirichlet homophonic clones, `0` `m=1` tokens)
       - Random 96-bit `sample_id` anonymization + continuous log-uniform loss-weight micro-jitter
     and writes `RWKVDPE2` `.dpe2.duplex.enc` shards (domain-labeled RSA-4096-OAEP + per-record HKDF-SHA256
     + 16KB random padding + shuffled physical offsets).
  2. `morph-model-local`:
     Locally folds optional `RWKVPWE2` Thinker checkpoint into clean BlinkDL `.pth` (`weights_only=True`),
     transforms all layers into the 4-Space Zero-Trust Gauge (`147,456` Dirichlet vocab), and encrypts the
     morphed server base model directly into a zero-pickle `RWKVPWE2` `.pth.enc` file!
  3. `run-ssh-oracle`:
     Reads ONLY the 512-byte RSA-wrapped headers from remote `RWKVDPE2` shards & `RWKVPWE2` models/ckpts,
     unwraps them in LOCAL workstation `mlock`'d RAM with `private.pem`, enforces strict shard-vs-ckpt OAEP
     domain separation + SPKI public-key pinning, and streams ephemeral 44B per-record subkeys over SSH stdio.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import secrets
import shlex
import struct
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, List, Tuple

import numpy as np

from train_py.crypto.remote_zygote import (
    SEALED_ZYGOTE_REMOTE_PY_SNIPPET,
    ZYGOTE_STREAM_MAGIC,
    build_server_runtime_zip_bytes,
    save_remote_env_lock,
    snapshot_remote_env,
    verify_snapshot_against_lock,
)

from train_py.crypto.rwkvdpe2_vault import (
    DirectEncryptedShardWriterV2,
    LocalKeyOracle,
)
from train_py.data.vault_io import (
    FLAG_HAS_AUDIO_FEAT,
    FLAG_HAS_MIMI_CODES,
    DuplexRecord,
    LocalPlainDuplexReader,
    harden_process_memory,
    load_encrypted_safe_checkpoint,
    pubkey_spki_sha256,
    save_encrypted_safe_checkpoint,
)

if TYPE_CHECKING:
    from train_py.crypto.zero_trust_morph import (
        AudioFeatureMorpher,
        MimiCodebookMorpher,
        RWKV7GaugeAndVocabMorpher,
    )


def morph_single_record(
    rec: DuplexRecord,
    audio_m: "AudioFeatureMorpher",
    mimi_m: "MimiCodebookMorpher",
    vocab_m: "RWKV7GaugeAndVocabMorpher",
    weight_jitter_max: float = 0.065,
) -> DuplexRecord:
    """De-plaintexts every channel of a `DuplexRecord` (random ID, `GL(512)` audio, `147,456` Dirichlet tokens, `S_2048^8` Mimi)."""
    anon_id = f"zt_{secrets.token_hex(12)}"
    af = (
        audio_m.morph_features(rec.audio_feat_fp16)
        if ((rec.flags & FLAG_HAS_AUDIO_FEAT) and rec.audio_feat_fp16 is not None)
        else None
    )
    prev_txt = vocab_m.morph_token_sequence(rec.prev_text_tokens)
    tgt_txt = vocab_m.morph_token_sequence(rec.target_text_tokens)

    prev_tool = vocab_m.morph_token_sequence(rec.prev_tool_tokens) if rec.prev_tool_tokens is not None else None
    tgt_tool = vocab_m.morph_token_sequence(rec.target_tool_tokens) if rec.target_tool_tokens is not None else None
    mc = (
        mimi_m.morph_codes(rec.mimi_codes)
        if ((rec.flags & FLAG_HAS_MIMI_CODES) and rec.mimi_codes is not None)
        else None
    )

    # Smooth continuous micro-jitter on loss weights eliminates exact `{0.10, 1.00, 3.00}` float tag fingerprinting
    # while keeping expected gradient unbiased and preserving `<= 0.25` / `>= 2.5` evaluation bands 100%!
    w_txt = np.asarray(rec.text_loss_weights, dtype=np.float32).copy()
    if weight_jitter_max > 0.0 and w_txt.size > 0:
        jitter = np.exp(np.random.default_rng().uniform(-weight_jitter_max, weight_jitter_max, size=w_txt.shape))
        w_txt = (w_txt * jitter).astype(np.float32)

    return DuplexRecord(
        sample_id=anon_id,
        num_frames=rec.num_frames,
        audio_feat_dim=rec.audio_feat_dim,
        mimi_num_codebooks=rec.mimi_num_codebooks,
        flags=rec.flags,
        audio_feat_fp16=af,
        prev_text_tokens=prev_txt,
        target_text_tokens=tgt_txt,
        text_loss_weights=w_txt,
        prev_tool_tokens=prev_tool,
        target_tool_tokens=tgt_tool,
        tool_loss_weights=(rec.tool_loss_weights.copy() if rec.tool_loss_weights is not None else None),
        mimi_codes=mc,
        thinker_hidden_fp16=rec.thinker_hidden_fp16,
    )


def cmd_pack_local(args: argparse.Namespace) -> None:
    from train_py.crypto.zero_trust_morph import (
        AudioFeatureMorpher,
        MimiCodebookMorpher,
        RWKV7GaugeAndVocabMorpher,
        generate_or_load_master_morph_secret,
    )
    from train_py.data.zero_disk_dataset import resolve_shard_paths

    harden_process_memory()
    secret = generate_or_load_master_morph_secret(args.morph_key)
    pin_fp = pubkey_spki_sha256(args.pubkey)
    audio_m = AudioFeatureMorpher(secret)
    mimi_m = MimiCodebookMorpher(secret)
    vocab_m = RWKV7GaugeAndVocabMorpher(secret)

    in_paths = resolve_shard_paths(args.in_shards, allow_local_plain=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)

    global_counter = 0
    for sp in in_paths:
        reader = LocalPlainDuplexReader(sp)
        stem = sp.name.replace(".duplex.enc", "").replace(".duplex", "")
        out_path = out_dir / f"{stem}.dpe2.duplex.enc"
        with DirectEncryptedShardWriterV2(
            out_path,
            pubkey_pem=args.pubkey,
            audio_feat_dim=reader.audio_feat_dim,
            mimi_num_codebooks=reader.mimi_num_codebooks,
            expected_pubkey_sha256=pin_fp,
        ) as writer:
            for i in range(len(reader)):
                rec = reader.read_record(i)
                m_rec = morph_single_record(rec, audio_m, mimi_m, vocab_m)
                writer.write_record(m_rec)
                global_counter += 1
        reader.close()
        print(
            f"[pack-local] Morphed & RWKVDPE2-encrypted {sp.name} -> {out_path} "
            f"({global_counter} total records, pubkey_spki={pin_fp[:16]}...)"
        )


def cmd_morph_model_local(args: argparse.Namespace) -> None:
    import torch

    from train_py.crypto.zero_trust_morph import (
        AudioFeatureMorpher,
        RWKV7GaugeAndVocabMorpher,
        generate_or_load_master_morph_secret,
    )
    from train_py.models.rwkv7_fla import RWKV7Backbone
    from train_py.models.thinker_duplex import RWKV7DuplexThinker

    harden_process_memory()
    secret = generate_or_load_master_morph_secret(args.morph_key)
    pin_fp = pubkey_spki_sha256(args.pubkey)
    audio_m = AudioFeatureMorpher(secret)
    gauge_m = RWKV7GaugeAndVocabMorpher(secret)

    role_tag = f"base_model:{args.role}"

    if args.fold_thinker_enc:
        ckpt_tensors, ckpt_meta = load_encrypted_safe_checkpoint(
            args.fold_thinker_enc,
            local_privkey_pem=args.privkey,
            local_passin=args.passin,
        )
        bb = RWKV7Backbone.from_blinkdl_pth(
            args.in_pth,
            peft_mode=str(ckpt_meta.get("peft_mode", "lora")),
            peft_rank=int(ckpt_meta.get("peft_rank", 64)),
            peft_alpha=float(ckpt_meta.get("peft_alpha", 128.0)),
            train_control_tokens_only=True,
            dtype=torch.bfloat16,
            map_location="cpu",
            allow_local_plain_pth=True,
        )
        th = RWKV7DuplexThinker(
            backbone=bb,
            audio_feat_dim=int(ckpt_meta.get("audio_feat_dim", 512)),
            adapter_hidden_dim=int(ckpt_meta.get("adapter_hidden_dim", 2048)),
        )
        th.load_state_dict(ckpt_tensors, strict=False)
        base_sd, _ = th.export_cpp_thinker_dicts()
        morphed_sd, head_bias = gauge_m.morph_blinkdl_state_dict(base_sd)
        morphed_sd["zt.homophonic_head_bias"] = head_bias

        adap_only = {k: v for k, v in th.state_dict().items() if k.startswith("audio_adapter.") or k == "fusion_scalars"}
        morphed_adap = gauge_m.morph_thinker_adapter_state_for_server(
            adap_only, audio_m, d_model=bb.dims.d_model, n_layers=bb.dims.n_layers
        )
        morphed_sd.update({f"zt_init.{k}": v.cpu() for k, v in morphed_adap.items()})
    else:
        base_sd = torch.load(args.in_pth, map_location="cpu", weights_only=True)
        morphed_sd, head_bias = gauge_m.morph_blinkdl_state_dict(base_sd)
        morphed_sd["zt.homophonic_head_bias"] = head_bias

    out_p = Path(args.out_enc)
    save_encrypted_safe_checkpoint(
        tensors=morphed_sd,
        metadata={
            "format": "rwkv7_zt_morphed_base_v3",
            "role": role_tag,
            "zero_trust_morphed": True,
            "srv_vocab_size": gauge_m.vocab.srv_vocab_size,
            "orig_vocab_size": gauge_m.vocab.orig_vocab_size,
        },
        out_enc_path=out_p,
        pubkey_pem=args.pubkey,
        role_tag=role_tag,
        expected_pubkey_sha256=pin_fp,
    )
    print(
        f"[morph-model-local] Wrote RWKVPWE2-encrypted 4-space morphed base model -> {out_p} "
        f"(role={role_tag}, srv_vocab={gauge_m.vocab.srv_vocab_size}, pubkey_spki={pin_fp[:16]}...)"
    )


def fetch_remote_wrapped_headers_via_ssh(
    ssh_target: str,
    ssh_opts: List[str],
    remote_python: str,
    remote_glob: str,
) -> List[Tuple[str, bytes]]:
    """Reads ONLY the public RSA-wrapped header blobs (~512B each) from remote `RWKVDPE2` / `RWKVPWE2` files."""
    probe_code = (
        "import base64, glob, os, struct, sys\n"
        "pats = sys.argv[1].split(',')\n"
        "files = []\n"
        "for p in pats:\n"
        "    p = p.strip()\n"
        "    if not p: continue\n"
        "    if os.path.isdir(p):\n"
        "        for root, _, fns in os.walk(p):\n"
        "            for fn in sorted(fns):\n"
        "                if fn.endswith('.enc'): files.append(os.path.join(root, fn))\n"
        "    else:\n"
        "        files.extend(sorted(glob.glob(p)))\n"
        "blobs = []\n"
        "for fp in files:\n"
        "    fd = os.open(fp, os.O_RDONLY)\n"
        "    try:\n"
        "        m = os.pread(fd, 8, 0)\n"
        "        if m == b'RWKVDPE2':\n"
        "            (wlen,) = struct.unpack('<I', os.pread(fd, 4, 20))\n"
        "            blobs.append('shard:' + base64.b64encode(os.pread(fd, wlen, 64)).decode())\n"
        "        elif m == b'RWKVPWE2':\n"
        "            (wlen,) = struct.unpack('<I', os.pread(fd, 4, 12))\n"
        "            blobs.append('ckpt:' + base64.b64encode(os.pread(fd, wlen, 88)).decode())\n"
        "        elif m in (b'RWKVDPE1', b'RWKVPWE1'):\n"
        "            raise RuntimeError(f'Legacy insecure v1 container rejected in strict mode: {fp}')\n"
        "    finally:\n"
        "        os.close(fd)\n"
        "print(chr(10).join(blobs))\n"
    )
    # Always use root-owned `/usr/bin/python3 -I -S` for header probing so untrusted venv binaries cannot spoof headers
    remote_cmd_str = f"/usr/bin/python3 -I -S -c {shlex.quote(probe_code)} {shlex.quote(remote_glob)}"
    cmd = ["ssh", "-T", *ssh_opts, ssh_target, remote_cmd_str]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, text=True)
    out: List[Tuple[str, bytes]] = []
    for line in proc.stdout.splitlines():
        s = line.strip()
        if ":" in s:
            kind, b64 = s.split(":", 1)
            out.append((kind, base64.b64decode(b64)))
    return out


def cmd_lock_remote_env(args: argparse.Namespace) -> None:
    """Snapshots remote `rwkv` dotfiles (via SFTP shell-bypass) & `.venv` (via `root:root` `/usr/bin/python3 -I -S`)."""
    harden_process_memory()
    snap = snapshot_remote_env(
        ssh_target=args.host,
        remote_python=args.remote_python,
        ssh_port=args.ssh_port,
    )
    out_p = save_remote_env_lock(args.env_lock, snap)
    print(
        f"[lock-remote-env] Locked clean remote environment baseline -> {out_p}\n"
        f"  Host: {args.host} | Python: {snap['venv']['exe']['realpath']}\n"
        f"  Python SHA-256: {snap['venv']['exe']['sha256']}\n"
        f"  Watched .venv files: {snap['venv']['file_count']} | Content Merkle: {snap['venv']['content_merkle'][:24]}...",
        file=sys.stderr,
        flush=True,
    )


def _extract_entry_module_and_args(
    explicit_module: str,
    remainder: List[str],
) -> Tuple[str, List[str]]:
    fwd = list(remainder)
    if fwd and fwd[0] == "--":
        fwd = fwd[1:]
    if explicit_module:
        return explicit_module, fwd
    # Parse legacy `-- python -m train_py.<mod> <args...>` into Zero-Argv RAM config automatically!
    if "-m" in fwd:
        m_idx = fwd.index("-m")
        if m_idx + 1 >= len(fwd):
            raise ValueError("Expected module name after '-m'")
        return fwd[m_idx + 1], fwd[m_idx + 2 :]
    raise ValueError("Pass `--entry-module train_py.run_4stage_curriculum_vault -- <args>` (or `-- python -m <mod> ...`)")


def cmd_run_ssh_oracle(args: argparse.Namespace) -> None:
    """Zero-Code-On-Server Sealed-`memfd` Zygote + SFTP/`st_ctime_ns` Sandwich Attestation SSH Launcher."""
    harden_process_memory()
    lock_p = Path(args.env_lock).expanduser()
    if not lock_p.is_file():
        raise FileNotFoundError(
            f"Missing remote environment lockfile {lock_p}!\n"
            f"First run: python3 -m train_py.crypto.pack_local_zerotrust lock-remote-env "
            f"--host {args.host} --remote-python {args.remote_python}"
        )
    locked_snap = json.loads(lock_p.read_text(encoding="utf-8"))

    # 1. Pre-Zygote SFTP Shell-Bypass + `/usr/bin/python3 -I -S` Verification (t = 0, BEFORE any shell/code!)
    pre_snap = snapshot_remote_env(
        ssh_target=args.host,
        remote_python=args.remote_python,
        ssh_port=args.ssh_port,
    )
    verify_snapshot_against_lock(pre_snap, locked_snap, require_exact_ctime_ino=False)
    print(
        f"[Attestation 1/2 PASS] SFTP shell-bypass dotfiles & .venv ({pre_snap['venv']['file_count']} files) match lockfile!",
        file=sys.stderr,
        flush=True,
    )

    ssh_opts = ["-o", "BatchMode=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=8"]
    if args.ssh_port:
        ssh_opts.extend(["-p", str(args.ssh_port)])

    entry_mod, entry_args = _extract_entry_module_and_args(args.entry_module, list(args.remote_cmd))
    challenge_nonce = secrets.token_bytes(32)

    def _post_zygote_sandwich_check() -> None:
        post_snap = snapshot_remote_env(
            ssh_target=args.host,
            remote_python=args.remote_python,
            ssh_port=args.ssh_port,
        )
        verify_snapshot_against_lock(
            post_snap,
            locked_snap,
            require_exact_ctime_ino=True,
            prev_pre_zygote=pre_snap,
        )
        print(
            "[Attestation 2/2 PASS] Post-Zygote st_ctime_ns sandwich check verified (0 TOCTOU changes)! Unlocking KeyOracle!",
            file=sys.stderr,
            flush=True,
        )

    oracle = LocalKeyOracle(
        args.privkey,
        passin=args.passin,
        require_zygote_attestation=True,
        expected_challenge_nonce=challenge_nonce,
        post_zygote_verify_cb=_post_zygote_sandwich_check,
    )
    try:
        wrapped = fetch_remote_wrapped_headers_via_ssh(
            ssh_target=args.host,
            ssh_opts=ssh_opts,
            remote_python=args.remote_python,
            remote_glob=args.remote_enc_paths,
        )
        n_shards, n_ckpts = oracle.preload_wrapped_blobs(wrapped)
        runtime_zip = build_server_runtime_zip_bytes()
        cfg_bytes = json.dumps(
            {
                "entry_module": entry_mod,
                "entry_args": entry_args,
                "nproc": args.nproc,
                "challenge_nonce": challenge_nonce.hex(),
            }
        ).encode("utf-8")

        print(
            f"[LocalKeyOracle] Prepared {len(runtime_zip) / 1024:.1f} KiB sealed-memfd code bundle (0 files on server disk!)\n"
            f"  Pre-loaded {n_shards} RWKVDPE2 shard(s) + {n_ckpts} RWKVPWE2 model/ckpt(s) (LOCKED until Zygote attests)\n"
            f"  Pinned Public-Key SPKI SHA-256: {oracle.pubkey_spki_sha256}",
            file=sys.stderr,
            flush=True,
        )

        # Remote cmdline in `ps aux` shows ZERO project paths, ZERO shard paths, ZERO stage arguments!
        remote_boot_cmd = f"{shlex.quote(args.remote_python)} -I -S -c {shlex.quote(SEALED_ZYGOTE_REMOTE_PY_SNIPPET)}"
        ssh_cmd = ["ssh", "-T", *ssh_opts, args.host, remote_boot_cmd]
        proc = subprocess.Popen(
            ssh_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            bufsize=0,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            boot_hdr = struct.pack("<4sII", ZYGOTE_STREAM_MAGIC, len(runtime_zip), len(cfg_bytes))
            proc.stdin.write(boot_hdr + runtime_zip + cfg_bytes)
            proc.stdin.flush()
            oracle.serve_pipe_forever(in_fd=proc.stdout.fileno(), out_fd=proc.stdin.fileno())
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            rc = proc.wait()
        if rc != 0:
            sys.exit(rc)
    finally:
        oracle.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict Zero-Trust Morpher & Local Ephemeral Key Oracle")
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_pack = sub.add_parser("pack-local", help="Locally morph & RWKVDPE2-encrypt shards before server upload")
    p_pack.add_argument("--morph-key", default="~/.duplex_keys/zero_trust_morph.key")
    p_pack.add_argument("--pubkey", default="~/.duplex_keys/public.pem")
    p_pack.add_argument("--in-shards", required=True)
    p_pack.add_argument("--out-dir", required=True)
    p_pack.set_defaults(func=cmd_pack_local)

    p_mm = sub.add_parser("morph-model-local", help="Locally morph RWKV-7 base .pth & encrypt to RWKVPWE2 .pth.enc")
    p_mm.add_argument("--role", choices=["thinker", "talker"], required=True)
    p_mm.add_argument("--morph-key", default="~/.duplex_keys/zero_trust_morph.key")
    p_mm.add_argument("--pubkey", default="~/.duplex_keys/public.pem")
    p_mm.add_argument("--privkey", default="~/.duplex_keys/private.pem")
    p_mm.add_argument("--passin", default="")
    p_mm.add_argument("--in-pth", required=True)
    p_mm.add_argument("--fold-thinker-enc", default="", help="Optional local RWKVPWE2 .pth.enc to fold before morphing")
    p_mm.add_argument("--out-enc", required=True, help="Output encrypted RWKVPWE2 .pth.enc for untrusted server")
    p_mm.set_defaults(func=cmd_morph_model_local)

    p_lck = sub.add_parser("lock-remote-env", help="Pin SFTP dotfiles + root-verified .venv SHA-256 baseline locally")
    p_lck.add_argument("--host", required=True, help="e.g. rwkv-125")
    p_lck.add_argument("--ssh-port", type=int, default=0)
    p_lck.add_argument("--remote-python", default="/home/rwkv/.venv-vc/bin/python")
    p_lck.add_argument("--env-lock", default="~/.duplex_keys/remote_env_lock.json")
    p_lck.set_defaults(func=cmd_lock_remote_env)

    p_ora = sub.add_parser("run-ssh-oracle", help="Zero-code-on-server sealed-memfd Zygote + sandwich ctime attestation")
    p_ora.add_argument("--host", required=True, help="e.g. rwkv-125")
    p_ora.add_argument("--ssh-port", type=int, default=0)
    p_ora.add_argument("--privkey", default="~/.duplex_keys/private.pem")
    p_ora.add_argument("--passin", default="")
    p_ora.add_argument("--env-lock", default="~/.duplex_keys/remote_env_lock.json")
    p_ora.add_argument("--remote-python", default="/home/rwkv/.venv-vc/bin/python")
    p_ora.add_argument("--remote-enc-paths", required=True, help="Comma-separated remote RWKVDPE2/RWKVPWE2 dirs")
    p_ora.add_argument("--entry-module", default="", help="e.g. train_py.run_4stage_curriculum_vault")
    p_ora.add_argument("--nproc", type=int, default=4)
    p_ora.add_argument("remote_cmd", nargs=argparse.REMAINDER)
    p_ora.set_defaults(func=cmd_run_ssh_oracle)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
