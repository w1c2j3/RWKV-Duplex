#!/usr/bin/env python3
"""
RWKV-SpeechChat Zero-Plaintext Cryptographic Vault & Remote Trainer Launcher.

Uses RSA-4096-OAEP-SHA256 (envelope) + hardware-accelerated AES-256-GCM (OpenSSL libcrypto)
so that:
  - Your private key NEVER leaves your local machine.
  - Remote server (e.g. rwkv-125) ONLY stores `.duplex.enc` (RWKVDPE1) and `.pth.enc` (RWKVPWE1).
  - During training, DEKs are unwrapped locally and piped once over SSH stdin (`--key-fd 0`)
    directly into locked RAM (`mlock` + `PR_SET_DUMPABLE=0`). Zero plaintext ever touches SSD.

Zero external pip dependencies (uses Python stdlib + system OpenSSL libcrypto).
"""

import argparse
import ctypes
import ctypes.util
import hashlib
import os
import shlex
import struct
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

PLAIN_SHARD_MAGIC = b"RWKVDPX1"
ENC_SHARD_MAGIC = b"RWKVDPE1"
ENC_CKPT_MAGIC = b"RWKVPWE1"
KEYRING_MAGIC = b"DKR1"

EVP_CTRL_GCM_SET_IVLEN = 0x9
EVP_CTRL_GCM_GET_TAG = 0x10
EVP_CTRL_GCM_SET_TAG = 0x11


def _load_libcrypto() -> ctypes.CDLL:
    for name in ("libcrypto.so.3", "libcrypto.so.1.1", ctypes.util.find_library("crypto")):
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            lib.EVP_CIPHER_CTX_new.restype = ctypes.c_void_p
            lib.EVP_CIPHER_CTX_free.argtypes = [ctypes.c_void_p]
            lib.EVP_aes_256_gcm.restype = ctypes.c_void_p
            lib.EVP_EncryptInit_ex.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p
            ]
            lib.EVP_DecryptInit_ex.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p
            ]
            lib.EVP_CIPHER_CTX_ctrl.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
            ]
            lib.EVP_EncryptUpdate.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int
            ]
            lib.EVP_EncryptFinal_ex.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
            ]
            lib.EVP_DecryptUpdate.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int
            ]
            lib.EVP_DecryptFinal_ex.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)
            ]
            return lib
        except OSError:
            continue
    raise RuntimeError("Could not load OpenSSL libcrypto shared library")


LIBCRYPTO = _load_libcrypto()


def aes256_gcm_encrypt(key: bytes, nonce: bytes, aad: bytes, plaintext: bytes) -> Tuple[bytes, bytes]:
    assert len(key) == 32 and len(nonce) == 12
    ctx = LIBCRYPTO.EVP_CIPHER_CTX_new()
    if not ctx:
        raise RuntimeError("EVP_CIPHER_CTX_new failed")
    try:
        cipher = LIBCRYPTO.EVP_aes_256_gcm()
        if LIBCRYPTO.EVP_EncryptInit_ex(ctx, cipher, None, None, None) != 1:
            raise RuntimeError("EVP_EncryptInit_ex(cipher) failed")
        if LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, None) != 1:
            raise RuntimeError("SET_IVLEN failed")
        if LIBCRYPTO.EVP_EncryptInit_ex(ctx, None, None, key, nonce) != 1:
            raise RuntimeError("EVP_EncryptInit_ex(key/nonce) failed")
        out_len = ctypes.c_int(0)
        if aad:
            aad_buf = ctypes.create_string_buffer(aad, len(aad))
            if LIBCRYPTO.EVP_EncryptUpdate(ctx, None, ctypes.byref(out_len), aad_buf, len(aad)) != 1:
                raise RuntimeError("AAD encrypt failed")

        out_buf = ctypes.create_string_buffer(len(plaintext) + 16)
        in_buf = ctypes.create_string_buffer(plaintext, len(plaintext)) if plaintext else None
        total = 0
        chunk = 16 * 1024 * 1024
        mv_in = memoryview(plaintext)
        while total < len(plaintext):
            n = min(chunk, len(plaintext) - total)
            sub_in = ctypes.create_string_buffer(bytes(mv_in[total : total + n]), n)
            dst_ptr = ctypes.c_void_p(ctypes.addressof(out_buf) + total)
            c_out = ctypes.c_int(0)
            if LIBCRYPTO.EVP_EncryptUpdate(ctx, dst_ptr, ctypes.byref(c_out), sub_in, n) != 1:
                raise RuntimeError("EVP_EncryptUpdate failed")
            total += c_out.value

        fin_len = ctypes.c_int(0)
        dst_ptr = ctypes.c_void_p(ctypes.addressof(out_buf) + total)
        if LIBCRYPTO.EVP_EncryptFinal_ex(ctx, dst_ptr, ctypes.byref(fin_len)) != 1:
            raise RuntimeError("EVP_EncryptFinal_ex failed")
        total += fin_len.value

        tag_buf = ctypes.create_string_buffer(16)
        if LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, tag_buf) != 1:
            raise RuntimeError("GET_TAG failed")
        return out_buf.raw[:total], tag_buf.raw[:16]
    finally:
        LIBCRYPTO.EVP_CIPHER_CTX_free(ctx)


def aes256_gcm_decrypt(key: bytes, nonce: bytes, aad: bytes, ciphertext: bytes, tag: bytes) -> bytes:
    assert len(key) == 32 and len(nonce) == 12 and len(tag) == 16
    ctx = LIBCRYPTO.EVP_CIPHER_CTX_new()
    if not ctx:
        raise RuntimeError("EVP_CIPHER_CTX_new failed")
    try:
        cipher = LIBCRYPTO.EVP_aes_256_gcm()
        if LIBCRYPTO.EVP_DecryptInit_ex(ctx, cipher, None, None, None) != 1:
            raise RuntimeError("EVP_DecryptInit_ex(cipher) failed")
        if LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_IVLEN, 12, None) != 1:
            raise RuntimeError("SET_IVLEN failed")
        if LIBCRYPTO.EVP_DecryptInit_ex(ctx, None, None, key, nonce) != 1:
            raise RuntimeError("EVP_DecryptInit_ex(key/nonce) failed")
        out_len = ctypes.c_int(0)
        if aad:
            aad_buf = ctypes.create_string_buffer(aad, len(aad))
            if LIBCRYPTO.EVP_DecryptUpdate(ctx, None, ctypes.byref(out_len), aad_buf, len(aad)) != 1:
                raise RuntimeError("AAD decrypt failed")

        out_buf = ctypes.create_string_buffer(len(ciphertext) + 16)
        total = 0
        chunk = 16 * 1024 * 1024
        mv_in = memoryview(ciphertext)
        while total < len(ciphertext):
            n = min(chunk, len(ciphertext) - total)
            sub_in = ctypes.create_string_buffer(bytes(mv_in[total : total + n]), n)
            dst_ptr = ctypes.c_void_p(ctypes.addressof(out_buf) + total)
            c_out = ctypes.c_int(0)
            if LIBCRYPTO.EVP_DecryptUpdate(ctx, dst_ptr, ctypes.byref(c_out), sub_in, n) != 1:
                raise RuntimeError("EVP_DecryptUpdate failed")
            total += c_out.value

        tag_buf = ctypes.create_string_buffer(tag, 16)
        if LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_SET_TAG, 16, tag_buf) != 1:
            raise RuntimeError("SET_TAG failed")
        fin_len = ctypes.c_int(0)
        dst_ptr = ctypes.c_void_p(ctypes.addressof(out_buf) + total)
        if LIBCRYPTO.EVP_DecryptFinal_ex(ctx, dst_ptr, ctypes.byref(fin_len)) != 1:
            raise RuntimeError("AES-256-GCM tag verification FAILED (wrong key or tampered data)")
        total += fin_len.value
        return out_buf.raw[:total]
    finally:
        LIBCRYPTO.EVP_CIPHER_CTX_free(ctx)


def derive_sample_nonce(base_nonce: bytes, index: int) -> bytes:
    arr = bytearray(base_nonce)
    idx_bytes = struct.pack("<Q", index)
    for i in range(8):
        arr[4 + i] ^= idx_bytes[i]
    return bytes(arr)


def rsa_wrap_dek(pubkey_pem: Path, dek: bytes) -> bytes:
    proc = subprocess.run(
        [
            "openssl", "pkeyutl", "-encrypt",
            "-pubin", "-inkey", str(pubkey_pem),
            "-pkeyopt", "rsa_padding_mode:oaep",
            "-pkeyopt", "rsa_oaep_md:sha256",
            "-pkeyopt", "rsa_mgf1_md:sha256",
        ],
        input=dek,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    return proc.stdout


def resolve_passin(privkey_pem: Path, explicit_passin: str) -> str:
    if explicit_passin:
        return explicit_passin
    auto_pass = privkey_pem.parent / ".passphrase"
    if auto_pass.exists():
        return f"file:{auto_pass}"
    return ""


def rsa_unwrap_dek(privkey_pem: Path, wrapped_dek: bytes, passin: str = "") -> bytes:
    cmd = [
        "openssl", "pkeyutl", "-decrypt",
        "-inkey", str(privkey_pem),
        "-pkeyopt", "rsa_padding_mode:oaep",
        "-pkeyopt", "rsa_oaep_md:sha256",
        "-pkeyopt", "rsa_mgf1_md:sha256",
    ]
    eff_passin = resolve_passin(privkey_pem, passin)
    if eff_passin:
        cmd += ["-passin", eff_passin]
    proc = subprocess.run(cmd, input=wrapped_dek, stdout=subprocess.PIPE, check=True)
    if len(proc.stdout) != 32:
        raise RuntimeError(f"Unwrapped DEK length mismatch: {len(proc.stdout)} != 32")
    return proc.stdout


def cmd_keygen(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(out_dir, 0o700)
    priv = out_dir / "private.pem"
    pub = out_dir / "public.pem"
    if priv.exists() and not args.force:
        raise FileExistsError(f"{priv} already exists (pass --force to overwrite)")

    gen_cmd = [
        "openssl", "genpkey", "-algorithm", "RSA",
        "-pkeyopt", "rsa_keygen_bits:4096",
        "-out", str(priv),
    ]
    if not args.no_passphrase:
        gen_cmd.insert(2, "-aes-256-cbc")
        if args.passout:
            gen_cmd += ["-pass", args.passout]
    subprocess.run(gen_cmd, check=True)
    os.chmod(priv, 0o600)

    pub_cmd = ["openssl", "pkey", "-in", str(priv), "-pubout", "-out", str(pub)]
    if not args.no_passphrase and args.passout:
        pub_cmd += ["-passin", args.passout]
    subprocess.run(pub_cmd, check=True)
    os.chmod(pub, 0o644)
    print(f"[duplex_vault] Generated RSA-4096 keypair:")
    print(f"  Private key (KEEP LOCAL ONLY, chmod 600): {priv}")
    print(f"  Public key  (safe to copy to servers):    {pub}")


def cmd_encrypt_shard(args: argparse.Namespace) -> None:
    src = Path(args.inp)
    dst = Path(args.out)
    pubkey = Path(args.pubkey)

    with open(src, "rb") as f:
        hdr = f.read(40)
        magic, version, feat_dim, num_cb, _, num_samples, index_offset = struct.unpack("<8sIIIIQQ", hdr)
        if magic != PLAIN_SHARD_MAGIC or version != 1:
            raise ValueError(f"Not a valid RWKVDPX1 shard: {src}")
        f.seek(index_offset)
        offsets = list(struct.unpack(f"<{num_samples}Q", f.read(num_samples * 8)))

        dek = os.urandom(32)
        base_nonce = os.urandom(12)
        wrapped_dek = rsa_wrap_dek(pubkey, dek)

        dst.parent.mkdir(parents=True, exist_ok=True)
        enc_offsets: List[int] = []
        enc_lens: List[int] = []

        with open(dst, "wb") as out:
            # Placeholder 64-byte EncShardHeader + wrapped_dek
            out.write(b"\x00" * 64)
            out.write(wrapped_dek)

            for i in range(num_samples):
                rec_start = offsets[i]
                rec_end = offsets[i + 1] if (i + 1 < num_samples) else index_offset
                f.seek(rec_start)
                plain_rec = f.read(rec_end - rec_start)

                nonce = derive_sample_nonce(base_nonce, i)
                aad = ENC_SHARD_MAGIC + struct.pack("<Q", i)
                cipher_rec, tag = aes256_gcm_encrypt(dek, nonce, aad, plain_rec)

                enc_offsets.append(out.tell())
                enc_lens.append(len(cipher_rec))
                out.write(cipher_rec)
                out.write(tag)

            enc_index_offset = out.tell()
            out.write(struct.pack(f"<{num_samples}Q", *enc_offsets))
            out.write(struct.pack(f"<{num_samples}I", *enc_lens))

            out.seek(0)
            enc_hdr = struct.pack(
                "<8sIIIIQQ12s12s",
                ENC_SHARD_MAGIC,
                1,
                feat_dim,
                num_cb,
                len(wrapped_dek),
                num_samples,
                enc_index_offset,
                base_nonce,
                b"\x00" * 12,
            )
            assert len(enc_hdr) == 64
            out.write(enc_hdr)

    print(
        f"[duplex_vault] Encrypted shard -> {dst} "
        f"(samples={num_samples}, size={dst.stat().st_size / (1024*1024):.2f} MiB, AES-256-GCM + RSA-4096-OAEP)"
    )


def cmd_decrypt_ckpt(args: argparse.Namespace) -> None:
    src = Path(args.inp)
    dst = Path(args.out)
    privkey = Path(args.privkey)

    with open(src, "rb") as f:
        hdr = f.read(40)
        magic, version, wrapped_len, plain_size, nonce, _ = struct.unpack("<8sIIQ12sI", hdr)
        if magic != ENC_CKPT_MAGIC or version != 1:
            raise ValueError(f"Not a valid RWKVPWE1 encrypted checkpoint: {src}")
        wrapped_dek = f.read(wrapped_len)
        cipher = f.read(plain_size)
        tag = f.read(16)
        if len(cipher) != plain_size or len(tag) != 16:
            raise ValueError(f"Truncated encrypted checkpoint: {src}")

    dek = rsa_unwrap_dek(privkey, wrapped_dek, passin=args.passin or "")
    aad = ENC_CKPT_MAGIC + struct.pack("<Q", plain_size)
    plain = aes256_gcm_decrypt(dek, nonce, aad, cipher, tag)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(plain)
    print(f"[duplex_vault] Decrypted & verified checkpoint -> {dst} ({len(plain) / (1024*1024):.2f} MiB)")


def read_local_wrapped_dek(enc_path: Path) -> bytes:
    with open(enc_path, "rb") as f:
        magic = f.read(8)
        f.seek(0)
        if magic == ENC_SHARD_MAGIC:
            hdr = f.read(64)
            _, version, _, _, wrapped_len, _, _, _, _ = struct.unpack("<8sIIIIQQ12s12s", hdr)
            if version != 1:
                raise ValueError(f"Unsupported RWKVDPE1 version in {enc_path}")
            return f.read(wrapped_len)
        if magic == ENC_CKPT_MAGIC:
            hdr = f.read(40)
            _, version, wrapped_len, _, _, _ = struct.unpack("<8sIIQ12sI", hdr)
            if version != 1:
                raise ValueError(f"Unsupported RWKVPWE1 version in {enc_path}")
            return f.read(wrapped_len)
        raise ValueError(f"Not a RWKVDPE1 shard or RWKVPWE1 checkpoint: {enc_path}")


def fetch_remote_wrapped_deks(host: str, remote_files: List[str]) -> List[bytes]:
    py_snippet = (
        "import sys, struct, base64, json; out=[];\n"
        "for p in sys.argv[1:]:\n"
        "  with open(p,'rb') as f:\n"
        "    m=f.read(8); f.seek(0)\n"
        "    if m==b'RWKVDPE1':\n"
        "      h=f.read(64); _,v,_,_,wl,_,_,_,_=struct.unpack('<8sIIIIQQ12s12s',h)\n"
        "      assert v==1, p; out.append(base64.b64encode(f.read(wl)).decode())\n"
        "    elif m==b'RWKVPWE1':\n"
        "      h=f.read(40); _,v,wl,_,_,_=struct.unpack('<8sIIQ12sI',h)\n"
        "      assert v==1, p; out.append(base64.b64encode(f.read(wl)).decode())\n"
        "    else:\n"
        "      raise AssertionError('Unknown magic in ' + p)\n"
        "print(json.dumps(out))"
    )
    remote_cmd = "python3 -c " + shlex.quote(py_snippet) + " " + " ".join(shlex.quote(p) for p in remote_files)
    proc = subprocess.run(["ssh", host, remote_cmd], stdout=subprocess.PIPE, check=True)
    import base64
    import json
    return [base64.b64decode(x) for x in json.loads(proc.stdout.decode())]


def build_keyring_blob(privkey: Path, wrapped_deks: List[bytes], passin: str = "") -> bytes:
    seen = set()
    entries = []
    for wd in wrapped_deks:
        h = hashlib.sha256(wd).digest()
        if h in seen:
            continue
        seen.add(h)
        dek = rsa_unwrap_dek(privkey, wd, passin=passin)
        entries.append(h + dek)
    return KEYRING_MAGIC + struct.pack("<I", len(entries)) + b"".join(entries)


def cmd_run_local(args: argparse.Namespace) -> None:
    shards = [Path(s.strip()) for s in args.shards.split(",") if s.strip()]
    wrapped = [read_local_wrapped_dek(p) for p in shards]
    blob = build_keyring_blob(Path(args.privkey), wrapped, passin=args.passin or "")
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("Missing command after --")
    proc = subprocess.run(cmd, input=blob)
    sys.exit(proc.returncode)


def cmd_upload_encrypted(args: argparse.Namespace) -> None:
    local_dir = Path(args.local_dir)
    enc_dir = Path(args.enc_dir)
    pubkey = Path(args.pubkey)
    enc_dir.mkdir(parents=True, exist_ok=True)

    plain_shards = sorted(local_dir.glob("*.duplex"))
    if not plain_shards:
        raise FileNotFoundError(f"No .duplex shards found under {local_dir}")

    for src in plain_shards:
        dst = enc_dir / (src.name + ".enc")
        if dst.exists() and dst.stat().st_size > 64 and not args.force:
            print(f"[duplex_vault] Skip existing {dst.name}")
            continue
        ns = argparse.Namespace(inp=str(src), out=str(dst), pubkey=str(pubkey))
        cmd_encrypt_shard(ns)

    remote_dir = args.remote_dir.rstrip("/")
    subprocess.run(
        ["ssh", args.host, f"umask 077 && mkdir -p {shlex.quote(remote_dir)} && chmod 700 {shlex.quote(remote_dir)}"],
        check=True,
    )
    # Upload ONLY .duplex.enc ciphertexts + public.pem (NEVER private.pem or plaintext .duplex!)
    files_to_sync = [str(p) for p in sorted(enc_dir.glob("*.duplex.enc"))] + [str(pubkey)]
    rsync_cmd = ["rsync", "-avP", "--chmod=F600", *files_to_sync, f"{args.host}:{remote_dir}/"]
    print("[duplex_vault] Uploading encrypted shards + public.pem to", f"{args.host}:{remote_dir}/")
    subprocess.run(rsync_cmd, check=True)
    print(f"[duplex_vault] Upload complete! Remote {args.host}:{remote_dir}/ contains ONLY ciphertexts + public.pem.")


def ensure_encrypted_shard(src: Path, enc_dir: Path, pubkey: Path, force: bool = False) -> Path:
    if src.name.endswith(".enc"):
        return src
    enc_dir.mkdir(parents=True, exist_ok=True)
    dst = enc_dir / (src.name + ".enc")
    if dst.exists() and dst.stat().st_size > 64 and not force:
        return dst
    cmd_encrypt_shard(argparse.Namespace(inp=str(src), out=str(dst), pubkey=str(pubkey)))
    return dst


def cmd_train_shm_remote(args: argparse.Namespace) -> None:
    """
    Zero-SSD rolling encrypted training orchestrator on a remote GPU server:
      1. Encrypts local .duplex shards -> .duplex.enc locally using public.pem.
      2. Stages ONLY current wave's .duplex.enc + public.pem in remote /dev/shm (RAM tmpfs, chmod 700).
      3. Unwraps DEKs locally with private.pem and pipes DKR1 over SSH stdin (--key-fd 0).
      4. Pulls encrypted checkpoint .pth.enc back to local disk and wipes remote /dev/shm on exit.
    """
    import secrets

    key_dir = Path(args.key_dir).expanduser()
    privkey = Path(args.privkey).expanduser() if args.privkey else (key_dir / "private.pem")
    pubkey = Path(args.pubkey).expanduser() if args.pubkey else (key_dir / "public.pem")
    enc_dir = Path(args.enc_cache_dir).expanduser()
    local_out_enc = Path(args.local_out_ckpt_enc).expanduser()
    local_out_enc.parent.mkdir(parents=True, exist_ok=True)

    train_inputs = [Path(s.strip()).expanduser() for s in args.train_shards.split(",") if s.strip()]
    if not train_inputs:
        raise ValueError("--train-shards must not be empty")
    train_enc = [ensure_encrypted_shard(p, enc_dir, pubkey) for p in train_inputs]

    eval_enc = None
    if args.eval_shard:
        eval_enc = ensure_encrypted_shard(Path(args.eval_shard).expanduser(), enc_dir, pubkey)

    max_bytes = int(float(args.max_shm_gb) * (1024 ** 3))
    eval_bytes = eval_enc.stat().st_size if eval_enc else 0
    waves: List[List[Path]] = []
    cur_wave: List[Path] = []
    cur_bytes = eval_bytes
    for p in train_enc:
        sz = p.stat().st_size
        if cur_wave and (cur_bytes + sz > max_bytes):
            waves.append(cur_wave)
            cur_wave = [p]
            cur_bytes = eval_bytes + sz
        else:
            cur_wave.append(p)
            cur_bytes += sz
    if cur_wave:
        waves.append(cur_wave)

    extra_args = list(args.extra_args)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    shm_dir = f"/dev/shm/.dpx_{secrets.token_hex(8)}"
    print(
        f"[duplex_vault] Zero-SSD /dev/shm training on {args.host}: "
        f"{len(train_enc)} shard(s) split into {len(waves)} wave(s) (cap={args.max_shm_gb} GiB)",
        flush=True,
    )

    try:
        subprocess.run(
            ["ssh", args.host, f"umask 077 && mkdir -p {shlex.quote(shm_dir)} && chmod 700 {shlex.quote(shm_dir)}"],
            check=True,
        )
        # Upload public.pem + optional eval shard once into /dev/shm
        base_files = [str(pubkey)]
        if eval_enc is not None:
            base_files.append(str(eval_enc))
        subprocess.run(
            ["rsync", "-a", "--chmod=F600", *base_files, f"{args.host}:{shm_dir}/"],
            check=True,
        )
        remote_pub = f"{shm_dir}/{pubkey.name}"
        remote_eval = f"{shm_dir}/{eval_enc.name}" if eval_enc is not None else ""
        remote_out_ckpt = f"{shm_dir}/out_ckpt.pth.enc"

        for wi, wave in enumerate(waves, 1):
            print(f"[duplex_vault] === Wave {wi}/{len(waves)}: syncing {len(wave)} encrypted shard(s) to {shm_dir} ===", flush=True)
            subprocess.run(
                ["rsync", "-aP", "--chmod=F600", *[str(p) for p in wave], f"{args.host}:{shm_dir}/"],
                check=True,
            )
            remote_wave_paths = [f"{shm_dir}/{p.name}" for p in wave]
            wrapped_deks = [read_local_wrapped_dek(p) for p in wave]
            if eval_enc is not None:
                wrapped_deks.append(read_local_wrapped_dek(eval_enc))
            key_blob = build_keyring_blob(privkey, wrapped_deks, passin=args.passin or "")

            remote_cmd = [
                args.remote_bin,
                "--shard", ",".join(remote_wave_paths),
                "--key-fd", "0",
                "--encrypt-out-pubkey", remote_pub,
                "--out-ckpt", remote_out_ckpt,
            ]
            if remote_eval:
                remote_cmd += ["--eval-shard", remote_eval]
            remote_cmd += extra_args
            remote_cmd_str = " ".join(shlex.quote(c) for c in remote_cmd)

            print(f"[duplex_vault] Wave {wi}: piping {len(wrapped_deks)} unwrapped DEK(s) via SSH stdin...", flush=True)
            subprocess.run(["ssh", args.host, remote_cmd_str], input=key_blob, check=True)

            # Pull encrypted checkpoint back locally and remove remote wave shards from /dev/shm
            wave_local_ckpt = local_out_enc if len(waves) == 1 else local_out_enc.with_name(
                f"{local_out_enc.stem}_w{wi}{local_out_enc.suffix}"
            )
            subprocess.run(
                ["rsync", "-aP", f"{args.host}:{remote_out_ckpt}", str(wave_local_ckpt)],
                check=True,
            )
            print(f"[duplex_vault] Pulled encrypted checkpoint -> {wave_local_ckpt}", flush=True)

            rm_list = " ".join(shlex.quote(p) for p in remote_wave_paths + [remote_out_ckpt])
            subprocess.run(["ssh", args.host, f"rm -f {rm_list}"], check=True)

        if args.decrypt_final_to and local_out_enc.exists():
            cmd_decrypt_ckpt(argparse.Namespace(
                inp=str(local_out_enc),
                out=str(Path(args.decrypt_final_to).expanduser()),
                privkey=str(privkey),
                passin=args.passin or "",
            ))
    finally:
        print(f"[duplex_vault] Cleaning up remote RAM staging {args.host}:{shm_dir}...", flush=True)
        subprocess.run(["ssh", args.host, f"rm -rf {shlex.quote(shm_dir)}"], check=False)


def cmd_run_remote(args: argparse.Namespace) -> None:
    remote_shards = [s.strip() for s in args.remote_shards.split(",") if s.strip()]
    wrapped = fetch_remote_wrapped_deks(args.host, remote_shards)
    blob = build_keyring_blob(Path(args.privkey), wrapped, passin=args.passin or "")
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise ValueError("Missing remote command after --")
    remote_cmd_str = " ".join(shlex.quote(c) for c in cmd)
    print(f"[duplex_vault] Piping {len(wrapped)} unwrapped key(s) into {args.host} via SSH stdin (zero disk)...", flush=True)
    proc = subprocess.run(["ssh", args.host, remote_cmd_str], input=blob)
    sys.exit(proc.returncode)


def main() -> None:
    p = argparse.ArgumentParser(description="RWKV-SpeechChat Zero-Plaintext Cryptographic Vault")
    sub = p.add_subparsers(dest="subcmd", required=True)

    p_kg = sub.add_parser("keygen", help="Generate local RSA-4096 keypair")
    p_kg.add_argument("--out-dir", default="~/.duplex_keys")
    p_kg.add_argument("--no-passphrase", action="store_true")
    p_kg.add_argument("--passout", default="")
    p_kg.add_argument("--force", action="store_true")
    p_kg.set_defaults(func=cmd_keygen)

    p_es = sub.add_parser("encrypt-shard", help="Encrypt .duplex shard -> .duplex.enc (RWKVDPE1)")
    p_es.add_argument("--in", dest="inp", required=True)
    p_es.add_argument("--out", required=True)
    p_es.add_argument("--pubkey", required=True)
    p_es.set_defaults(func=cmd_encrypt_shard)

    p_dc = sub.add_parser("decrypt-ckpt", help="Decrypt .pth.enc (RWKVPWE1) -> .pth locally")
    p_dc.add_argument("--in", dest="inp", required=True)
    p_dc.add_argument("--out", required=True)
    p_dc.add_argument("--privkey", required=True)
    p_dc.add_argument("--passin", default="")
    p_dc.set_defaults(func=cmd_decrypt_ckpt)

    p_rl = sub.add_parser("run-local", help="Unwrap keys locally and pipe DKR1 to local trainer stdin")
    p_rl.add_argument("--privkey", required=True)
    p_rl.add_argument("--shards", required=True, help="Comma-separated encrypted .duplex.enc paths")
    p_rl.add_argument("--passin", default="")
    p_rl.add_argument("cmd", nargs=argparse.REMAINDER)
    p_rl.set_defaults(func=cmd_run_local)

    p_rr = sub.add_parser("run-remote", help="Unwrap remote shard keys locally and pipe DKR1 over SSH stdin")
    p_rr.add_argument("--host", required=True, help="SSH host (e.g. rwkv-125)")
    p_rr.add_argument("--privkey", required=True)
    p_rr.add_argument("--remote-shards", required=True, help="Comma-separated remote .duplex.enc paths")
    p_rr.add_argument("--passin", default="")
    p_rr.add_argument("cmd", nargs=argparse.REMAINDER)
    p_rr.set_defaults(func=cmd_run_remote)

    p_up = sub.add_parser("upload-encrypted", help="Encrypt all local .duplex shards -> .duplex.enc and rsync to server")
    p_up.add_argument("--host", required=True, help="SSH host (e.g. rwkv-125)")
    p_up.add_argument("--local-dir", required=True, help="Local directory containing plaintext .duplex shards")
    p_up.add_argument("--enc-dir", required=True, help="Local staging directory for .duplex.enc ciphertexts")
    p_up.add_argument("--remote-dir", required=True, help="Remote target directory on server (chmod 700)")
    p_up.add_argument("--pubkey", required=True, help="Path to local RSA-4096 public.pem")
    p_up.add_argument("--force", action="store_true", help="Re-encrypt existing .duplex.enc files")
    p_up.set_defaults(func=cmd_upload_encrypted)

    p_shm = sub.add_parser(
        "train-shm-remote",
        help="Zero-SSD rolling /dev/shm encrypted training on remote server + auto-pull .pth.enc + cleanup",
    )
    p_shm.add_argument("--host", required=True, help="SSH host (e.g. rwkv-125)")
    p_shm.add_argument("--key-dir", default="~/.duplex_keys", help="Local dir holding private.pem, public.pem, .passphrase")
    p_shm.add_argument("--privkey", default="")
    p_shm.add_argument("--pubkey", default="")
    p_shm.add_argument("--passin", default="")
    p_shm.add_argument("--train-shards", required=True, help="Comma-separated local .duplex or .duplex.enc paths")
    p_shm.add_argument("--eval-shard", default="", help="Optional local eval .duplex or .duplex.enc path")
    p_shm.add_argument("--enc-cache-dir", default="models/datasets/enc_cache")
    p_shm.add_argument("--max-shm-gb", type=float, default=24.0, help="Max GiB staged in remote /dev/shm per wave")
    p_shm.add_argument("--remote-bin", required=True, help="Remote trainer binary path")
    p_shm.add_argument("--local-out-ckpt-enc", required=True, help="Local path to save pulled encrypted .pth.enc")
    p_shm.add_argument("--decrypt-final-to", default="", help="Optional local path to also decrypt final .pth")
    p_shm.add_argument("extra_args", nargs=argparse.REMAINDER, help="Extra trainer args after --")
    p_shm.set_defaults(func=cmd_train_shm_remote)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
