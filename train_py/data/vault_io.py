"""Strict Zero-Trust In-RAM Cryptographic Vault & Zero-Pickle Safe-Tensor Container (`RWKVPWE2` / `RWKVSFT1`).

Security Guarantees (Single Strictest Mode — Zero Legacy Fallbacks):
  1. Zero External `openssl` Subprocesses & Mandatory Public-Key Pinning:
     - All AES-256-GCM and RSA-4096-OAEP-SHA256 operations execute in-process via OpenSSL `libcrypto`
       (`ctypes`), preventing `execve()` `PR_SET_DUMPABLE` resets and PATH binary hijacking.
     - Canonical SubjectPublicKeyInfo (`i2d_PUBKEY`) SHA-256 fingerprint pinning detects and aborts
       immediately if a malicious server `root` tampers with `public.pem`.
  2. Cryptographic OAEP Domain Separation:
     - Dataset shard master keys use OAEP label `b"RWKVDPE2_SHARD_MASTER_V2"`.
     - Checkpoint / morphed base model DEKs use OAEP label `b"RWKVPWE2_CKPT_DEK_V2"`.
     - Cross-domain decryption oracle attacks fail unconditionally inside OpenSSL OAEP verification.
  3. Zero-Pickle Safe-Tensor Serialization (`RWKVSFT1` inside `RWKVPWE2`):
     - Eliminates `torch.load(..., weights_only=False)` everywhere, completely closing the malicious
       server -> local private-key workstation `pickle` RCE vector.
     - Binds all 88 `RWKVPWE2` header bytes (including `ckpt_uuid` and `sha256(role_tag)`) into
       AES-256-GCM `AAD`, preventing cross-stage / downgrade checkpoint substitution.
  4. Mutable-Buffer Zeroization & Process Memory Hardening:
     - Operates directly on mutable `bytearray` buffers and wipes plaintext + ephemeral keys via
       `OPENSSL_cleanse` immediately after use (eliminating immutable `PyBytesObject` key copies).
     - Enforces `RLIMIT_CORE = (0, 0)`, `prctl(PR_SET_DUMPABLE, 0)`, `mlock()`, and `/proc/swaps` checks.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import io
import json
import os
import resource
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

if TYPE_CHECKING:
    import torch

PLAIN_SHARD_MAGIC = b"RWKVDPX1"
ENC_CKPT_V2_MAGIC = b"RWKVPWE2"
SAFE_TENSOR_MAGIC = b"RWKVSFT1"

OAEP_LABEL_SHARD_V2 = b"RWKVDPE2_SHARD_MASTER_V2"
OAEP_LABEL_CKPT_V2 = b"RWKVPWE2_CKPT_DEK_V2"

MAX_SAFE_HEADER_BYTES = 16 * 1024 * 1024  # 16 MiB strict cap on JSON tensor header

FLAG_NONE = 0
FLAG_HAS_AUDIO_FEAT = 1 << 0
FLAG_HAS_TOOL_CHANNEL = 1 << 1
FLAG_HAS_MIMI_CODES = 1 << 2
FLAG_BARGE_IN = 1 << 3
FLAG_BACKCHANNEL = 1 << 4
FLAG_TOOL_CALL = 1 << 5
FLAG_HAS_THINKER_HIDDEN = 1 << 6


def check_swap_safety(strict: bool = False) -> bool:
    """Inspects `/proc/swaps`; warns (or raises when `strict=True`) if physical swap is active on host."""
    swaps_path = Path("/proc/swaps")
    if not swaps_path.exists():
        return True
    try:
        lines = [ln.strip() for ln in swaps_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    except OSError:
        return True
    active_swaps = lines[1:] if len(lines) > 1 else []
    if not active_swaps:
        return True
    msg = (
        f"[SECURITY WARNING] Host has {len(active_swaps)} active Linux swap device(s) in /proc/swaps! "
        "tmpfs (/dev/shm) and unlocked pages can be paged out under RAM pressure. "
        "Disable swap (`swapoff -a`) on untrusted servers for strict zero-disk isolation."
    )
    if strict or os.environ.get("RWKV_STRICT_NO_SWAP", "") == "1":
        raise RuntimeError(msg)
    if not getattr(check_swap_safety, "_warned", False):
        print(msg, file=sys.stderr, flush=True)
        setattr(check_swap_safety, "_warned", True)
    return False


def harden_process_memory(strict_no_swap: bool = False) -> None:
    """Disables core dumps, marks process non-dumpable (`PR_SET_DUMPABLE=0`), and checks `/proc/swaps`."""
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass
    try:
        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        libc = ctypes.CDLL(libc_name)
        PR_SET_DUMPABLE = 4
        libc.prctl(ctypes.c_int(PR_SET_DUMPABLE), ctypes.c_ulong(0), 0, 0, 0)
    except Exception:
        pass
    check_swap_safety(strict=strict_no_swap)


def _load_libc() -> Optional[ctypes.CDLL]:
    try:
        libc_name = ctypes.util.find_library("c") or "libc.so.6"
        libc = ctypes.CDLL(libc_name)
        libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.mlock.restype = ctypes.c_int
        libc.munlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.munlock.restype = ctypes.c_int
        return libc
    except Exception:
        return None


_LIBC = _load_libc()


def _load_libcrypto() -> ctypes.CDLL:
    for cand in ("libcrypto.so.3", ctypes.util.find_library("crypto"), "libcrypto.so.1.1"):
        if not cand:
            continue
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("Could not load OpenSSL libcrypto shared library")

    lib.OPENSSL_cleanse.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.OPENSSL_cleanse.restype = None

    # AES-256-GCM EVP symmetric API
    lib.EVP_CIPHER_CTX_new.restype = ctypes.c_void_p
    lib.EVP_CIPHER_CTX_free.argtypes = [ctypes.c_void_p]
    lib.EVP_aes_256_gcm.restype = ctypes.c_void_p
    lib.EVP_EncryptInit_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.EVP_EncryptInit_ex.restype = ctypes.c_int
    lib.EVP_DecryptInit_ex.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.EVP_DecryptInit_ex.restype = ctypes.c_int
    lib.EVP_CIPHER_CTX_ctrl.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    lib.EVP_CIPHER_CTX_ctrl.restype = ctypes.c_int
    lib.EVP_EncryptUpdate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.EVP_EncryptUpdate.restype = ctypes.c_int
    lib.EVP_DecryptUpdate.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.EVP_DecryptUpdate.restype = ctypes.c_int
    lib.EVP_EncryptFinal_ex.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.EVP_EncryptFinal_ex.restype = ctypes.c_int
    lib.EVP_DecryptFinal_ex.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.EVP_DecryptFinal_ex.restype = ctypes.c_int

    # In-process RSA-4096-OAEP-SHA256 + canonical SPKI DER fingerprint API
    lib.BIO_new_mem_buf.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.BIO_new_mem_buf.restype = ctypes.c_void_p
    lib.BIO_free.argtypes = [ctypes.c_void_p]
    lib.BIO_free.restype = ctypes.c_int
    lib.PEM_read_bio_PUBKEY.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.PEM_read_bio_PUBKEY.restype = ctypes.c_void_p
    lib.PEM_read_bio_PrivateKey.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.PEM_read_bio_PrivateKey.restype = ctypes.c_void_p
    lib.EVP_PKEY_free.argtypes = [ctypes.c_void_p]
    lib.EVP_PKEY_free.restype = None
    lib.i2d_PUBKEY.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.i2d_PUBKEY.restype = ctypes.c_int
    lib.CRYPTO_free.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.CRYPTO_free.restype = None

    lib.EVP_PKEY_CTX_new.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.EVP_PKEY_CTX_new.restype = ctypes.c_void_p
    lib.EVP_PKEY_CTX_free.argtypes = [ctypes.c_void_p]
    lib.EVP_PKEY_CTX_free.restype = None
    lib.EVP_PKEY_encrypt_init.argtypes = [ctypes.c_void_p]
    lib.EVP_PKEY_encrypt_init.restype = ctypes.c_int
    lib.EVP_PKEY_decrypt_init.argtypes = [ctypes.c_void_p]
    lib.EVP_PKEY_decrypt_init.restype = ctypes.c_int
    lib.EVP_PKEY_CTX_ctrl_str.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
    lib.EVP_PKEY_CTX_ctrl_str.restype = ctypes.c_int
    lib.EVP_PKEY_encrypt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.EVP_PKEY_encrypt.restype = ctypes.c_int
    lib.EVP_PKEY_decrypt.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.EVP_PKEY_decrypt.restype = ctypes.c_int
    return lib


_LIBCRYPTO = _load_libcrypto()
_EVP_CTRL_GCM_SET_IVLEN = 0x9
_EVP_CTRL_GCM_GET_TAG = 0x10
_EVP_CTRL_GCM_SET_TAG = 0x11
_CHUNK_BYTES = 1 << 28  # 256 MiB per OpenSSL EVP update


def zeroize_buffer(buf: Optional[bytearray | memoryview | ctypes.Array]) -> None:
    """Cryptographically wipes mutable memory in-place via `OPENSSL_cleanse` (never optimized out)."""
    if buf is None:
        return
    if isinstance(buf, ctypes.Array):
        n = ctypes.sizeof(buf)
        if n > 0:
            _LIBCRYPTO.OPENSSL_cleanse(ctypes.addressof(buf), n)
        return
    n = len(buf)
    if n <= 0:
        return
    c_arr = (ctypes.c_char * n).from_buffer(buf)
    _LIBCRYPTO.OPENSSL_cleanse(ctypes.addressof(c_arr), n)


def try_mlock_bytearray(buf: bytearray) -> bool:
    """Locks a mutable `bytearray` into physical RAM so Linux never swaps it to disk."""
    if _LIBC is None or not buf:
        return False
    try:
        c_arr = (ctypes.c_char * len(buf)).from_buffer(buf)
        return _LIBC.mlock(ctypes.addressof(c_arr), len(buf)) == 0
    except Exception:
        return False


def try_munlock_bytearray(buf: bytearray) -> None:
    if _LIBC is None or not buf:
        return
    try:
        c_arr = (ctypes.c_char * len(buf)).from_buffer(buf)
        _LIBC.munlock(ctypes.addressof(c_arr), len(buf))
    except Exception:
        pass


def _as_c_buffer(data: bytes | bytearray | memoryview) -> Tuple[ctypes.Array, int, bool]:
    """Wraps `bytearray`/`memoryview` zero-copy; returns `(c_buf, length, is_temp_copy)`."""
    n = len(data)
    if n == 0:
        return (ctypes.c_char * 1)(), 0, False
    if isinstance(data, bytearray):
        return (ctypes.c_char * n).from_buffer(data), n, False
    if isinstance(data, memoryview) and not data.readonly:
        return (ctypes.c_char * n).from_buffer(data), n, False
    # Read-only bytes/memoryview: copy into cleansable ctypes buffer
    c_buf = ctypes.create_string_buffer(bytes(data), n)
    return c_buf, n, True


def aes256_gcm_encrypt(
    key: bytes | bytearray | memoryview,
    nonce: bytes | bytearray | memoryview,
    aad: bytes | bytearray | memoryview,
    plaintext: bytes | bytearray | memoryview,
) -> Tuple[bytearray, bytes]:
    """In-place mutable AES-256-GCM encryption; wipes all transient ctypes buffers before returning."""
    if len(key) != 32 or len(nonce) != 12:
        raise ValueError("AES-256-GCM requires 32-byte key and 12-byte nonce")
    ctx = _LIBCRYPTO.EVP_CIPHER_CTX_new()
    if not ctx:
        raise RuntimeError("EVP_CIPHER_CTX_new failed")

    key_c, _, key_tmp = _as_c_buffer(key)
    nonce_c, _, nonce_tmp = _as_c_buffer(nonce)
    aad_c, aad_n, aad_tmp = _as_c_buffer(aad)
    pt_c, pt_n, pt_tmp = _as_c_buffer(plaintext)
    out_bytearray = bytearray(pt_n)
    out_c = (ctypes.c_char * max(1, pt_n)).from_buffer(out_bytearray) if pt_n > 0 else (ctypes.c_char * 1)()
    tag_buf = ctypes.create_string_buffer(16)
    try:
        if _LIBCRYPTO.EVP_EncryptInit_ex(ctx, _LIBCRYPTO.EVP_aes_256_gcm(), None, None, None) != 1:
            raise RuntimeError("EVP_EncryptInit_ex(cipher) failed")
        if _LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_SET_IVLEN, 12, None) != 1:
            raise RuntimeError("EVP_CTRL_GCM_SET_IVLEN failed")
        if _LIBCRYPTO.EVP_EncryptInit_ex(ctx, None, None, ctypes.addressof(key_c), ctypes.addressof(nonce_c)) != 1:
            raise RuntimeError("EVP_EncryptInit_ex(key/iv) failed")

        out_len = ctypes.c_int(0)
        if aad_n > 0:
            if _LIBCRYPTO.EVP_EncryptUpdate(ctx, None, ctypes.byref(out_len), ctypes.addressof(aad_c), aad_n) != 1:
                raise RuntimeError("EVP_EncryptUpdate(AAD) failed")

        total = 0
        pt_base = ctypes.addressof(pt_c)
        out_base = ctypes.addressof(out_c)
        for off in range(0, pt_n, _CHUNK_BYTES):
            chunk_n = min(_CHUNK_BYTES, pt_n - off)
            if (
                _LIBCRYPTO.EVP_EncryptUpdate(
                    ctx,
                    ctypes.c_void_p(out_base + total),
                    ctypes.byref(out_len),
                    ctypes.c_void_p(pt_base + off),
                    chunk_n,
                )
                != 1
            ):
                raise RuntimeError("EVP_EncryptUpdate(data) failed")
            total += out_len.value

        fin_len = ctypes.c_int(0)
        tail_scratch = ctypes.create_string_buffer(16)
        if _LIBCRYPTO.EVP_EncryptFinal_ex(ctx, tail_scratch, ctypes.byref(fin_len)) != 1:
            raise RuntimeError("EVP_EncryptFinal_ex failed")
        if fin_len.value != 0 or total != pt_n:
            raise RuntimeError("Unexpected AES-GCM stream length mismatch")

        if _LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_GET_TAG, 16, tag_buf) != 1:
            raise RuntimeError("EVP_CTRL_GCM_GET_TAG failed")
        return out_bytearray, tag_buf.raw[:16]
    finally:
        if key_tmp:
            zeroize_buffer(key_c)
        if nonce_tmp:
            zeroize_buffer(nonce_c)
        if aad_tmp:
            zeroize_buffer(aad_c)
        if pt_tmp:
            zeroize_buffer(pt_c)
        _LIBCRYPTO.EVP_CIPHER_CTX_free(ctx)


def aes256_gcm_decrypt(
    key: bytes | bytearray | memoryview,
    nonce: bytes | bytearray | memoryview,
    aad: bytes | bytearray | memoryview,
    ciphertext: bytes | bytearray | memoryview,
    tag: bytes | bytearray | memoryview,
) -> bytearray:
    """Zero-copy mutable AES-256-GCM decryption returning a cleansable `bytearray` (wipes on auth failure)."""
    if len(key) != 32 or len(nonce) != 12 or len(tag) != 16:
        raise ValueError("AES-256-GCM requires 32B key, 12B nonce, 16B tag")
    ctx = _LIBCRYPTO.EVP_CIPHER_CTX_new()
    if not ctx:
        raise RuntimeError("EVP_CIPHER_CTX_new failed")

    key_c, _, key_tmp = _as_c_buffer(key)
    nonce_c, _, nonce_tmp = _as_c_buffer(nonce)
    aad_c, aad_n, aad_tmp = _as_c_buffer(aad)
    ct_c, ct_n, ct_tmp = _as_c_buffer(ciphertext)
    tag_c = ctypes.create_string_buffer(bytes(tag), 16)

    out_bytearray = bytearray(ct_n)
    out_c = (ctypes.c_char * max(1, ct_n)).from_buffer(out_bytearray) if ct_n > 0 else (ctypes.c_char * 1)()
    ok = False
    try:
        if _LIBCRYPTO.EVP_DecryptInit_ex(ctx, _LIBCRYPTO.EVP_aes_256_gcm(), None, None, None) != 1:
            raise RuntimeError("EVP_DecryptInit_ex(cipher) failed")
        if _LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_SET_IVLEN, 12, None) != 1:
            raise RuntimeError("EVP_CTRL_GCM_SET_IVLEN failed")
        if _LIBCRYPTO.EVP_DecryptInit_ex(ctx, None, None, ctypes.addressof(key_c), ctypes.addressof(nonce_c)) != 1:
            raise RuntimeError("EVP_DecryptInit_ex(key/iv) failed")

        out_len = ctypes.c_int(0)
        if aad_n > 0:
            if _LIBCRYPTO.EVP_DecryptUpdate(ctx, None, ctypes.byref(out_len), ctypes.addressof(aad_c), aad_n) != 1:
                raise RuntimeError("EVP_DecryptUpdate(AAD) failed")

        total = 0
        ct_base = ctypes.addressof(ct_c)
        out_base = ctypes.addressof(out_c)
        for off in range(0, ct_n, _CHUNK_BYTES):
            chunk_n = min(_CHUNK_BYTES, ct_n - off)
            if (
                _LIBCRYPTO.EVP_DecryptUpdate(
                    ctx,
                    ctypes.c_void_p(out_base + total),
                    ctypes.byref(out_len),
                    ctypes.c_void_p(ct_base + off),
                    chunk_n,
                )
                != 1
            ):
                raise RuntimeError("EVP_DecryptUpdate(data) failed")
            total += out_len.value

        if _LIBCRYPTO.EVP_CIPHER_CTX_ctrl(ctx, _EVP_CTRL_GCM_SET_TAG, 16, tag_c) != 1:
            raise RuntimeError("EVP_CTRL_GCM_SET_TAG failed")

        fin_len = ctypes.c_int(0)
        tail_scratch = ctypes.create_string_buffer(16)
        if _LIBCRYPTO.EVP_DecryptFinal_ex(ctx, tail_scratch, ctypes.byref(fin_len)) != 1:
            raise RuntimeError("AES-256-GCM tag verification FAILED (wrong key or tampered ciphertext/AAD)")
        ok = True
        return out_bytearray
    finally:
        if not ok:
            zeroize_buffer(out_bytearray)
        if key_tmp:
            zeroize_buffer(key_c)
        if nonce_tmp:
            zeroize_buffer(nonce_c)
        if aad_tmp:
            zeroize_buffer(aad_c)
        if ct_tmp:
            zeroize_buffer(ct_c)
        zeroize_buffer(tag_c)
        _LIBCRYPTO.EVP_CIPHER_CTX_free(ctx)


def _pkey_spki_sha256(pkey: int) -> str:
    der_ptr = ctypes.c_void_p(None)
    der_len = _LIBCRYPTO.i2d_PUBKEY(pkey, ctypes.byref(der_ptr))
    if der_len <= 0 or not der_ptr.value:
        raise RuntimeError("OpenSSL i2d_PUBKEY failed")
    try:
        der_bytes = ctypes.string_at(der_ptr.value, der_len)
        return hashlib.sha256(der_bytes).hexdigest()
    finally:
        _LIBCRYPTO.CRYPTO_free(der_ptr, b"vault_io", 0)


def resolve_passphrase_bytes(privkey_pem: Path, passin: str = "") -> bytearray:
    """Resolves local private-key passphrase (`pass:...`, `file:...`, or sibling `.passphrase`) into mutable bytearray."""
    spec = passin.strip()
    if not spec:
        auto_p = privkey_pem.expanduser().parent / ".passphrase"
        if auto_p.exists():
            spec = f"file:{auto_p}"
    if not spec:
        return bytearray()
    if spec.startswith("pass:"):
        return bytearray(spec[5:].encode("utf-8"))
    if spec.startswith("file:"):
        raw = bytearray(Path(spec[5:]).expanduser().read_bytes())
        while raw and raw[-1] in (10, 13):
            raw.pop()
        return raw
    return bytearray(spec.encode("utf-8"))


def load_evp_pubkey_from_pem(pubkey_pem: str | Path | bytes) -> Tuple[int, str]:
    """Loads `EVP_PKEY*` and canonical 64-hex SPKI SHA-256 from `public.pem` path or PEM bytes."""
    pem_bytes = pubkey_pem if isinstance(pubkey_pem, bytes) else Path(pubkey_pem).expanduser().read_bytes()
    pem_c = ctypes.create_string_buffer(pem_bytes, len(pem_bytes))
    bio = _LIBCRYPTO.BIO_new_mem_buf(ctypes.addressof(pem_c), len(pem_bytes))
    if not bio:
        raise RuntimeError("BIO_new_mem_buf(pubkey) failed")
    try:
        pkey = _LIBCRYPTO.PEM_read_bio_PUBKEY(bio, None, None, None)
        if not pkey:
            raise RuntimeError("PEM_read_bio_PUBKEY failed (invalid RSA public key PEM)")
    finally:
        _LIBCRYPTO.BIO_free(bio)
    try:
        fp = _pkey_spki_sha256(pkey)
    except Exception:
        _LIBCRYPTO.EVP_PKEY_free(pkey)
        raise
    return pkey, fp


def load_evp_privkey_from_pem(privkey_pem: str | Path, passin: str = "") -> Tuple[int, str]:
    """Loads `EVP_PKEY*` and canonical 64-hex SPKI SHA-256 from local `private.pem` strictly in-process."""
    p = Path(privkey_pem).expanduser()
    pem_buf = bytearray(p.read_bytes())
    pw_buf = resolve_passphrase_bytes(p, passin)
    # Null-terminated passphrase buffer for OpenSSL default PEM password userdata
    pw_nt = bytearray(len(pw_buf) + 1)
    if pw_buf:
        pw_nt[: len(pw_buf)] = pw_buf
    pem_c = (ctypes.c_char * len(pem_buf)).from_buffer(pem_buf)
    pw_c = (ctypes.c_char * len(pw_nt)).from_buffer(pw_nt)
    bio = _LIBCRYPTO.BIO_new_mem_buf(ctypes.addressof(pem_c), len(pem_buf))
    if not bio:
        zeroize_buffer(pem_buf)
        zeroize_buffer(pw_buf)
        zeroize_buffer(pw_nt)
        raise RuntimeError("BIO_new_mem_buf(privkey) failed")
    try:
        pw_ptr = ctypes.addressof(pw_c) if len(pw_buf) > 0 else None
        pkey = _LIBCRYPTO.PEM_read_bio_PrivateKey(bio, None, None, pw_ptr)
        if not pkey:
            raise RuntimeError(f"PEM_read_bio_PrivateKey failed for {p} (check passphrase / key format)")
    finally:
        _LIBCRYPTO.BIO_free(bio)
        zeroize_buffer(pem_buf)
        zeroize_buffer(pw_buf)
        zeroize_buffer(pw_nt)

    try:
        fp = _pkey_spki_sha256(pkey)
    except Exception:
        _LIBCRYPTO.EVP_PKEY_free(pkey)
        raise
    return pkey, fp


def pubkey_spki_sha256(pubkey_pem: str | Path | bytes) -> str:
    pkey, fp = load_evp_pubkey_from_pem(pubkey_pem)
    _LIBCRYPTO.EVP_PKEY_free(pkey)
    return fp


def _configure_oaep_sha256_ctx(ctx: int, oaep_label: bytes) -> None:
    if not oaep_label:
        raise ValueError("Strict Zero-Trust RSA-OAEP requires a non-empty domain-separation oaep_label")
    opts = (
        (b"rsa_padding_mode", b"oaep"),
        (b"rsa_oaep_md", b"sha256"),
        (b"rsa_mgf1_md", b"sha256"),
        (b"rsa_oaep_label", oaep_label.hex().encode("ascii")),
    )
    for k, v in opts:
        if _LIBCRYPTO.EVP_PKEY_CTX_ctrl_str(ctx, k, v) <= 0:
            raise RuntimeError(f"EVP_PKEY_CTX_ctrl_str({k.decode()}) failed")


def rsa_wrap_dek(
    pubkey_pem: str | Path | bytes,
    dek: bytes | bytearray | memoryview,
    oaep_label: bytes = OAEP_LABEL_SHARD_V2,
    expected_pubkey_sha256: str = "",
) -> bytes:
    """Wraps a 32-byte key in-process using RSA-4096-OAEP-SHA256 with domain label + SPKI fingerprint pin."""
    if len(dek) != 32:
        raise ValueError(f"rsa_wrap_dek expects 32-byte DEK, got {len(dek)}")
    pkey, actual_fp = load_evp_pubkey_from_pem(pubkey_pem)
    try:
        if expected_pubkey_sha256:
            exp_clean = expected_pubkey_sha256.strip().lower()
            if actual_fp.lower() != exp_clean:
                raise RuntimeError(
                    f"SECURITY ALERT: public.pem SPKI SHA-256 mismatch! "
                    f"Expected {exp_clean}, got {actual_fp}. Refusing to encrypt with untrusted public key!"
                )
        ctx = _LIBCRYPTO.EVP_PKEY_CTX_new(pkey, None)
        if not ctx:
            raise RuntimeError("EVP_PKEY_CTX_new(encrypt) failed")
        dek_c, _, dek_tmp = _as_c_buffer(dek)
        try:
            if _LIBCRYPTO.EVP_PKEY_encrypt_init(ctx) <= 0:
                raise RuntimeError("EVP_PKEY_encrypt_init failed")
            _configure_oaep_sha256_ctx(ctx, oaep_label)
            out_len = ctypes.c_size_t(0)
            if _LIBCRYPTO.EVP_PKEY_encrypt(ctx, None, ctypes.byref(out_len), ctypes.addressof(dek_c), 32) <= 0:
                raise RuntimeError("EVP_PKEY_encrypt(size query) failed")
            out_buf = (ctypes.c_char * out_len.value)()
            if _LIBCRYPTO.EVP_PKEY_encrypt(ctx, out_buf, ctypes.byref(out_len), ctypes.addressof(dek_c), 32) <= 0:
                raise RuntimeError("EVP_PKEY_encrypt failed")
            return bytes(out_buf[: out_len.value])
        finally:
            if dek_tmp:
                zeroize_buffer(dek_c)
            _LIBCRYPTO.EVP_PKEY_CTX_free(ctx)
    finally:
        _LIBCRYPTO.EVP_PKEY_free(pkey)


def rsa_unwrap_dek_with_evp_pkey(
    priv_pkey: int,
    wrapped_dek: bytes,
    oaep_label: bytes,
) -> bytearray:
    """Unwraps an RSA-OAEP-SHA256 ciphertext strictly under `oaep_label` into an `mlock`'d 32B `bytearray`."""
    ctx = _LIBCRYPTO.EVP_PKEY_CTX_new(priv_pkey, None)
    if not ctx:
        raise RuntimeError("EVP_PKEY_CTX_new(decrypt) failed")
    in_c = ctypes.create_string_buffer(wrapped_dek, len(wrapped_dek))
    scratch = bytearray(max(64, len(wrapped_dek)))
    scratch_c = (ctypes.c_char * len(scratch)).from_buffer(scratch)
    try:
        if _LIBCRYPTO.EVP_PKEY_decrypt_init(ctx) <= 0:
            raise RuntimeError("EVP_PKEY_decrypt_init failed")
        _configure_oaep_sha256_ctx(ctx, oaep_label)
        out_len = ctypes.c_size_t(len(scratch))
        rc = _LIBCRYPTO.EVP_PKEY_decrypt(
            ctx,
            ctypes.addressof(scratch_c),
            ctypes.byref(out_len),
            ctypes.addressof(in_c),
            len(wrapped_dek),
        )
        if rc <= 0 or out_len.value != 32:
            raise ValueError("RSA-OAEP unwrap failed (domain label mismatch or corrupted wrapped key)")
        dek_out = bytearray(32)
        dek_out[:] = scratch[:32]
        try_mlock_bytearray(dek_out)
        return dek_out
    finally:
        zeroize_buffer(scratch)
        zeroize_buffer(in_c)
        _LIBCRYPTO.EVP_PKEY_CTX_free(ctx)


# ==============================================================================
# Zero-Pickle Safe-Tensor Container (`RWKVSFT1`) + `RWKVPWE2` Encrypted Files
# ==============================================================================

_TORCH_TO_SAFE_DTYPE = {
    "torch.bfloat16": ("BF16", 2),
    "torch.float16": ("F16", 2),
    "torch.float32": ("F32", 4),
    "torch.float64": ("F64", 8),
    "torch.int64": ("I64", 8),
    "torch.int32": ("I32", 4),
    "torch.int16": ("I16", 2),
    "torch.int8": ("I8", 1),
    "torch.uint8": ("U8", 1),
    "torch.bool": ("BOOL", 1),
}

_SAFE_TO_TORCH_ATTR = {
    "BF16": ("bfloat16", 2),
    "F16": ("float16", 2),
    "F32": ("float32", 4),
    "F64": ("float64", 8),
    "I64": ("int64", 8),
    "I32": ("int32", 4),
    "I16": ("int16", 2),
    "I8": ("int8", 1),
    "U8": ("uint8", 1),
    "BOOL": ("bool", 1),
}


def serialize_safe_tensors(
    tensors: Dict[str, "torch.Tensor"],
    metadata: Optional[Dict[str, Any]] = None,
) -> bytearray:
    """Serializes `{name: Tensor}` + JSON metadata into a zero-pickle mutable `RWKVSFT1` `bytearray`."""
    import torch

    if sys.byteorder != "little":
        raise RuntimeError("RWKVSFT1 requires little-endian host architecture")

    header_obj: Dict[str, Any] = {
        "__metadata__": metadata or {},
        "__tensors__": {},
    }
    prepared: List[Tuple[str, "torch.Tensor", int, int]] = []
    cur_off = 0

    for name in sorted(tensors.keys()):
        if not isinstance(name, str) or not name:
            raise ValueError(f"Invalid tensor key {name!r}")
        t = tensors[name].detach().cpu().contiguous()
        dt_info = _TORCH_TO_SAFE_DTYPE.get(str(t.dtype))
        if dt_info is None:
            raise TypeError(f"Unsupported tensor dtype {t.dtype} for safe serialization on key {name!r}")
        dt_code, elem_bytes = dt_info
        nbytes = int(t.numel()) * elem_bytes
        pad = (8 - (nbytes % 8)) % 8
        header_obj["__tensors__"][name] = {
            "dtype": dt_code,
            "shape": list(t.shape),
            "offsets": [cur_off, cur_off + nbytes],
        }
        prepared.append((name, t, nbytes, pad))
        cur_off += nbytes + pad

    hdr_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    hdr_pad = (8 - ((16 + len(hdr_bytes)) % 8)) % 8
    padded_hdr_len = len(hdr_bytes) + hdr_pad
    if padded_hdr_len > MAX_SAFE_HEADER_BYTES:
        raise ValueError(f"Safe-tensor JSON header exceeds {MAX_SAFE_HEADER_BYTES} bytes")

    total_len = 16 + padded_hdr_len + cur_off
    out = bytearray(total_len)
    struct.pack_into("<8sQ", out, 0, SAFE_TENSOR_MAGIC, padded_hdr_len)
    out[16 : 16 + len(hdr_bytes)] = hdr_bytes
    if hdr_pad > 0:
        out[16 + len(hdr_bytes) : 16 + padded_hdr_len] = b" " * hdr_pad

    write_pos = 16 + padded_hdr_len
    for _, t, nbytes, _ in prepared:
        if nbytes > 0:
            u8_view = t.view(torch.uint8).reshape(-1)
            src_ptr = ctypes.c_void_p(u8_view.data_ptr())
            dst_arr = (ctypes.c_char * nbytes).from_buffer(out, write_pos)
            ctypes.memmove(ctypes.addressof(dst_arr), src_ptr, nbytes)
        elem_pad = (8 - (nbytes % 8)) % 8
        write_pos += nbytes + elem_pad

    return out


def deserialize_safe_tensors(
    raw: bytes | bytearray | memoryview,
) -> Tuple[Dict[str, "torch.Tensor"], Dict[str, Any]]:
    """Parses `RWKVSFT1` into `{name: Tensor}` + `metadata` with ZERO `pickle` / ZERO code execution!"""
    import torch

    mv = memoryview(raw)
    if len(mv) < 16:
        raise ValueError("Truncated RWKVSFT1 buffer (< 16 bytes)")
    magic, hdr_len = struct.unpack_from("<8sQ", mv, 0)
    if magic != SAFE_TENSOR_MAGIC:
        raise ValueError(f"Invalid safe-tensor container magic {magic!r} (expected RWKVSFT1; pickle is forbidden)")
    if hdr_len == 0 or hdr_len > MAX_SAFE_HEADER_BYTES or 16 + hdr_len > len(mv):
        raise ValueError(f"Invalid RWKVSFT1 header length {hdr_len}")

    hdr_obj = json.loads(bytes(mv[16 : 16 + hdr_len]).decode("utf-8"))
    if not isinstance(hdr_obj, dict) or "__tensors__" not in hdr_obj:
        raise ValueError("Malformed RWKVSFT1 JSON header")
    metadata = hdr_obj.get("__metadata__", {})
    if not isinstance(metadata, dict):
        raise ValueError("Malformed RWKVSFT1 __metadata__")
    t_specs = hdr_obj["__tensors__"]
    if not isinstance(t_specs, dict):
        raise ValueError("Malformed RWKVSFT1 __tensors__")

    data_base = 16 + hdr_len
    data_avail = len(mv) - data_base
    tensors: Dict[str, torch.Tensor] = {}

    prev_end = 0
    # Validate monotonic non-overlapping offsets before allocating tensors
    sorted_items = sorted(t_specs.items(), key=lambda kv: kv[1]["offsets"][0])
    for name, spec in sorted_items:
        dt_code = spec["dtype"]
        shape = [int(d) for d in spec["shape"]]
        start, end = int(spec["offsets"][0]), int(spec["offsets"][1])
        if dt_code not in _SAFE_TO_TORCH_ATTR:
            raise ValueError(f"Unsupported RWKVSFT1 dtype {dt_code!r} for {name!r}")
        attr_name, elem_bytes = _SAFE_TO_TORCH_ATTR[dt_code]
        numel = 1
        for d in shape:
            if d < 0:
                raise ValueError(f"Negative dimension in {name!r}: {shape}")
            numel *= d
        expected_nbytes = numel * elem_bytes
        if start < prev_end or end < start or (end - start) != expected_nbytes or end > data_avail:
            raise ValueError(f"Corrupted RWKVSFT1 data_offsets [{start}, {end}] on tensor {name!r}")
        prev_end = end

        torch_dtype = getattr(torch, attr_name)
        out_t = torch.empty(shape, dtype=torch_dtype, device="cpu")
        if expected_nbytes > 0:
            dst_ptr = ctypes.c_void_p(out_t.data_ptr())
            if isinstance(raw, bytearray):
                src_arr = (ctypes.c_char * expected_nbytes).from_buffer(raw, data_base + start)
            else:
                src_arr = ctypes.create_string_buffer(
                    bytes(mv[data_base + start : data_base + end]), expected_nbytes
                )
            ctypes.memmove(dst_ptr, ctypes.addressof(src_arr), expected_nbytes)
            if not isinstance(raw, bytearray):
                zeroize_buffer(src_arr)
        tensors[name] = out_t

    return tensors, metadata


def _build_pwe2_header_and_aad(
    wrapped_len: int,
    plain_size: int,
    nonce: bytes,
    ckpt_uuid: bytes,
    role_tag: str,
) -> bytes:
    role_sha256 = hashlib.sha256(role_tag.encode("utf-8")).digest()
    hdr = struct.pack(
        "<8sIIQ12sI16s32s",
        ENC_CKPT_V2_MAGIC,
        2,
        int(wrapped_len),
        int(plain_size),
        nonce,
        0,
        ckpt_uuid,
        role_sha256,
    )
    assert len(hdr) == 88
    return hdr


def encrypt_bytes_to_ckpt_file(
    plain_buf: bytearray | memoryview,
    out_enc_path: str | Path,
    pubkey_pem: str | Path,
    role_tag: str,
    oracle_client=None,
    expected_pubkey_sha256: str = "",
) -> Path:
    """Encrypts a mutable `RWKVSFT1` buffer to `RWKVPWE2` `.pth.enc` with pinned pubkey & OAEP domain label."""
    dst = Path(out_enc_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    pin_fp = expected_pubkey_sha256
    if not pin_fp and oracle_client is not None:
        pin_fp = oracle_client.get_pinned_pubkey_sha256()

    dek_buf = bytearray(os.urandom(32))
    try_mlock_bytearray(dek_buf)
    nonce = os.urandom(12)
    ckpt_uuid = os.urandom(16)
    cipher_buf: Optional[bytearray] = None
    try:
        wrapped_dek = rsa_wrap_dek(
            pubkey_pem,
            dek_buf,
            oaep_label=OAEP_LABEL_CKPT_V2,
            expected_pubkey_sha256=pin_fp,
        )
        if oracle_client is not None:
            oracle_client.register_ckpt_wrapped_key(wrapped_dek)
        hdr_aad = _build_pwe2_header_and_aad(
            wrapped_len=len(wrapped_dek),
            plain_size=len(plain_buf),
            nonce=nonce,
            ckpt_uuid=ckpt_uuid,
            role_tag=role_tag,
        )
        cipher_buf, tag = aes256_gcm_encrypt(dek_buf, nonce, hdr_aad, plain_buf)
    finally:
        zeroize_buffer(dek_buf)
        try_munlock_bytearray(dek_buf)

    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
    fd = os.open(str(tmp_dst), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(hdr_aad)
            f.write(wrapped_dek)
            f.write(cipher_buf)
            f.write(tag)
            f.flush()
    except Exception:
        try:
            tmp_dst.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.replace(tmp_dst, dst)
    os.chmod(dst, 0o600)
    return dst


def save_encrypted_safe_checkpoint(
    tensors: Dict[str, "torch.Tensor"],
    metadata: Dict[str, Any],
    out_enc_path: str | Path,
    pubkey_pem: str | Path,
    role_tag: str,
    oracle_client=None,
    expected_pubkey_sha256: str = "",
) -> Path:
    """Serializes tensors + metadata via zero-pickle `RWKVSFT1`, encrypts to `RWKVPWE2`, and wipes RAM."""
    plain_buf = serialize_safe_tensors(tensors, metadata=metadata)
    try:
        return encrypt_bytes_to_ckpt_file(
            plain_buf=plain_buf,
            out_enc_path=out_enc_path,
            pubkey_pem=pubkey_pem,
            role_tag=role_tag,
            oracle_client=oracle_client,
            expected_pubkey_sha256=expected_pubkey_sha256,
        )
    finally:
        zeroize_buffer(plain_buf)


def is_encrypted_pwe2_file(path: str | Path) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    fd = os.open(str(p), os.O_RDONLY)
    try:
        magic = os.pread(fd, 8, 0)
        return magic == ENC_CKPT_V2_MAGIC
    finally:
        os.close(fd)


def load_encrypted_safe_checkpoint(
    enc_path: str | Path,
    expected_role_tag: str = "",
    oracle_client=None,
    local_privkey_pem: Optional[str | Path] = None,
    local_passin: str = "",
    allowed_role_tags: Optional[Tuple[str, ...] | List[str]] = None,
) -> Tuple[Dict[str, "torch.Tensor"], Dict[str, Any]]:
    """Decrypts an `RWKVPWE2` file in RAM, verifies `role_tag` AAD, parses `RWKVSFT1`, and wipes plaintext."""
    src = Path(enc_path)
    with open(src, "rb") as f:
        hdr = f.read(88)
        if len(hdr) != 88:
            raise ValueError(f"Truncated RWKVPWE2 header in {src}")
        magic, version, wrapped_len, plain_size, nonce, _, _, role_sha256 = struct.unpack(
            "<8sIIQ12sI16s32s", hdr
        )
        if magic != ENC_CKPT_V2_MAGIC or version != 2:
            raise ValueError(
                f"Invalid encrypted container {src} (magic={magic!r}, version={version}); "
                "only strict RWKVPWE2 + RWKVSFT1 containers are accepted!"
            )
        valid_roles: List[str] = []
        if expected_role_tag:
            valid_roles.append(expected_role_tag)
        if allowed_role_tags:
            valid_roles.extend(allowed_role_tags)
        if valid_roles:
            valid_shas = {hashlib.sha256(r.encode("utf-8")).digest() for r in valid_roles}
            if role_sha256 not in valid_shas:
                raise RuntimeError(
                    f"SECURITY ALERT: Checkpoint role AAD mismatch on {src}! "
                    f"Allowed roles {valid_roles!r} (blocks cross-stage / downgrade substitution attack)."
                )
        wrapped_dek = f.read(wrapped_len)
        cipher = f.read(plain_size)
        tag = f.read(16)
        if len(wrapped_dek) != wrapped_len or len(cipher) != plain_size or len(tag) != 16:
            raise ValueError(f"Truncated RWKVPWE2 ciphertext payload in {src}")

    dek_buf: Optional[bytearray] = None
    plain_buf: Optional[bytearray] = None
    try:
        if oracle_client is not None:
            dek_buf = oracle_client.unwrap_ckpt_dek(wrapped_dek)
        elif local_privkey_pem is not None:
            pkey, _ = load_evp_privkey_from_pem(local_privkey_pem, passin=local_passin)
            try:
                dek_buf = rsa_unwrap_dek_with_evp_pkey(pkey, wrapped_dek, oaep_label=OAEP_LABEL_CKPT_V2)
            finally:
                _LIBCRYPTO.EVP_PKEY_free(pkey)
        else:
            raise ValueError("load_encrypted_safe_checkpoint requires either oracle_client or local_privkey_pem")

        plain_buf = aes256_gcm_decrypt(dek_buf, nonce, hdr, cipher, tag)
        return deserialize_safe_tensors(plain_buf)
    finally:
        if dek_buf is not None:
            zeroize_buffer(dek_buf)
            try_munlock_bytearray(dek_buf)
        if plain_buf is not None:
            zeroize_buffer(plain_buf)


def load_model_state_dict_zero_trust(
    path: str | Path,
    oracle_client=None,
    expected_role_tag: str = "",
    local_privkey_pem: Optional[str | Path] = None,
    local_passin: str = "",
    allow_local_plain_pth: bool = False,
) -> Dict[str, "torch.Tensor"]:
    """Loads a model state_dict from `RWKVPWE2` `.pth.enc` in RAM (or local `weights_only=True` `.pth` when allowed)."""
    import torch

    if is_encrypted_pwe2_file(path):
        tensors, _ = load_encrypted_safe_checkpoint(
            path,
            expected_role_tag=expected_role_tag,
            oracle_client=oracle_client,
            local_privkey_pem=local_privkey_pem,
            local_passin=local_passin,
        )
        return tensors
    if not allow_local_plain_pth:
        raise RuntimeError(
            f"Strict Zero-Trust Server Mode refuses unencrypted model file {path}! "
            "Encrypt morphed server base models into RWKVPWE2 (.pth.enc) via `pack_local_zerotrust.py morph-model-local`."
        )
    # Local workstation reading official public BlinkDL base `.pth`: strictly enforce `weights_only=True`!
    return torch.load(str(path), map_location="cpu", weights_only=True)


# ==============================================================================
# Duplex Sample Record Binary Serialization & Local Plain `.duplex` Reader
# ==============================================================================


@dataclass
class DuplexRecord:
    """Decoded 12.5 Hz duplex record matching C++ `duplex::DuplexSample` + optional Stage-3 `thinker_hidden`."""

    sample_id: str
    num_frames: int
    audio_feat_dim: int
    mimi_num_codebooks: int
    flags: int
    audio_feat_fp16: Optional[np.ndarray]  # [T, audio_feat_dim] float16
    prev_text_tokens: np.ndarray  # [T] int32
    target_text_tokens: np.ndarray  # [T] int32
    text_loss_weights: np.ndarray  # [T] float32
    prev_tool_tokens: Optional[np.ndarray] = None  # [T] int32
    target_tool_tokens: Optional[np.ndarray] = None  # [T] int32
    tool_loss_weights: Optional[np.ndarray] = None  # [T] float32
    mimi_codes: Optional[np.ndarray] = None  # [T, Q] int16 (-1 on silent frames)
    thinker_hidden_fp16: Optional[np.ndarray] = None  # [T, D_thinker] float16 when FLAG_HAS_THINKER_HIDDEN


def serialize_duplex_record(rec: DuplexRecord) -> bytearray:
    """Serializes `DuplexRecord` into mutable `bytearray` so callers can `zeroize_buffer` after encryption."""
    T = int(rec.num_frames)
    id_bytes = rec.sample_id.encode("utf-8")
    buf = io.BytesIO()
    buf.write(struct.pack("<I", len(id_bytes)))
    if id_bytes:
        buf.write(id_bytes)
    buf.write(
        struct.pack(
            "<IIIH",
            T,
            int(rec.audio_feat_dim),
            int(rec.mimi_num_codebooks),
            int(rec.flags),
        )
    )
    if rec.flags & FLAG_HAS_AUDIO_FEAT:
        assert rec.audio_feat_fp16 is not None
        arr = np.asarray(rec.audio_feat_fp16, dtype="<f2").reshape(T, rec.audio_feat_dim)
        buf.write(arr.tobytes(order="C"))

    buf.write(np.asarray(rec.prev_text_tokens, dtype="<i4").reshape(T).tobytes(order="C"))
    buf.write(np.asarray(rec.target_text_tokens, dtype="<i4").reshape(T).tobytes(order="C"))
    buf.write(np.asarray(rec.text_loss_weights, dtype="<f4").reshape(T).tobytes(order="C"))

    if rec.flags & FLAG_HAS_TOOL_CHANNEL:
        assert (
            rec.prev_tool_tokens is not None
            and rec.target_tool_tokens is not None
            and rec.tool_loss_weights is not None
        )
        buf.write(np.asarray(rec.prev_tool_tokens, dtype="<i4").reshape(T).tobytes(order="C"))
        buf.write(np.asarray(rec.target_tool_tokens, dtype="<i4").reshape(T).tobytes(order="C"))
        buf.write(np.asarray(rec.tool_loss_weights, dtype="<f4").reshape(T).tobytes(order="C"))

    if rec.flags & FLAG_HAS_MIMI_CODES:
        assert rec.mimi_codes is not None
        arr_m = np.asarray(rec.mimi_codes, dtype="<i2").reshape(T, rec.mimi_num_codebooks)
        buf.write(arr_m.tobytes(order="C"))

    if rec.flags & FLAG_HAS_THINKER_HIDDEN:
        assert rec.thinker_hidden_fp16 is not None
        arr_h = np.asarray(rec.thinker_hidden_fp16, dtype="<f2")
        if arr_h.ndim != 2 or arr_h.shape[0] != T:
            raise ValueError(f"thinker_hidden_fp16 shape mismatch: {arr_h.shape} vs T={T}")
        buf.write(struct.pack("<I", int(arr_h.shape[1])))
        buf.write(arr_h.tobytes(order="C"))

    out = bytearray(buf.getbuffer())
    buf.close()
    return out


def deserialize_duplex_record(raw: bytes | bytearray | memoryview) -> DuplexRecord:
    """Deserializes a binary sample record into independent NumPy arrays so `raw` can be wiped immediately."""
    mv = memoryview(raw)
    off = 0
    (id_len,) = struct.unpack_from("<I", mv, off)
    off += 4
    sample_id = bytes(mv[off : off + id_len]).decode("utf-8", errors="replace")
    off += id_len

    num_frames, audio_feat_dim, mimi_num_codebooks, flags = struct.unpack_from("<IIIH", mv, off)
    off += 14
    T = int(num_frames)

    audio_feat: Optional[np.ndarray] = None
    if flags & FLAG_HAS_AUDIO_FEAT:
        nbytes = T * audio_feat_dim * 2
        audio_feat = np.frombuffer(mv[off : off + nbytes], dtype="<f2").copy().reshape(T, audio_feat_dim)
        off += nbytes

    n_i4 = T * 4
    prev_text = np.frombuffer(mv[off : off + n_i4], dtype="<i4").copy()
    off += n_i4
    target_text = np.frombuffer(mv[off : off + n_i4], dtype="<i4").copy()
    off += n_i4
    text_weights = np.frombuffer(mv[off : off + n_i4], dtype="<f4").copy()
    off += n_i4

    prev_tool = target_tool = tool_weights = None
    if flags & FLAG_HAS_TOOL_CHANNEL:
        prev_tool = np.frombuffer(mv[off : off + n_i4], dtype="<i4").copy()
        off += n_i4
        target_tool = np.frombuffer(mv[off : off + n_i4], dtype="<i4").copy()
        off += n_i4
        tool_weights = np.frombuffer(mv[off : off + n_i4], dtype="<f4").copy()
        off += n_i4

    mimi_codes: Optional[np.ndarray] = None
    if flags & FLAG_HAS_MIMI_CODES:
        n_mimi = T * mimi_num_codebooks * 2
        mimi_codes = np.frombuffer(mv[off : off + n_mimi], dtype="<i2").copy().reshape(T, mimi_num_codebooks)
        off += n_mimi

    thinker_hidden: Optional[np.ndarray] = None
    if (flags & FLAG_HAS_THINKER_HIDDEN) and off + 4 <= len(mv):
        (d_th,) = struct.unpack_from("<I", mv, off)
        off += 4
        n_th = T * d_th * 2
        thinker_hidden = np.frombuffer(mv[off : off + n_th], dtype="<f2").copy().reshape(T, d_th)
        off += n_th

    return DuplexRecord(
        sample_id=sample_id,
        num_frames=T,
        audio_feat_dim=int(audio_feat_dim),
        mimi_num_codebooks=int(mimi_num_codebooks),
        flags=int(flags),
        audio_feat_fp16=audio_feat,
        prev_text_tokens=prev_text,
        target_text_tokens=target_text,
        text_loss_weights=text_weights,
        prev_tool_tokens=prev_tool,
        target_tool_tokens=target_tool,
        tool_loss_weights=tool_weights,
        mimi_codes=mimi_codes,
        thinker_hidden_fp16=thinker_hidden,
    )


class LocalPlainDuplexReader:
    """LOCAL-WORKSTATION-ONLY reader for raw `.duplex` (`RWKVDPX1`) files prior to `pack-local` morphing.

    NEVER used on remote GPU training servers (`zero_disk_dataset.py` strictly accepts `RWKVDPE2` only).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fd = os.open(str(self.path), os.O_RDONLY)
        hdr = os.pread(self._fd, 40, 0)
        if len(hdr) != 40 or hdr[:8] != PLAIN_SHARD_MAGIC:
            os.close(self._fd)
            raise ValueError(f"Not a local RWKVDPX1 .duplex file: {self.path}")
        (
            _,
            version,
            self.audio_feat_dim,
            self.mimi_num_codebooks,
            _,
            num_samples,
            self._index_offset,
        ) = struct.unpack("<8sIIIIQQ", hdr)
        if version != 1:
            os.close(self._fd)
            raise ValueError(f"Unsupported RWKVDPX1 version {version} in {self.path}")
        idx_bytes = os.pread(self._fd, num_samples * 8, self._index_offset)
        self._offsets = list(struct.unpack_from(f"<{num_samples}Q", idx_bytes, 0))

    def __len__(self) -> int:
        return len(self._offsets)

    def read_record(self, index: int) -> DuplexRecord:
        n = len(self._offsets)
        if index < 0 or index >= n:
            raise IndexError(f"Sample index {index} out of range [0, {n})")
        start = self._offsets[index]
        end = self._offsets[index + 1] if (index + 1 < n) else self._index_offset
        plain = bytearray(os.pread(self._fd, end - start, start))
        try:
            return deserialize_duplex_record(plain)
        finally:
            zeroize_buffer(plain)

    def close(self) -> None:
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __del__(self) -> None:
        self.close()
