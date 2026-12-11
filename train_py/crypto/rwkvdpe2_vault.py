"""Strict Zero-Trust `RWKVDPE2` Per-Record HKDF Vault & Domain-Separated Ephemeral Key Oracle.

Security Guarantees:
  1. Cryptographic OAEP Domain Separation + Session Allowlist (Closes `OP_UNWRAP_CKPT` Oracle Bug):
     - Dataset shard headers wrap `K_shard` with RSA-4096-OAEP-SHA256 label `b"RWKVDPE2_SHARD_MASTER_V2"`.
     - Checkpoint / morphed base-model headers wrap `K_ckpt` with label `b"RWKVPWE2_CKPT_DEK_V2"`.
     - `LocalKeyOracle` NEVER exports any `K_shard` over any opcode, and `OP_UNWRAP_CKPT` ONLY unwraps
       session-authorized `RWKVPWE2` digests (shard ciphertexts fail both allowlist lookup AND OpenSSL OAEP
       label verification!).
  2. Live Public-Key SPKI Pinning (`OP_GET_PUBKEY_PIN`):
     - `LocalKeyOracle` computes the authoritative SubjectPublicKeyInfo SHA-256 directly from local
       `private.pem` and serves it over `--oracle-fd`, so every remote trainer verifies `public.pem`
       before encrypting any checkpoint or Stage-3 hidden-state shard.
  3. Millisecond-0 `PR_SET_DUMPABLE=0` Bootstrap + Unnamed `socketpair()` (`0` Secrets in `os.environ`):
     - Spawns DDP rank processes via an inline C-level `prctl(PR_SET_DUMPABLE, 0)` + `RLIMIT_CORE=0`
       bootstrap BEFORE `import torch`, closing the multi-second startup ptrace/environ window.
  4. Zero Immutable Key Copies + Immediate `OPENSSL_cleanse`:
     - Ephemeral 44-byte `(K_{s,i}, N_{s,i})` subkeys and decrypted record buffers stay in mutable
       `bytearray`s and are wiped via `OPENSSL_cleanse` immediately after NumPy deserialization.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from train_py.data.vault_io import (
    OAEP_LABEL_CKPT_V2,
    OAEP_LABEL_SHARD_V2,
     _LIBCRYPTO,
    DuplexRecord,
    aes256_gcm_decrypt,
    aes256_gcm_encrypt,
    deserialize_duplex_record,
    harden_process_memory,
    load_evp_privkey_from_pem,
    rsa_unwrap_dek_with_evp_pkey,
    rsa_wrap_dek,
    serialize_duplex_record,
    try_mlock_bytearray,
    try_munlock_bytearray,
    zeroize_buffer,
)

ENC_SHARD_V2_MAGIC = b"RWKVDPE2"
ORACLE_PROTO_MAGIC = b"ZTOR"
PAD_BUCKET_BYTES = 16384  # 16 KB coarse length buckets

# Oracle binary wire opcodes (strictly separated by cryptographic key domain)
OP_BATCH_REC_KEYS = 1   # req: count(H) + count * (digest32 + uuid16 + rec_idx(<Q)); resp: count * (key32 + nonce12)
OP_UNWRAP_CKPT = 2      # req: wrapped_len(H) + wrapped_dek; resp: ckpt_dek[32] (ONLY session-allowlisted RWKVPWE2!)
OP_REGISTER_SHARD = 3   # req: wrapped_len(H) + wrapped_dek; resp: b"OK" (OAEP_LABEL_SHARD_V2 only; never returned)
OP_REGISTER_CKPT = 4    # req: wrapped_len(H) + wrapped_dek; resp: b"OK" (OAEP_LABEL_CKPT_V2 only; session-capped)
OP_GET_PUBKEY_PIN = 5   # req: empty; resp: 64-byte ASCII hex SPKI SHA-256 of authoritative public key
OP_ZYGOTE_READY = 6     # req: 32-byte challenge nonce; resp: b"UNLOCKED" after Post-Zygote ctime sandwich verification

MAX_BATCH_REC_KEYS_PER_RPC = 256

# Executes PR_SET_DUMPABLE=0 and RLIMIT_CORE=(0,0) in <2ms under Python `-I` isolated mode BEFORE `import torch`!
_ZERO_TRUST_WORKER_BOOTSTRAP = (
    "import ctypes, ctypes.util, resource, runpy, sys; "
    "resource.setrlimit(resource.RLIMIT_CORE, (0, 0)); "
    "libc = ctypes.CDLL(ctypes.util.find_library('c') or 'libc.so.6'); "
    "libc.prctl(ctypes.c_int(4), ctypes.c_ulong(0), 0, 0, 0); "
    "repo_root, mod = sys.argv[1], sys.argv[2]; "
    "sys.path.insert(0, repo_root); "
    "sys.argv = sys.argv[2:]; "
    "runpy.run_module(mod, run_name='__main__', alter_sys=True)"
)


def zeroize_bytearray(buf: Optional[bytearray]) -> None:
    """Overwrites mutable `bytearray` memory in-place via `OPENSSL_cleanse`."""
    zeroize_buffer(buf)


def hkdf_sha256(ikm: bytes | bytearray | memoryview, salt: bytes, info: bytes, length: int) -> bytearray:
    """RFC 5869 HKDF-SHA256 returning a mutable `bytearray` so callers can `zeroize_bytearray` after use."""
    if not salt:
        salt = b"\x00" * 32
    prk = bytearray(hmac.new(salt, ikm, hashlib.sha256).digest())
    out = bytearray()
    t = bytearray()
    counter = 1
    try:
        while len(out) < length:
            h = hmac.new(prk, t, hashlib.sha256)
            h.update(info)
            h.update(bytes([counter]))
            zeroize_bytearray(t)
            t = bytearray(h.digest())
            out.extend(t)
            counter += 1
        res = bytearray(out[:length])
        return res
    finally:
        zeroize_bytearray(prk)
        zeroize_bytearray(t)
        zeroize_bytearray(out)


def derive_dpe2_record_key_nonce(
    shard_master_key: bytes | bytearray,
    shard_uuid: bytes,
    logical_idx: int,
) -> Tuple[bytearray, bytes]:
    """Derives unique per-record `(32B AES-256 key, 12B GCM nonce)` via HKDF-SHA256."""
    info = b"RWKVDPE2_REC||" + struct.pack("<Q", int(logical_idx))
    km = hkdf_sha256(shard_master_key, shard_uuid, info, 44)
    rec_key = bytearray(km[:32])
    rec_nonce = bytes(km[32:44])
    zeroize_bytearray(km)
    return rec_key, rec_nonce


def build_dpe2_aad(shard_uuid: bytes, logical_idx: int, phys_offset: int, padded_len: int) -> bytes:
    return ENC_SHARD_V2_MAGIC + shard_uuid + struct.pack("<QQI", int(logical_idx), int(phys_offset), int(padded_len))


def pad_record_payload(raw_record: bytes | bytearray | memoryview, bucket_bytes: int = PAD_BUCKET_BYTES) -> bytearray:
    """Prefixes `<I` true byte length and pads with `os.urandom` to 16 KB bucket (+ random extra bucket jitter)."""
    raw_len = len(raw_record)
    needed = 4 + raw_len
    n_buckets = max(1, (needed + bucket_bytes - 1) // bucket_bytes)
    if (secrets.randbits(2) == 0) and needed < (8 << 20):
        n_buckets += 1
    padded_len = n_buckets * bucket_bytes
    out = bytearray(padded_len)
    struct.pack_into("<I", out, 0, raw_len)
    out[4 : 4 + raw_len] = raw_record
    pad_tail = padded_len - needed
    if pad_tail > 0:
        out[needed:] = os.urandom(pad_tail)
    return out


def unpad_record_payload(padded_plain: bytes | bytearray) -> bytearray:
    if len(padded_plain) < 4:
        raise ValueError("Corrupted RWKVDPE2 padded payload (< 4 bytes)")
    (true_len,) = struct.unpack_from("<I", padded_plain, 0)
    if true_len < 0 or 4 + true_len > len(padded_plain):
        raise ValueError(f"Corrupted RWKVDPE2 true_len={true_len} > padded={len(padded_plain)}")
    return bytearray(padded_plain[4 : 4 + true_len])


class DirectEncryptedShardWriterV2:
    """Writes Zero-Trust `RWKVDPE2` shards with domain-labeled RSA-OAEP, HKDF per-record keys & 16KB padding."""

    def __init__(
        self,
        out_enc_path: str | Path,
        pubkey_pem: str | Path,
        audio_feat_dim: int = 512,
        mimi_num_codebooks: int = 8,
        oracle_client: Optional["EphemeralOracleClient"] = None,
        expected_pubkey_sha256: str = "",
    ) -> None:
        self.out_path = Path(out_enc_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.audio_feat_dim = int(audio_feat_dim)
        self.mimi_num_codebooks = int(mimi_num_codebooks)
        self._shard_uuid = os.urandom(16)
        self._master_key = bytearray(os.urandom(32))
        try_mlock_bytearray(self._master_key)

        pin_fp = expected_pubkey_sha256
        if not pin_fp and oracle_client is not None:
            pin_fp = oracle_client.get_pinned_pubkey_sha256()

        self._wrapped_key = rsa_wrap_dek(
            pubkey_pem,
            self._master_key,
            oaep_label=OAEP_LABEL_SHARD_V2,
            expected_pubkey_sha256=pin_fp,
        )
        if oracle_client is not None:
            oracle_client.register_shard_wrapped_key(self._wrapped_key)
        self._buffered_plain: List[bytearray] = []
        self._closed = False

    @property
    def wrapped_key(self) -> bytes:
        return self._wrapped_key

    def write_record(self, rec: DuplexRecord) -> None:
        if self._closed:
            raise RuntimeError("DirectEncryptedShardWriterV2 is already closed")
        raw = serialize_duplex_record(rec)
        try:
            padded = pad_record_payload(raw, PAD_BUCKET_BYTES)
        finally:
            zeroize_bytearray(raw)
        self._buffered_plain.append(padded)

    def close(self) -> None:
        if self._closed:
            return
        num_samples = len(self._buffered_plain)
        phys_order = list(range(num_samples))
        sys_rng = secrets.SystemRandom()
        sys_rng.shuffle(phys_order)

        logical_offsets = [0] * num_samples
        logical_padded_lens = [0] * num_samples

        tmp_path = self.out_path.with_suffix(self.out_path.suffix + ".tmp")
        fd = os.open(str(tmp_path), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(b"\x00" * 64)
                f.write(self._wrapped_key)

                for logical_idx in phys_order:
                    padded_plain = self._buffered_plain[logical_idx]
                    padded_len = len(padded_plain)
                    phys_off = f.tell()

                    rec_key, rec_nonce = derive_dpe2_record_key_nonce(self._master_key, self._shard_uuid, logical_idx)
                    aad = build_dpe2_aad(self._shard_uuid, logical_idx, phys_off, padded_len)
                    try:
                        cipher, tag = aes256_gcm_encrypt(rec_key, rec_nonce, aad, padded_plain)
                    finally:
                        zeroize_bytearray(rec_key)
                        zeroize_bytearray(padded_plain)

                    f.write(cipher)
                    f.write(tag)
                    logical_offsets[logical_idx] = phys_off
                    logical_padded_lens[logical_idx] = padded_len

                index_offset = f.tell()
                idx_blob = b""
                if num_samples > 0:
                    idx_blob = struct.pack(f"<{num_samples}Q", *logical_offsets) + struct.pack(
                        f"<{num_samples}I", *logical_padded_lens
                    )
                    f.write(idx_blob)

                idx_digest8 = hashlib.sha256(self._shard_uuid + idx_blob).digest()[:8]
                hdr = struct.pack(
                    "<8sIIIIQQ16s8s",
                    ENC_SHARD_V2_MAGIC,
                    2,
                    self.audio_feat_dim,
                    self.mimi_num_codebooks,
                    len(self._wrapped_key),
                    num_samples,
                    index_offset,
                    self._shard_uuid,
                    idx_digest8,
                )
                assert len(hdr) == 64
                f.seek(0)
                f.write(hdr)
                f.flush()
            os.replace(tmp_path, self.out_path)
            os.chmod(self.out_path, 0o600)
        finally:
            for rem_buf in self._buffered_plain:
                zeroize_bytearray(rem_buf)
            self._buffered_plain.clear()
            zeroize_bytearray(self._master_key)
            try_munlock_bytearray(self._master_key)
            self._closed = True

    def __enter__(self) -> "DirectEncryptedShardWriterV2":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _recv_exact_into(sock_or_fd: socket.socket | int, n: int) -> bytearray:
    out = bytearray(n)
    mv = memoryview(out)
    got = 0
    if isinstance(sock_or_fd, int):
        while got < n:
            chunk = os.read(sock_or_fd, n - got)
            if not chunk:
                zeroize_bytearray(out)
                raise EOFError("Oracle stream closed unexpectedly")
            mv[got : got + len(chunk)] = chunk
            got += len(chunk)
    else:
        while got < n:
            r = sock_or_fd.recv_into(mv[got:], n - got)
            if r <= 0:
                zeroize_bytearray(out)
                raise EOFError("Oracle socket closed unexpectedly")
            got += r
    return out


def _send_all_fd(fd: int, data: bytes | bytearray | memoryview) -> None:
    mv = memoryview(data)
    sent = 0
    while sent < len(mv):
        w = os.write(fd, mv[sent:])
        if w <= 0:
            raise BrokenPipeError("Failed writing to oracle fd")
        sent += w


class EphemeralOracleClient:
    """Per-rank client over an unnamed inherited `socketpair` FD (`--oracle-fd`).

    Streams ephemeral 44-byte `(rec_key, rec_nonce)` tuples into mutable `bytearray`s and caches the
    authoritative `public.pem` SPKI SHA-256 pin from `LocalKeyOracle`.
    """

    def __init__(self, sock_fd: int) -> None:
        if sock_fd < 0:
            raise ValueError("Strict Zero-Trust Mode requires a valid --oracle-fd (>= 0)")
        harden_process_memory()
        self._sock = socket.fromfd(sock_fd, socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            os.close(sock_fd)
        except OSError:
            pass
        self._lock = threading.Lock()
        self._pinned_pubkey_sha256: str = ""

    def _rpc_mutable(self, opcode: int, payload: bytes | bytearray) -> bytearray:
        hdr = struct.pack("<4sBI", ORACLE_PROTO_MAGIC, opcode, len(payload))
        with self._lock:
            self._sock.sendall(hdr)
            if payload:
                self._sock.sendall(payload)
            resp_hdr = _recv_exact_into(self._sock, 9)
            magic, status, rlen = struct.unpack("<4sBI", resp_hdr)
            if magic != ORACLE_PROTO_MAGIC:
                raise RuntimeError("Corrupted oracle RPC header")
            body = _recv_exact_into(self._sock, rlen) if rlen > 0 else bytearray()
            if status != 0:
                msg = bytes(body).decode("utf-8", "replace")
                zeroize_bytearray(body)
                raise RuntimeError(f"KeyOracle rejected request (op={opcode}): {msg}")
            return body

    def get_pinned_pubkey_sha256(self) -> str:
        if not self._pinned_pubkey_sha256:
            resp = self._rpc_mutable(OP_GET_PUBKEY_PIN, b"")
            fp = bytes(resp).decode("ascii").strip().lower()
            zeroize_bytearray(resp)
            if len(fp) != 64:
                raise RuntimeError(f"Invalid SPKI SHA-256 pin from LocalKeyOracle: {fp!r}")
            self._pinned_pubkey_sha256 = fp
        return self._pinned_pubkey_sha256

    def fetch_record_keys(
        self,
        requests: Sequence[Tuple[bytes, bytes, int]],
    ) -> List[Tuple[bytearray, bytes]]:
        if not requests:
            return []
        out: List[Tuple[bytearray, bytes]] = []
        for off_s in range(0, len(requests), MAX_BATCH_REC_KEYS_PER_RPC):
            chunk = requests[off_s : off_s + MAX_BATCH_REC_KEYS_PER_RPC]
            parts = [struct.pack("<H", len(chunk))]
            for digest32, uuid16, idx in chunk:
                parts.append(digest32 + uuid16 + struct.pack("<Q", int(idx)))
            resp = self._rpc_mutable(OP_BATCH_REC_KEYS, b"".join(parts))
            try:
                if len(resp) != len(chunk) * 44:
                    raise RuntimeError(f"Oracle batch size mismatch: {len(resp)} != {len(chunk) * 44}")
                for i in range(len(chunk)):
                    off = i * 44
                    rk = bytearray(resp[off : off + 32])
                    rn = bytes(resp[off + 32 : off + 44])
                    out.append((rk, rn))
            finally:
                zeroize_bytearray(resp)
        return out

    def unwrap_ckpt_dek(self, wrapped_dek: bytes) -> bytearray:
        payload = struct.pack("<H", len(wrapped_dek)) + wrapped_dek
        resp = self._rpc_mutable(OP_UNWRAP_CKPT, payload)
        if len(resp) != 32:
            zeroize_bytearray(resp)
            raise RuntimeError("Invalid unwrapped checkpoint DEK size from oracle")
        try_mlock_bytearray(resp)
        return resp

    def register_shard_wrapped_key(self, wrapped_dek: bytes) -> None:
        payload = struct.pack("<H", len(wrapped_dek)) + wrapped_dek
        resp = self._rpc_mutable(OP_REGISTER_SHARD, payload)
        zeroize_bytearray(resp)

    def register_ckpt_wrapped_key(self, wrapped_dek: bytes) -> None:
        payload = struct.pack("<H", len(wrapped_dek)) + wrapped_dek
        resp = self._rpc_mutable(OP_REGISTER_CKPT, payload)
        zeroize_bytearray(resp)

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


class RemoteOracleMultiplexer:
    """Runs inside the remote coordinator (`PR_SET_DUMPABLE=0`), multiplexing unnamed GPU `socketpair`s over SSH stdio.

    Holds ZERO persistent keys in memory and cleanses every transient RPC buffer immediately after forwarding.
    """

    def __init__(
        self,
        upstream_in_fd: int,
        upstream_out_fd: int,
        local_handler=None,
    ) -> None:
        harden_process_memory()
        self._in_fd = upstream_in_fd
        self._out_fd = upstream_out_fd
        self._local_handler = local_handler
        self._upstream_lock = threading.Lock()
        self._parent_socks: List[socket.socket] = []
        self._threads: List[threading.Thread] = []
        self._closed = False

    def create_worker_socketpair(self) -> int:
        parent_s, child_s = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(parent_s.fileno(), False)
        child_fd = os.dup(child_s.fileno())
        child_s.close()
        os.set_inheritable(child_fd, True)

        self._parent_socks.append(parent_s)
        t = threading.Thread(target=self._serve_worker, args=(parent_s,), daemon=True)
        t.start()
        self._threads.append(t)
        return child_fd

    def _forward_upstream(self, opcode: int, payload: bytearray) -> Tuple[int, bytearray]:
        if self._local_handler is not None:
            st, rb = self._local_handler(opcode, payload)
            return st, (rb if isinstance(rb, bytearray) else bytearray(rb))
        req_hdr = struct.pack("<4sBI", ORACLE_PROTO_MAGIC, opcode, len(payload))
        with self._upstream_lock:
            _send_all_fd(self._out_fd, req_hdr)
            if payload:
                _send_all_fd(self._out_fd, payload)
            rhdr = _recv_exact_into(self._in_fd, 9)
            magic, status, rlen = struct.unpack("<4sBI", rhdr)
            if magic != ORACLE_PROTO_MAGIC:
                raise RuntimeError(f"Invalid upstream LocalKeyOracle magic: {magic!r}")
            rbody = _recv_exact_into(self._in_fd, rlen) if rlen > 0 else bytearray()
            return status, rbody

    def _serve_worker(self, conn: socket.socket) -> None:
        while not self._closed:
            try:
                hdr = _recv_exact_into(conn, 9)
            except (EOFError, OSError):
                break
            magic, opcode, plen = struct.unpack("<4sBI", hdr)
            if magic != ORACLE_PROTO_MAGIC:
                break
            payload: Optional[bytearray] = None
            resp: Optional[bytearray] = None
            try:
                payload = _recv_exact_into(conn, plen) if plen > 0 else bytearray()
                status, resp = self._forward_upstream(opcode, payload)
            except Exception as exc:
                status = 1
                resp = bytearray(str(exc).encode("utf-8")[:512])
            finally:
                if payload is not None:
                    zeroize_bytearray(payload)
            try:
                assert resp is not None
                conn.sendall(struct.pack("<4sBI", ORACLE_PROTO_MAGIC, status, len(resp)))
                if resp:
                    conn.sendall(resp)
            except OSError:
                break
            finally:
                if resp is not None:
                    zeroize_bytearray(resp)
        try:
            conn.close()
        except OSError:
            pass

    def close_parent_endpoints_in_child(self) -> None:
        """Closes parent-side worker sockets inside a `fork()`ed DDP worker child."""
        for s in self._parent_socks:
            try:
                s.close()
            except OSError:
                pass
        self._parent_socks.clear()

    def close(self) -> None:
        self._closed = True
        for s in self._parent_socks:
            try:
                s.close()
            except OSError:
                pass


class LocalKeyOracle:
    """Runs EXCLUSIVELY on your LOCAL trusted workstation where `private.pem` lives.

    Enforces strict cryptographic domain separation:
      - `_shard_keys`: unwrapped ONLY with `OAEP_LABEL_SHARD_V2`; NEVER exported over any RPC!
      - `_allowed_ckpt_deks`: unwrapped ONLY with `OAEP_LABEL_CKPT_V2` and session-allowlisted.
    """

    def __init__(
        self,
        privkey_pem: str | Path,
        passin: str = "",
        max_registered_shards: int = 2048,
        max_registered_ckpts: int = 256,
        max_rec_key_queries: int = 50_000_000,
        require_zygote_attestation: bool = False,
        expected_challenge_nonce: bytes = b"",
        post_zygote_verify_cb=None,
    ) -> None:
        harden_process_memory()
        self.privkey_pem = Path(privkey_pem).expanduser()
        self._priv_pkey, self.pubkey_spki_sha256 = load_evp_privkey_from_pem(self.privkey_pem, passin=passin)
        self._shard_keys: Dict[bytes, bytearray] = {}
        self._allowed_ckpt_deks: Dict[bytes, bytearray] = {}
        self._registered_shards = 0
        self._registered_ckpts = 0
        self._rec_key_queries = 0
        self._max_registered_shards = int(max_registered_shards)
        self._max_registered_ckpts = int(max_registered_ckpts)
        self._max_rec_key_queries = int(max_rec_key_queries)
        self._unlocked = not bool(require_zygote_attestation)
        self._expected_nonce = bytes(expected_challenge_nonce)
        self._post_zygote_verify_cb = post_zygote_verify_cb
        self._lock = threading.Lock()

    def close(self) -> None:
        with self._lock:
            for buf in self._shard_keys.values():
                zeroize_bytearray(buf)
                try_munlock_bytearray(buf)
            self._shard_keys.clear()
            for buf in self._allowed_ckpt_deks.values():
                zeroize_bytearray(buf)
                try_munlock_bytearray(buf)
            self._allowed_ckpt_deks.clear()
            if self._priv_pkey:
                _LIBCRYPTO.EVP_PKEY_free(self._priv_pkey)
                self._priv_pkey = 0

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _register_shard_blob(self, wrapped_dek: bytes, count_against_session_cap: bool) -> None:
        digest = hashlib.sha256(wrapped_dek).digest()
        with self._lock:
            if digest in self._shard_keys:
                return
            if digest in self._allowed_ckpt_deks:
                raise RuntimeError("Domain collision: wrapped blob already registered as CKPT")
            if count_against_session_cap and self._registered_shards >= self._max_registered_shards:
                raise RuntimeError("Session shard registration quota exceeded")
        dek = rsa_unwrap_dek_with_evp_pkey(self._priv_pkey, wrapped_dek, oaep_label=OAEP_LABEL_SHARD_V2)
        with self._lock:
            self._shard_keys[digest] = dek
            if count_against_session_cap:
                self._registered_shards += 1

    def _register_ckpt_blob(self, wrapped_dek: bytes, count_against_session_cap: bool) -> None:
        digest = hashlib.sha256(wrapped_dek).digest()
        with self._lock:
            if digest in self._allowed_ckpt_deks:
                return
            if digest in self._shard_keys:
                raise RuntimeError("SECURITY ALERT: Attempted to register a SHARD key as a CKPT key!")
            if count_against_session_cap and self._registered_ckpts >= self._max_registered_ckpts:
                raise RuntimeError("Session checkpoint registration quota exceeded")
        dek = rsa_unwrap_dek_with_evp_pkey(self._priv_pkey, wrapped_dek, oaep_label=OAEP_LABEL_CKPT_V2)
        with self._lock:
            self._allowed_ckpt_deks[digest] = dek
            if count_against_session_cap:
                self._registered_ckpts += 1

    def preload_wrapped_blobs(self, wrapped_blobs: Sequence[Tuple[str, bytes]]) -> Tuple[int, int]:
        """Pre-authorizes local-approved remote headers (`("shard"|"ckpt", wrapped_bytes)`) before training."""
        for kind, wb in wrapped_blobs:
            if kind == "shard":
                self._register_shard_blob(wb, count_against_session_cap=False)
            elif kind == "ckpt":
                self._register_ckpt_blob(wb, count_against_session_cap=False)
            else:
                raise ValueError(f"Unknown preloaded header domain {kind!r}")
        with self._lock:
            return len(self._shard_keys), len(self._allowed_ckpt_deks)

    def handle_rpc(self, opcode: int, payload: bytes | bytearray) -> Tuple[int, bytearray]:
        try:
            if opcode == OP_ZYGOTE_READY:
                with self._lock:
                    if self._unlocked:
                        return 0, bytearray(b"UNLOCKED")
                    if self._expected_nonce and bytes(payload) != self._expected_nonce:
                        raise RuntimeError("SECURITY ALERT: Zygote attestation challenge nonce mismatch!")
                if self._post_zygote_verify_cb is not None:
                    self._post_zygote_verify_cb()
                with self._lock:
                    self._unlocked = True
                return 0, bytearray(b"UNLOCKED")

            with self._lock:
                is_unlocked = self._unlocked
            if not is_unlocked:
                raise RuntimeError(
                    "SECURITY ALERT: LocalKeyOracle is LOCKED pending Post-Zygote st_ctime_ns sandwich verification!"
                )

            if opcode == OP_GET_PUBKEY_PIN:
                return 0, bytearray(self.pubkey_spki_sha256.encode("ascii"))

            if opcode == OP_BATCH_REC_KEYS:
                if len(payload) < 2:
                    raise ValueError("Truncated OP_BATCH_REC_KEYS payload")
                (count,) = struct.unpack_from("<H", payload, 0)
                if count > MAX_BATCH_REC_KEYS_PER_RPC or len(payload) != 2 + count * 56:
                    raise ValueError(f"Invalid OP_BATCH_REC_KEYS batch count={count}")
                with self._lock:
                    if self._rec_key_queries + count > self._max_rec_key_queries:
                        raise RuntimeError("Session record-key query quota exceeded")
                    self._rec_key_queries += count

                off = 2
                out = bytearray(count * 44)
                for i in range(count):
                    digest32 = bytes(payload[off : off + 32])
                    uuid16 = bytes(payload[off + 32 : off + 48])
                    (rec_idx,) = struct.unpack_from("<Q", payload, off + 48)
                    off += 56
                    with self._lock:
                        k_shard = self._shard_keys.get(digest32)
                    if k_shard is None:
                        zeroize_bytearray(out)
                        raise KeyError(f"Unauthorized or unknown shard key digest {digest32.hex()[:16]}")
                    rk, rn = derive_dpe2_record_key_nonce(k_shard, uuid16, rec_idx)
                    out[i * 44 : i * 44 + 32] = rk
                    out[i * 44 + 32 : i * 44 + 44] = rn
                    zeroize_bytearray(rk)
                return 0, out

            if opcode == OP_UNWRAP_CKPT:
                if len(payload) < 2:
                    raise ValueError("Truncated OP_UNWRAP_CKPT payload")
                (wlen,) = struct.unpack_from("<H", payload, 0)
                if len(payload) != 2 + wlen:
                    raise ValueError("Malformed OP_UNWRAP_CKPT length")
                wrapped = bytes(payload[2 : 2 + wlen])
                digest = hashlib.sha256(wrapped).digest()
                with self._lock:
                    if digest in self._shard_keys:
                        raise RuntimeError(
                            "SECURITY ALERT: Server attempted cross-domain unwrap of a SHARD master key via OP_UNWRAP_CKPT!"
                        )
                    allowed_dek = self._allowed_ckpt_deks.get(digest)
                    if allowed_dek is None:
                        raise RuntimeError(
                            f"SECURITY ALERT: Refusing to unwrap unauthorized checkpoint digest {digest.hex()[:16]}!"
                        )
                    out_dek = bytearray(allowed_dek)
                return 0, out_dek

            if opcode == OP_REGISTER_SHARD:
                (wlen,) = struct.unpack_from("<H", payload, 0)
                if len(payload) != 2 + wlen:
                    raise ValueError("Malformed OP_REGISTER_SHARD length")
                self._register_shard_blob(bytes(payload[2 : 2 + wlen]), count_against_session_cap=True)
                return 0, bytearray(b"OK")

            if opcode == OP_REGISTER_CKPT:
                (wlen,) = struct.unpack_from("<H", payload, 0)
                if len(payload) != 2 + wlen:
                    raise ValueError("Malformed OP_REGISTER_CKPT length")
                self._register_ckpt_blob(bytes(payload[2 : 2 + wlen]), count_against_session_cap=True)
                return 0, bytearray(b"OK")

            return 1, bytearray(f"Unknown opcode {opcode}".encode("utf-8"))
        except Exception as exc:
            return 1, bytearray(str(exc).encode("utf-8")[:512])

    def serve_pipe_forever(self, in_fd: int, out_fd: int) -> None:
        """Serves binary `ZTOR` requests from remote `RemoteOracleMultiplexer` over SSH pipes until EOF."""
        while True:
            try:
                hdr = _recv_exact_into(in_fd, 9)
            except EOFError:
                break
            magic, opcode, plen = struct.unpack("<4sBI", hdr)
            if magic != ORACLE_PROTO_MAGIC:
                raise RuntimeError(f"Stream framing error on SSH oracle pipe (got {magic!r})")
            payload = _recv_exact_into(in_fd, plen) if plen > 0 else bytearray()
            resp: Optional[bytearray] = None
            try:
                status, resp = self.handle_rpc(opcode, payload)
                _send_all_fd(out_fd, struct.pack("<4sBI", ORACLE_PROTO_MAGIC, status, len(resp)))
                if resp:
                    _send_all_fd(out_fd, resp)
            finally:
                zeroize_bytearray(payload)
                if resp is not None:
                    zeroize_bytearray(resp)


class RandomAccessShardReaderV2:
    """O(1) `os.pread` reader for Zero-Trust `RWKVDPE2` shards with zero-copy mutable subkey wiping."""

    def __init__(
        self,
        path: str | Path,
        oracle_client: EphemeralOracleClient,
    ) -> None:
        self.path = Path(path)
        self._oracle = oracle_client
        self._fd = os.open(str(self.path), os.O_RDONLY)
        hdr = os.pread(self._fd, 64, 0)
        if len(hdr) != 64 or hdr[:8] != ENC_SHARD_V2_MAGIC:
            os.close(self._fd)
            raise ValueError(f"Invalid RWKVDPE2 header in {self.path} (legacy/plaintext shards are forbidden)")
        (
            _,
            version,
            self.audio_feat_dim,
            self.mimi_num_codebooks,
            wrapped_len,
            num_samples,
            index_offset,
            self.shard_uuid,
            idx_digest8,
        ) = struct.unpack("<8sIIIIQQ16s8s", hdr)
        if version != 2:
            os.close(self._fd)
            raise ValueError(f"Unsupported RWKVDPE2 version {version}")

        self.wrapped_key = os.pread(self._fd, wrapped_len, 64)
        self.key_digest = hashlib.sha256(self.wrapped_key).digest()
        idx_bytes = os.pread(self._fd, num_samples * 12, index_offset)
        calc_digest8 = hashlib.sha256(self.shard_uuid + idx_bytes).digest()[:8]
        if calc_digest8 != idx_digest8:
            os.close(self._fd)
            raise RuntimeError(f"RWKVDPE2 index table integrity check FAILED on {self.path}")

        self._offsets = list(struct.unpack_from(f"<{num_samples}Q", idx_bytes, 0))
        self._padded_lens = list(struct.unpack_from(f"<{num_samples}I", idx_bytes, num_samples * 8))
        self._prefetched: Dict[int, Tuple[bytearray, bytes]] = {}

    def __len__(self) -> int:
        return len(self._offsets)

    def store_prefetched_key(self, idx: int, rec_key: bytearray, rec_nonce: bytes) -> None:
        old = self._prefetched.pop(idx, None)
        if old is not None:
            zeroize_bytearray(old[0])
        self._prefetched[idx] = (rec_key, rec_nonce)

    def read_record(self, idx: int) -> DuplexRecord:
        if idx < 0 or idx >= len(self._offsets):
            raise IndexError(f"Record index {idx} out of range [0, {len(self._offsets)})")
        key_pair = self._prefetched.pop(idx, None)
        if key_pair is None:
            key_pair = self._oracle.fetch_record_keys([(self.key_digest, self.shard_uuid, idx)])[0]
        rec_key, rec_nonce = key_pair

        off = self._offsets[idx]
        padded_len = self._padded_lens[idx]
        blob = os.pread(self._fd, padded_len + 16, off)
        if len(blob) != padded_len + 16:
            zeroize_bytearray(rec_key)
            raise RuntimeError(f"Truncated RWKVDPE2 ciphertext record {idx} in {self.path}")
        aad = build_dpe2_aad(self.shard_uuid, idx, off, padded_len)
        padded_plain: Optional[bytearray] = None
        raw_rec: Optional[bytearray] = None
        try:
            mv_blob = memoryview(blob)
            padded_plain = aes256_gcm_decrypt(rec_key, rec_nonce, aad, mv_blob[:padded_len], mv_blob[padded_len:])
            raw_rec = unpad_record_payload(padded_plain)
            return deserialize_duplex_record(raw_rec)
        finally:
            zeroize_bytearray(rec_key)
            if padded_plain is not None:
                zeroize_bytearray(padded_plain)
            if raw_rec is not None:
                zeroize_bytearray(raw_rec)

    def close(self) -> None:
        for rk, _ in self._prefetched.values():
            zeroize_bytearray(rk)
        self._prefetched.clear()
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1


_STRIPPED_ENV_PREFIXES = ("RWKV_VAULT", "LD_PRELOAD", "PYTHONINSPECT", "PYTHONSTARTUP")


def spawn_zero_env_ddp_workers(
    nproc: int,
    master_port: int,
    module: str,
    module_args: Sequence[str],
    multiplexer: RemoteOracleMultiplexer,
) -> int:
    """Spawns `nproc` DDP ranks via Pre-CUDA Zygote `os.fork()` when active (or `-I` isolated fallback)."""
    from train_py.crypto.remote_zygote import fork_zygote_ddp_workers, is_zygote_active

    if is_zygote_active():
        return fork_zygote_ddp_workers(
            nproc=nproc,
            master_port=master_port,
            module=module,
            module_args=module_args,
            multiplexer=multiplexer,
        )

    procs: List[subprocess.Popen] = []
    repo_root = str(Path(__file__).resolve().parents[2])
    shm_base = "/dev/shm" if Path("/dev/shm").is_dir() else None
    ephemeral_jit_dir = tempfile.mkdtemp(prefix=".zt_jit_", dir=shm_base)
    os.chmod(ephemeral_jit_dir, 0o700)

    base_env = {
        k: v
        for k, v in os.environ.items()
        if not any(k.startswith(pref) for pref in _STRIPPED_ENV_PREFIXES) and not k.startswith("PYTHON")
    }
    base_env["MASTER_ADDR"] = "127.0.0.1"
    base_env["MASTER_PORT"] = str(master_port)
    base_env["WORLD_SIZE"] = str(nproc)
    base_env["TRITON_CACHE_DIR"] = os.path.join(ephemeral_jit_dir, "triton")
    base_env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(ephemeral_jit_dir, "inductor")
    base_env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    base_env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")

    try:
        for rank in range(nproc):
            cfd = multiplexer.create_worker_socketpair()
            env = dict(base_env)
            env["RANK"] = str(rank)
            env["LOCAL_RANK"] = str(rank)
            cmd = [
                sys.executable,
                "-I",
                "-c",
                _ZERO_TRUST_WORKER_BOOTSTRAP,
                repo_root,
                module,
                "--oracle-fd",
                str(cfd),
                *module_args,
            ]
            p = subprocess.Popen(cmd, env=env, pass_fds=(cfd,), close_fds=True)
            os.close(cfd)
            procs.append(p)

        exit_codes = [p.wait() for p in procs]
        for code in exit_codes:
            if code != 0:
                return code
        return 0
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
        shutil.rmtree(ephemeral_jit_dir, ignore_errors=True)
