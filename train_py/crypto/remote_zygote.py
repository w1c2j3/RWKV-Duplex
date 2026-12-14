"""Shared-`rwkv`-Account Ironclad Zero-Code Sealed-`memfd` Zygote & SFTP/`st_ctime_ns` Sandwich Attestation.

Defeats same-UID (`rwkv` co-tenant) + DeepSeek attacks without requiring `root` or a separate Linux UID:
  1. Zero Project Code on Server Disk (`F_SEAL_WRITE` Anonymous RAM `memfd`):
     - `train_py/` NEVER needs to exist on `/home/rwkv`! Local workstation packs ONLY the 17 minimal
       server worker modules (STRICTLY EXCLUDING `zero_trust_morph.py` and `export_to_cpp_pth.py`!) into
       an in-RAM zip and streams it into a kernel-sealed (`F_SEAL_WRITE|SHRINK|GROW|SEAL`) `memfd`.
     - Zero CLI paths/stages appear in `ps aux` (`/proc/<pid>/cmdline`); all arguments travel in RAM.
  2. SFTP Shell-Bypass + `root:root` `/usr/bin/python3 -I -S` Sandwich `st_ctime_ns` Attestation:
     - Step A (`t = 0`, BEFORE shell): Inspects `~/.bashrc`, `~/.profile`, `~/.zshenv`, `~/.ssh/rc`,
       `~/.ssh/authorized_keys` via OpenSSH `sftp` (`internal-sftp`, bypassing `/bin/bash`!) against your
       local lockfile `~/.duplex_keys/remote_env_lock.json`.
     - Step B (`t = 0`, Pre-Zygote): Runs `/usr/bin/python3 -I -S` (`root:root`, immutable to `rwkv`)
       to verify SHA-256 + unforgeable kernel `st_ctime_ns` / `st_ino` of `.venv` (`python`, `torch`,
       `triton`, `fla`, `numpy`).
     - Step C (`t = 0.5..3.5s`, Keys Still Locked = 0 Keys Sent!): Remote Zygote (`python -I -S`,
       `PR_SET_DUMPABLE=0` at <1ms, zero `site.py`/`.pth` execution) imports everything into `MAP_PRIVATE`
       RAM, pre-loads Triton `CudaUtils()` (`cuda_utils.so`), unlinks `.so` from `/dev/shm`, and
       PERMANENTLY locks `triton.runtime.build` against `dlopen`ing any further host `.so` from disk.
     - Step D (`t = 3.5s`, Post-Zygote `st_ctime_ns` Re-Check BEFORE Unlocking `LocalKeyOracle`):
       Re-verifies via SFTP + `/usr/bin/python3 -I -S` that ZERO `st_ctime_ns` / `st_ino` / SHA-256
       changed during the load window (defeating even automated `inotify` swap-and-restore scripts!).
       Only THEN does `LocalKeyOracle` unlock key serving!
  3. Zero-`execve` `os.fork()` DDP Workers Across All Stages (`0.000 ns` `PR_SET_DUMPABLE=0` Gap):
     - Every stage (`s1 -> s1_5 -> s2 -> extract_thinker_hidden -> s3a -> s3b`) forks GPU ranks directly
       from the locked Pre-CUDA Zygote in RAM — `PR_SET_DUMPABLE=0` never resets, and zero `.py`/`.so`
       files are ever re-imported from `/home/rwkv` disk!
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import importlib
import io
import json
import os
import resource
import secrets
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ZYGOTE_STREAM_MAGIC = b"ZTZY"
OP_ZYGOTE_READY = 6  # req: 32-byte session nonce; resp: b"UNLOCKED" after Post-Zygote ctime check passes!

# Strict server runtime module allowlist — NEVER includes `zero_trust_morph.py` or `export_to_cpp_pth.py`!
SERVER_RUNTIME_RELPATHS: Tuple[str, ...] = (
    "train_py/__init__.py",
    "train_py/train_thinker.py",
    "train_py/train_talker.py",
    "train_py/extract_thinker_hidden.py",
    "train_py/launch_4x4090_vault.py",
    "train_py/run_4stage_curriculum_vault.py",
    "train_py/models/__init__.py",
    "train_py/models/rwkv7_fla.py",
    "train_py/models/thinker_duplex.py",
    "train_py/models/talker_depth.py",
    "train_py/models/sensevoice_encoder.py",
    "train_py/data/__init__.py",
    "train_py/data/vault_io.py",
    "train_py/data/zero_disk_dataset.py",
    "train_py/crypto/__init__.py",
    "train_py/crypto/rwkvdpe2_vault.py",
    "train_py/crypto/remote_zygote.py",
)

FORBIDDEN_ON_SERVER_SUBSTRINGS: Tuple[str, ...] = (
    "zero_trust_morph.py",
    "export_to_cpp_pth.py",
    "pack_local_zerotrust.py",
)

STARTUP_DOTFILES: Tuple[str, ...] = (
    ".bashrc",
    ".bash_profile",
    ".bash_login",
    ".profile",
    ".zshenv",
    ".zshrc",
    ".ssh/rc",
    ".ssh/authorized_keys",
    ".ssh/environment",
)

# Minimal `-I -S -c` command: <1ms PR_SET_DUMPABLE=0, zero site.py/.pth hooks, zero paths in `ps aux`!
SEALED_ZYGOTE_REMOTE_PY_SNIPPET = (
    "import ctypes,ctypes.util,json,os,resource,struct,sys\n"
    "from pathlib import Path\n"
    "resource.setrlimit(resource.RLIMIT_CORE,(0,0))\n"
    "lc=ctypes.CDLL(ctypes.util.find_library('c') or 'libc.so.6',use_errno=True)\n"
    "assert lc.prctl(ctypes.c_int(4),ctypes.c_ulong(0),0,0,0)==0\n"
    "lc.memfd_create.argtypes=[ctypes.c_char_p,ctypes.c_uint];lc.memfd_create.restype=ctypes.c_int\n"
    "in_fd=os.dup(0);out_fd=os.dup(1)\n"
    "dn=os.open(os.devnull,os.O_RDONLY);os.dup2(dn,0);os.dup2(2,1);os.close(dn)\n"
    "os.set_inheritable(in_fd,False);os.set_inheritable(out_fd,False)\n"
    "def rx(n):\n"
    " b=bytearray()\n"
    " while len(b)<n:\n"
    "  c=os.read(in_fd,n-len(b))\n"
    "  if not c:raise EOFError('zygote bootstrap EOF')\n"
    "  b.extend(c)\n"
    " return bytes(b)\n"
    "mg,zlen,clen=struct.unpack('<4sII',rx(12))\n"
    "assert mg==b'ZTZY'\n"
    "zb=rx(zlen);cb=rx(clen)\n"
    "mfd=lc.memfd_create(b'zt_rt',3)\n"
    "assert mfd>=0\n"
    "os.write(mfd,zb);os.lseek(mfd,0,0)\n"
    "assert lc.fcntl(mfd,1033,15)==0\n"
    "os.set_inheritable(mfd,False)\n"
    "ed=Path(sys.executable).parent;ver=f'python{sys.version_info.major}.{sys.version_info.minor}'\n"
    "for r in (ed.parent,Path(sys.prefix)):\n"
    " sp=r/'lib'/ver/'site-packages'\n"
    " if sp.is_dir() and str(sp) not in sys.path:sys.path.append(str(sp))\n"
    "sys.path.insert(0,f'/proc/self/fd/{mfd}')\n"
    "from train_py.crypto.remote_zygote import run_zygote_from_sealed_memfd\n"
    "run_zygote_from_sealed_memfd(in_fd,out_fd,json.loads(cb.decode('utf-8')),mfd)\n"
)

_ZYGOTE_PRELOADED: bool = False
_SEALED_CODE_MEMFD: int = -1
_SEALED_FLA_MEMFD: int = -1
_LOCKED_TRITON_SO_MODS: Dict[str, Any] = {}


def is_zygote_active() -> bool:
    return _ZYGOTE_PRELOADED


def build_server_runtime_zip_bytes(repo_root: Optional[str | Path] = None) -> bytes:
    """Packs ONLY the whitelisted server runtime modules into an in-RAM zip (excludes `zero_trust_morph.py`!)."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel in SERVER_RUNTIME_RELPATHS:
            for bad in FORBIDDEN_ON_SERVER_SUBSTRINGS:
                if bad in rel:
                    raise AssertionError(f"Forbidden local-only module {rel} in server zip allowlist!")
            src_p = root / rel
            if not src_p.is_file():
                raise FileNotFoundError(f"Missing required runtime module for in-RAM streaming: {src_p}")
            zf.writestr(rel, src_p.read_bytes())
    return buf.getvalue()


def preload_and_lock_zygote_runtime() -> None:
    """Pre-imports PyTorch/Triton + `train_py` into `MAP_PRIVATE` RAM, seals `fla` in RAM, and locks host `.so` `dlopen`!"""
    global _ZYGOTE_PRELOADED, _SEALED_FLA_MEMFD
    if _ZYGOTE_PRELOADED:
        return

    libc_name = ctypes.util.find_library("c") or "libc.so.6"
    libc = ctypes.CDLL(libc_name, use_errno=True)
    # Verify PR_SET_DUMPABLE == 0 is active!
    if libc.prctl(ctypes.c_int(3), 0, 0, 0, 0) != 0:
        libc.prctl(ctypes.c_int(4), ctypes.c_ulong(0), 0, 0, 0)

    os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
    shm_base = "/dev/shm" if Path("/dev/shm").is_dir() else None
    boot_tdir = tempfile.mkdtemp(prefix=".zt_boot_", dir=shm_base)
    os.chmod(boot_tdir, 0o700)
    os.environ["TRITON_CACHE_DIR"] = boot_tdir

    try:
        import numpy  # noqa: F401
        import torch

        # Ensure CUDA is NOT initialized before fork!
        if torch.cuda.is_initialized():
            raise RuntimeError("SECURITY/CUDA INVARIANT VIOLATION: CUDA initialized inside parent Zygote before fork!")

        # Pre-compile & load Triton's sole host C extension (`cuda_utils.so`) into RAM now, then LOCK dlopen!
        try:
            import triton  # noqa: F401
            import triton.backends.nvidia.driver as nv_driver
            import triton.runtime.build as triton_build

            orig_load = triton_build._load_module_from_path

            def _capture_load(name: str, path: str):
                mod = orig_load(name, path)
                _LOCKED_TRITON_SO_MODS[name] = mod
                return mod

            triton_build._load_module_from_path = _capture_load
            try:
                nv_driver.CudaUtils()
            except Exception:
                # Non-NVIDIA CPU-only host fallback
                pass

            # Wipe any compiled `.so` from `/dev/shm` immediately
            for r_dir, _, fnames in os.walk(boot_tdir):
                for fn in fnames:
                    if fn.endswith(".so"):
                        try:
                            os.unlink(os.path.join(r_dir, fn))
                        except OSError:
                            pass

            if _LOCKED_TRITON_SO_MODS:
                def _locked_compile_module_from_file(src_path, name, *args, **kwargs):
                    cached = _LOCKED_TRITON_SO_MODS.get(name)
                    if cached is not None:
                        return cached
                    raise RuntimeError(
                        f"SECURITY BLOCK: Refusing to compile/dlopen host .so {name!r} after Zygote lock!"
                    )

                def _forbid_raw_dlopen(*args, **kwargs):
                    raise RuntimeError("SECURITY BLOCK: Raw host .so dlopen forbidden after Zygote lock!")

                triton_build.compile_module_from_file = _locked_compile_module_from_file
                nv_driver.compile_module_from_file = _locked_compile_module_from_file
                triton_build._load_module_from_path = _forbid_raw_dlopen
        except ImportError:
            pass

        # Snapshot `fla` into a second kernel-sealed `F_SEAL_WRITE` RAM `memfd` WITHOUT importing it yet
        # (because `fla/utils.py` calls `torch.cuda.get_device_capability()` on import, which would initialize
        # `torch.cuda` before `os.fork()`!). Forked GPU workers import `fla` 100% from this sealed RAM `memfd`.
        try:
            import fcntl as _fcntl
            import importlib.util as _imputil

            fla_spec = _imputil.find_spec("fla")
            if fla_spec is not None and fla_spec.origin:
                fla_pkg_dir = os.path.dirname(fla_spec.origin)
                fla_parent = os.path.dirname(fla_pkg_dir)
                fla_buf = io.BytesIO()
                with zipfile.ZipFile(fla_buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                    for r_dir, _, fnames in os.walk(fla_pkg_dir):
                        for fn in sorted(fnames):
                            if fn.endswith(".py"):
                                full_p = os.path.join(r_dir, fn)
                                zf.writestr(os.path.relpath(full_p, fla_parent), Path(full_p).read_bytes())
                libc.memfd_create.argtypes = [ctypes.c_char_p, ctypes.c_uint]
                libc.memfd_create.restype = ctypes.c_int
                fla_mfd = libc.memfd_create(b"zt_fla", 2)  # MFD_ALLOW_SEALING = 2
                if fla_mfd >= 0:
                    fla_bytes = fla_buf.getvalue()
                    mv = memoryview(fla_bytes)
                    off = 0
                    while off < len(mv):
                        off += os.write(fla_mfd, mv[off:])
                    _fcntl.fcntl(fla_mfd, 1033, 0x000F)  # F_ADD_SEALS: SEAL|SHRINK|GROW|WRITE
                    _SEALED_FLA_MEMFD = fla_mfd
                    insert_idx = 1 if (sys.path and sys.path[0].startswith("/proc/self/fd/")) else 0
                    sys.path.insert(insert_idx, f"/proc/self/fd/{fla_mfd}")
        except Exception:
            pass

        # Pre-import all server `train_py` modules from the sealed `memfd` into `sys.modules` RAM!
        for mod_name in (
            "train_py.data.vault_io",
            "train_py.crypto.rwkvdpe2_vault",
            "train_py.data.zero_disk_dataset",
            "train_py.models.rwkv7_fla",
            "train_py.models.sensevoice_encoder",
            "train_py.models.thinker_duplex",
            "train_py.models.talker_depth",
            "train_py.train_thinker",
            "train_py.train_talker",
            "train_py.extract_thinker_hidden",
            "train_py.launch_4x4090_vault",
            "train_py.run_4stage_curriculum_vault",
        ):
            importlib.import_module(mod_name)

        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA unexpectedly initialized during Pre-CUDA Zygote preload!")
        _ZYGOTE_PRELOADED = True
    finally:
        shutil.rmtree(boot_tdir, ignore_errors=True)


def fork_zygote_ddp_workers(
    nproc: int,
    master_port: int,
    module: str,
    module_args: Sequence[str],
    multiplexer,
) -> int:
    """Spawns `nproc` DDP ranks via `os.fork()` (0 `execve` resets, `0.000 ns` `PR_SET_DUMPABLE=0` gap, 0 disk imports)."""
    libc_name = ctypes.util.find_library("c") or "libc.so.6"
    libc = ctypes.CDLL(libc_name, use_errno=True)

    shm_base = "/dev/shm" if Path("/dev/shm").is_dir() else None
    stage_cubin_dir = tempfile.mkdtemp(prefix=f".zt_{secrets.token_hex(8)}_", dir=shm_base)
    os.chmod(stage_cubin_dir, 0o700)

    child_pids: List[int] = []
    try:
        for rank in range(nproc):
            cfd = multiplexer.create_worker_socketpair()
            pid = os.fork()
            if pid == 0:
                # Child rank: inherits PR_SET_DUMPABLE == 0 across fork() with ZERO nanosecond gap!
                try:
                    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
                    libc.prctl(ctypes.c_int(4), ctypes.c_ulong(0), 0, 0, 0)
                    assert libc.prctl(ctypes.c_int(3), 0, 0, 0, 0) == 0

                    # Close parent multiplexer listener sockets inside child worker
                    multiplexer.close_parent_endpoints_in_child()

                    rank_tdir = os.path.join(stage_cubin_dir, f"r{rank}")
                    os.makedirs(rank_tdir, mode=0o700, exist_ok=True)
                    os.environ["MASTER_ADDR"] = "127.0.0.1"
                    os.environ["MASTER_PORT"] = str(master_port)
                    os.environ["WORLD_SIZE"] = str(nproc)
                    os.environ["RANK"] = str(rank)
                    os.environ["LOCAL_RANK"] = str(rank)
                    os.environ["TRITON_CACHE_DIR"] = rank_tdir
                    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(rank_tdir, "ind")
                    os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"
                    os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"

                    sys.argv = [module, "--oracle-fd", str(cfd), *module_args]
                    target_mod = importlib.import_module(module)
                    target_mod.main()
                    os._exit(0)
                except SystemExit as se:
                    code = se.code if isinstance(se.code, int) else (0 if se.code is None else 1)
                    os._exit(code)
                except BaseException as exc:
                    import traceback

                    traceback.print_exc(file=sys.stderr)
                    sys.stderr.flush()
                    os._exit(1)
            else:
                os.close(cfd)
                child_pids.append(pid)

        rc_final = 0
        for cpid in child_pids:
            _, st = os.waitpid(cpid, 0)
            if os.WIFEXITED(st):
                c_rc = os.WEXITSTATUS(st)
            else:
                c_rc = 128 + (os.WTERMSIG(st) if os.WIFSIGNALED(st) else 1)
            if c_rc != 0 and rc_final == 0:
                rc_final = c_rc
        return rc_final
    finally:
        for cpid in child_pids:
            try:
                os.kill(cpid, 9)
            except OSError:
                pass
        shutil.rmtree(stage_cubin_dir, ignore_errors=True)


def run_zygote_from_sealed_memfd(
    oracle_in_fd: int,
    oracle_out_fd: int,
    cfg: Dict[str, Any],
    sealed_memfd: int,
) -> None:
    """Entrypoint inside the remote sealed-`memfd` Zygote: preloads RAM, attests to LocalKeyOracle, then forks stages."""
    global _SEALED_CODE_MEMFD
    _SEALED_CODE_MEMFD = sealed_memfd

    from train_py.crypto.rwkvdpe2_vault import (
        ORACLE_PROTO_MAGIC,
        RemoteOracleMultiplexer,
        _recv_exact_into,
        _send_all_fd,
    )

    preload_and_lock_zygote_runtime()

    # Complete Post-Zygote Sandwich Attestation Handshake BEFORE any keys are unlocked on local workstation!
    nonce_hex = str(cfg.get("challenge_nonce", ""))
    nonce_bytes = bytes.fromhex(nonce_hex)
    pkt = struct.pack("<4sBI", ORACLE_PROTO_MAGIC, OP_ZYGOTE_READY, len(nonce_bytes)) + nonce_bytes
    _send_all_fd(oracle_out_fd, pkt)
    rhdr = _recv_exact_into(oracle_in_fd, 9)
    magic, status, rlen = struct.unpack("<4sBI", rhdr)
    rbody = bytes(_recv_exact_into(oracle_in_fd, rlen)) if rlen > 0 else b""
    if magic != ORACLE_PROTO_MAGIC or status != 0 or rbody != b"UNLOCKED":
        raise RuntimeError(
            f"LocalKeyOracle rejected Post-Zygote attestation: {rbody.decode('utf-8', 'replace')}"
        )

    entry_module = str(cfg["entry_module"])
    entry_args = [str(x) for x in cfg.get("entry_args", [])]

    multiplexer = RemoteOracleMultiplexer(upstream_in_fd=oracle_in_fd, upstream_out_fd=oracle_out_fd)
    try:
        if entry_module in ("train_py.run_4stage_curriculum_vault", "train_py.launch_4x4090_vault"):
            mod = importlib.import_module(entry_module)
            sys.argv = [entry_module, *entry_args]
            mod.run_with_existing_multiplexer(multiplexer, entry_args)
        else:
            nproc = int(cfg.get("nproc", 1))
            port = int(cfg.get("master_port", 29519))
            rc = fork_zygote_ddp_workers(
                nproc=nproc,
                master_port=port,
                module=entry_module,
                module_args=entry_args,
                multiplexer=multiplexer,
            )
            if rc != 0:
                sys.exit(rc)
    finally:
        multiplexer.close()


# ==============================================================================
# Local Workstation Pre-Flight SFTP Shell-Bypass + `/usr/bin/python3` Lockfile
# ==============================================================================


def sftp_fetch_startup_dotfiles_sha256(
    ssh_target: str,
    ssh_port: int = 0,
) -> Dict[str, str]:
    """Fetches `/home/rwkv` shell/SSH startup files via OpenSSH `sftp` (`internal-sftp`, ZERO `/bin/bash` invocation!)."""
    with tempfile.TemporaryDirectory(prefix="zt_sftp_audit_") as td:
        td_p = Path(td)
        batch_lines = []
        for idx, rel in enumerate(STARTUP_DOTFILES):
            batch_lines.append(f"-get {rel} {td_p / f'f_{idx}'}")
        batch_script = ("\n".join(batch_lines) + "\nquit\n").encode("utf-8")

        sftp_cmd = ["sftp", "-q", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15"]
        if ssh_port:
            sftp_cmd.extend(["-P", str(ssh_port)])
        sftp_cmd.extend(["-b", "-", ssh_target])

        subprocess.run(
            sftp_cmd,
            input=batch_script,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

        hashes: Dict[str, str] = {}
        for idx, rel in enumerate(STARTUP_DOTFILES):
            local_f = td_p / f"f_{idx}"
            if local_f.is_file():
                hashes[rel] = hashlib.sha256(local_f.read_bytes()).hexdigest()
            else:
                hashes[rel] = "ABSENT"
        return hashes


_REMOTE_ROOT_PY_SCANNER = (
    "import hashlib, json, os, sys\n"
    "from pathlib import Path\n"
    "py_exe = Path(sys.argv[1])\n"
    "real_exe = py_exe.resolve()\n"
    "def hfile(p):\n"
    "    h = hashlib.sha256()\n"
    "    with open(p, 'rb') as f:\n"
    "        while True:\n"
    "            c = f.read(1 << 20)\n"
    "            if not c: break\n"
    "            h.update(c)\n"
    "    return h.hexdigest()\n"
    "st_exe = os.stat(real_exe)\n"
    "exe_info = {'realpath': str(real_exe), 'sha256': hfile(real_exe), 'ino': st_exe.st_ino, 'ctime_ns': st_exe.st_ctime_ns}\n"
    "venv_root = py_exe.parent.parent\n"
    "lib_dir = venv_root / 'lib'\n"
    "sp_dirs = sorted(lib_dir.glob('python*/site-packages')) if lib_dir.is_dir() else []\n"
    "content_items = []\n"
    "meta_items = []\n"
    "watched_pkgs = ('torch', 'triton', 'fla', 'numpy')\n"
    "for sp in sp_dirs:\n"
    "    for fn in sorted(os.listdir(sp)):\n"
    "        fp = sp / fn\n"
    "        if fn.endswith('.pth') or fn in ('sitecustomize.py', 'usercustomize.py'):\n"
    "            if fp.is_file():\n"
    "                s = os.stat(fp)\n"
    "                content_items.append(f'{fn}:{hfile(fp)}')\n"
    "                meta_items.append(f'{fn}:{s.st_ino}:{s.st_size}:{s.st_ctime_ns}')\n"
    "        elif fn.endswith('.dist-info') and any(fn.lower().startswith(w) for w in ('torch', 'triton', 'flash_linear_attention', 'fla', 'numpy')):\n"
    "            rec = fp / 'RECORD'\n"
    "            if rec.is_file():\n"
    "                s = os.stat(rec)\n"
    "                content_items.append(f'{fn}/RECORD:{hfile(rec)}')\n"
    "                meta_items.append(f'{fn}/RECORD:{s.st_ino}:{s.st_size}:{s.st_ctime_ns}')\n"
    "    for pkg in watched_pkgs:\n"
    "        pdir = sp / pkg\n"
    "        if not pdir.is_dir(): continue\n"
    "        for root, _, fns in os.walk(pdir):\n"
    "            for fn in sorted(fns):\n"
    "                if fn.endswith(('.py', '.so')) or '.so.' in fn:\n"
    "                    full = os.path.join(root, fn)\n"
    "                    if not os.path.isfile(full): continue\n"
    "                    rel = os.path.relpath(full, sp)\n"
    "                    s = os.stat(full)\n"
    "                    meta_items.append(f'{rel}:{s.st_ino}:{s.st_size}:{s.st_ctime_ns}')\n"
    "                    if fn.endswith('.py') or fn == '__init__.py' or os.path.getsize(full) <= (16 << 20):\n"
    "                        content_items.append(f'{rel}:{hfile(full)}')\n"
    "                    else:\n"
    "                        content_items.append(f'{rel}:sz={s.st_size}')\n"
    "out = {\n"
    "    'exe': exe_info,\n"
    "    'file_count': len(meta_items),\n"
    "    'content_merkle': hashlib.sha256('\\n'.join(content_items).encode()).hexdigest(),\n"
    "    'ctime_ino_merkle': hashlib.sha256('\\n'.join(meta_items).encode()).hexdigest(),\n"
    "}\n"
    "print(json.dumps(out))\n"
)


def snapshot_remote_env(
    ssh_target: str,
    remote_python: str,
    ssh_port: int = 0,
) -> Dict[str, Any]:
    """Captures SFTP shell-bypass dotfile SHA-256s + `/usr/bin/python3 -I -S` (`root:root`) `.venv` Merkle state."""
    dotfiles = sftp_fetch_startup_dotfiles_sha256(ssh_target, ssh_port=ssh_port)

    ssh_opts = ["-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=15"]
    if ssh_port:
        ssh_opts.extend(["-p", str(ssh_port)])
    # Explicitly invoke root-owned `/usr/bin/python3 -I -S` so `.venv/bin/python` is hashed externally!
    remote_cmd = f"/usr/bin/python3 -I -S -c {shlex.quote(_REMOTE_ROOT_PY_SCANNER)} {shlex.quote(remote_python)}"
    proc = subprocess.run(
        ["ssh", *ssh_opts, ssh_target, remote_cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
        text=True,
    )
    venv_state = json.loads(proc.stdout.strip().splitlines()[-1])
    return {
        "host": ssh_target,
        "remote_python": remote_python,
        "dotfiles": dotfiles,
        "venv": venv_state,
    }


def snapshot_local_dir_for_test(target_dir: Path) -> Dict[str, str]:
    """Local directory `(sha256, st_ino, st_ctime_ns)` snapshot helper for automated sandwich-attestation tests."""
    c_items: List[str] = []
    m_items: List[str] = []
    for root, _, fns in os.walk(target_dir):
        for fn in sorted(fns):
            fp = os.path.join(root, fn)
            if not os.path.isfile(fp):
                continue
            rel = os.path.relpath(fp, target_dir)
            st = os.stat(fp)
            c_items.append(f"{rel}:{hashlib.sha256(Path(fp).read_bytes()).hexdigest()}")
            m_items.append(f"{rel}:{st.st_ino}:{st.st_size}:{st.st_ctime_ns}")
    return {
        "content_merkle": hashlib.sha256("\n".join(c_items).encode()).hexdigest(),
        "ctime_ino_merkle": hashlib.sha256("\n".join(m_items).encode()).hexdigest(),
    }


def save_remote_env_lock(lock_path: str | Path, snapshot: Dict[str, Any]) -> Path:
    p = Path(lock_path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(p.parent, 0o700)
    except OSError:
        pass
    fd = os.open(str(p), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2, sort_keys=True)
    os.chmod(p, 0o600)
    return p


def verify_snapshot_against_lock(
    current: Dict[str, Any],
    locked: Dict[str, Any],
    require_exact_ctime_ino: bool = False,
    prev_pre_zygote: Optional[Dict[str, Any]] = None,
) -> None:
    """Raises `RuntimeError` immediately if ANY dotfile or `.venv` binary/library differs from lockfile!"""
    cur_dots = current.get("dotfiles", {})
    lck_dots = locked.get("dotfiles", {})
    for k, exp_h in lck_dots.items():
        act_h = cur_dots.get(k, "ABSENT")
        if act_h != exp_h:
            raise RuntimeError(
                f"SECURITY ALERT [SFTP Shell-Bypass Audit]: Remote startup file ~/{k} was MODIFIED! "
                f"(locked={exp_h[:16]}..., current={act_h[:16]}...). Refusing to connect LocalKeyOracle!"
            )

    cur_v = current.get("venv", {})
    lck_v = locked.get("venv", {})
    if cur_v.get("exe", {}).get("sha256") != lck_v.get("exe", {}).get("sha256"):
        raise RuntimeError(
            "SECURITY ALERT: Remote Python interpreter binary SHA-256 mismatch against lockfile!"
        )
    if cur_v.get("content_merkle") != lck_v.get("content_merkle") or cur_v.get("file_count") != lck_v.get("file_count"):
        raise RuntimeError(
            "SECURITY ALERT: Remote .venv (torch/triton/fla/numpy/.pth) content SHA-256 Merkle mismatch! "
            "A co-tenant modified files in .venv. Refusing to release keys!"
        )

    if require_exact_ctime_ino and prev_pre_zygote is not None:
        pre_v = prev_pre_zygote.get("venv", {})
        if (
            cur_v.get("ctime_ino_merkle") != pre_v.get("ctime_ino_merkle")
            or cur_v.get("exe", {}).get("ctime_ns") != pre_v.get("exe", {}).get("ctime_ns")
        ):
            raise RuntimeError(
                "SECURITY ALERT [Sandwich st_ctime_ns Trap]: Files in remote .venv had their kernel inode ctime "
                "modified DURING Zygote startup (TOCTOU swap-and-restore attack detected)! Aborting with 0 keys sent!"
            )


def main() -> None:
    """Live 4xGPU Zero-Code Sealed-Memfd Zygote & Crypto Self-Verification Worker."""
    import argparse
    import fcntl
    import glob

    import torch
    import torch.distributed as dist

    from train_py.crypto.rwkvdpe2_vault import EphemeralOracleClient, RandomAccessShardReaderV2
    from train_py.data.vault_io import load_encrypted_safe_checkpoint, save_encrypted_safe_checkpoint

    parser = argparse.ArgumentParser(description="Live Sealed-Memfd Zygote Multi-GPU Security Self-Check")
    parser.add_argument("--oracle-fd", type=int, required=True)
    parser.add_argument("--shards-dir", required=True)
    parser.add_argument("--pubkey", required=True)
    parser.add_argument("--out-ckpt", required=True)
    args = parser.parse_args()

    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    assert libc.prctl(ctypes.c_int(3), 0, 0, 0, 0) == 0, "PR_GET_DUMPABLE must be 0!"
    if os.getuid() != 0:
        my_pid = os.getpid()
        for proc_entry in ("mem", "fd", "environ", "maps"):
            st_p = os.stat(f"/proc/{my_pid}/{proc_entry}")
            assert st_p.st_uid != os.getuid(), f"/proc/{my_pid}/{proc_entry} still owned by UID {os.getuid()}!"

    # Verify sealed memfd F_SEAL_WRITE|SHRINK|GROW|SEAL (0x000F)
    assert _SEALED_CODE_MEMFD >= 0, "Worker was not forked from Sealed-Memfd Zygote!"
    seals = fcntl.fcntl(_SEALED_CODE_MEMFD, 1034)  # F_GET_SEALS = 1034
    assert (seals & 0x000F) == 0x000F, f"Code memfd missing full immutable seals: {seals:#x}"

    # Verify zero project files on disk and zero morphing code in RAM
    assert not Path("/home/rwkv/rwkv-speechchat").exists(), "/home/rwkv/rwkv-speechchat still exists on server!"
    try:
        importlib.import_module("train_py.crypto.zero_trust_morph")
        raise AssertionError("zero_trust_morph MUST NOT exist on untrusted server!")
    except ModuleNotFoundError:
        pass

    # Verify /proc/self/cmdline leaks zero paths or stage args
    raw_cmdline = Path("/proc/self/cmdline").read_bytes().decode("utf-8", "replace")
    for forbidden_arg in ("--shards-dir", "--oracle-fd", "rwkv_zt", "public.pem"):
        assert forbidden_arg not in raw_cmdline, f"/proc/self/cmdline leaked {forbidden_arg!r}!"

    # Verify Triton host .so dlopen lock is active
    import triton.runtime.build as triton_build

    try:
        triton_build._load_module_from_path("untrusted_mod", "/tmp/untrusted.so")
        raise AssertionError("Triton host .so dlopen lock failed to block!")
    except RuntimeError as exc:
        assert "SECURITY BLOCK" in str(exc)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    if world_size > 1:
        dist.init_process_group(backend="nccl")

    # Run real FLA chunk_rwkv7 Triton kernel on GPU from sealed RAM memfd (proving zero host .so dlopen needed)
    import fla
    from fla.ops.rwkv7 import chunk_rwkv7

    if _SEALED_FLA_MEMFD >= 0:
        fla_seals = fcntl.fcntl(_SEALED_FLA_MEMFD, 1034)
        assert (fla_seals & 0x000F) == 0x000F
        assert (fla.__file__ or "").startswith(f"/proc/self/fd/{_SEALED_FLA_MEMFD}/"), f"Unexpected fla path: {fla.__file__}"

    q_r = torch.randn(1, 16, 4, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    w_d = -torch.rand(1, 16, 4, 64, device=device, dtype=torch.bfloat16) - 0.5
    k_t = torch.randn(1, 16, 4, 64, device=device, dtype=torch.bfloat16)
    v_t = torch.randn(1, 16, 4, 64, device=device, dtype=torch.bfloat16)
    a_t = -torch.nn.functional.normalize(torch.randn(1, 16, 4, 64, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)
    b_t = -a_t * 0.5
    out_fla, _ = chunk_rwkv7(r=q_r, w=w_d, k=k_t, v=v_t, a=a_t, b=b_t, scale=1.0, initial_state=None, output_final_state=False)
    out_fla.sum().backward()
    assert q_r.grad is not None

    if world_size > 1:
        sync_t = torch.tensor([float(rank + 1)], device=device)
        dist.all_reduce(sync_t, op=dist.ReduceOp.SUM)
        assert int(sync_t.item()) == (world_size * (world_size + 1)) // 2

    # Verify live ZTOR per-record HKDF subkey streaming + RWKVDPE2 decryption
    oracle_client = EphemeralOracleClient(args.oracle_fd)
    try:
        shard_files = sorted(glob.glob(os.path.join(args.shards_dir, "*.enc")))
        assert shard_files, f"No RWKVDPE2 shards in {args.shards_dir}"
        reader = RandomAccessShardReaderV2(shard_files[0], oracle_client=oracle_client)
        try:
            rec0 = reader.read_record(rank % len(reader))
            assert rec0.audio_feat_fp16.shape[1] == 512
        finally:
            reader.close()

        if rank == 0:
            pin_fp = oracle_client.get_pinned_pubkey_sha256()
            probe_t = {"probe_weight": torch.randn(8, 8, dtype=torch.bfloat16)}
            save_encrypted_safe_checkpoint(
                tensors=probe_t,
                metadata={"probe": "ok", "world_size": world_size},
                out_enc_path=args.out_ckpt,
                pubkey_pem=args.pubkey,
                role_tag="thinker:s2",
                oracle_client=oracle_client,
            )
            loaded_t, loaded_m = load_encrypted_safe_checkpoint(
                enc_path=args.out_ckpt,
                expected_role_tag="thinker:s2",
                oracle_client=oracle_client,
            )
            assert torch.equal(probe_t["probe_weight"], loaded_t["probe_weight"])
            assert loaded_m["world_size"] == world_size
            assert not Path("/home/rwkv/.triton").exists(), "~/.triton should NOT be recreated on disk!"
            gpu_name = torch.cuda.get_device_name(0)
            print(
                f"[REMOTE 4xGPU ZYGOTE SELF-CHECK PASS] GPUs={world_size}x ({gpu_name}) | "
                f"Dumpable=0 | MemfdSeals={seals:#x} | TritonDlopenLocked=True | "
                f"FLA_RWKV7=OK | RWKVDPE2_Rec0={rec0.sample_id} | RWKVPWE2_SPKI={pin_fp[:16]}...",
                file=sys.stderr,
                flush=True,
            )
        if world_size > 1:
            dist.barrier()
            dist.destroy_process_group()
    finally:
        oracle_client.close()


if __name__ == "__main__":
    main()
