"""RWKV-7 inference backend abstractions and rwkv_lightning_cuda native ctypes bridge."""

from __future__ import annotations

import copy
import ctypes
import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from rwkv_duplex.config import (
    RWKVConfig,
    SamplingConfig,
    resolve_bridge_lib_path,
    resolve_model_path,
    resolve_path,
    resolve_vocab_path,
)


@dataclass(frozen=True)
class ModelInfo:
    vocab_size: int
    hidden_size: int
    num_layers: int
    use_wkv32: bool
    shift_bytes: int
    wkv_bytes: int
    elapsed_bytes: int
    total_state_bytes: int


class _CRwkvModelInfo(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_int32),
        ("hidden_size", ctypes.c_int32),
        ("num_layers", ctypes.c_int32),
        ("use_wkv32", ctypes.c_int32),
        ("shift_bytes", ctypes.c_uint64),
        ("wkv_bytes", ctypes.c_uint64),
        ("elapsed_bytes", ctypes.c_uint64),
        ("total_state_bytes", ctypes.c_uint64),
    ]


class _CRwkvSampleParams(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_double),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_double),
        ("alpha_presence", ctypes.c_double),
        ("alpha_frequency", ctypes.c_double),
        ("alpha_decay", ctypes.c_double),
    ]


class RWKVBackendError(RuntimeError):
    """Raised when the native rwkv_lightning_cuda bridge returns an error."""


class RWKVBackend(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def info(self) -> ModelInfo: ...

    def encode(self, text: str) -> list[int]: ...
    def decode(self, token_ids: Sequence[int]) -> str: ...

    def create_state(self) -> Any: ...
    def load_state_pth(self, pth_path: str) -> Any: ...
    def reset_state(self, state: Any) -> None: ...
    def reset_sampler(self, state: Any) -> None: ...
    def copy_state_d2d(self, src: Any, dst: Any) -> None: ...
    def get_elapsed(self, state: Any) -> int: ...
    def destroy_state(self, state: Any) -> None: ...

    def forward_prefill(
        self, state: Any, token_ids: Sequence[int], chunk_size: int = 128
    ) -> None: ...
    def forward_decode(self, state: Any, token_id: int) -> None: ...
    def forward_embeds_f16(
        self, state: Any, embeds_f16: np.ndarray, apply_ln0: bool = True
    ) -> None: ...
    def forward_embeds_device_ptr(
        self, state: Any, device_ptr: int, seq_len: int, apply_ln0: bool = True
    ) -> None: ...
    def lookup_raw_embeds_f16(self, token_ids: Sequence[int]) -> np.ndarray: ...
    def sample(self, state: Any, params: SamplingConfig) -> int: ...
    def get_logits_f32(self, state: Any) -> np.ndarray: ...
    def get_token_logits_f32(self, state: Any, token_ids: Sequence[int]) -> np.ndarray: ...

    def create_native_ring(self, capacity: int) -> Any: ...
    def capture_native_ring(self, ring: Any, slot_index: int, state: Any) -> float: ...
    def restore_native_ring(
        self,
        ring: Any,
        slot_index: int,
        state: Any,
        restore_sampler_penalties: bool = False,
    ) -> float: ...
    def ring_bytes_per_slot(self, ring: Any) -> int: ...
    def destroy_native_ring(self, ring: Any) -> None: ...

    def vram_info_mb(self) -> tuple[float, float] | None: ...
    def close(self) -> None: ...


class NativeRWKVState:
    """Wrapper holding an opaque C pointer to RwkvStateHandle."""

    def __init__(self, backend: "NativeRWKVBackend", ptr: ctypes.c_void_p) -> None:
        self._backend = backend
        self.ptr = ptr

    def close(self) -> None:
        if self.ptr:
            self._backend.destroy_state(self)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _collect_windows_dll_dirs(dll_path: Path) -> list[Path]:
    candidates: list[Path] = [dll_path.parent]
    for env_name in ("CUDA_PATH", "CUDA_HOME"):
        cuda_env = os.environ.get(env_name, "").strip()
        if cuda_env:
            candidates.append(Path(cuda_env) / "bin")
            candidates.append(Path(cuda_env) / "bin" / "x64")

    # Dynamically scan installed CUDA toolkits on Windows without hardcoding a version
    cuda_root = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if cuda_root.is_dir():
        for ver_dir in sorted(cuda_root.glob("v*"), reverse=True):
            candidates.append(ver_dir / "bin")
            candidates.append(ver_dir / "bin" / "x64")

    for env_name in ("VCPKG_ROOT", "VCPKG_INSTALLATION_ROOT"):
        vcpkg_env = os.environ.get(env_name, "").strip()
        if vcpkg_env:
            candidates.append(Path(vcpkg_env) / "installed" / "x64-windows" / "bin")

    for env_name in ("RWKV_RUNTIME_BIN_DIR",):
        rt_env = os.environ.get(env_name, "").strip()
        if rt_env:
            candidates.append(Path(rt_env))

    lightning_env = os.environ.get("RWKV_LIGHTNING_ROOT", "").strip()
    if lightning_env:
        for sub in ("build/Release", "build_sm120/Release"):
            candidates.append(Path(lightning_env) / sub)

    seen: set[Path] = set()
    existing: list[Path] = []
    for d in candidates:
        resolved = d.resolve() if d.exists() else None
        if resolved and resolved.is_dir() and resolved not in seen:
            seen.add(resolved)
            existing.append(resolved)
    return existing


class NativeRWKVBackend:
    """Direct in-process ctypes bridge to rwkv_lightning_cuda (`.dll` / `.so` / `.dylib`)."""

    def __init__(self, config: RWKVConfig) -> None:
        self._config = config
        self._dll_cookies: list[Any] = []
        self._engine: ctypes.c_void_p | None = None
        self._lib: ctypes.CDLL | None = None

        if config.cuda_graph:
            os.environ["RWKV_CUDA_GRAPH"] = "1"
        else:
            os.environ["RWKV_CUDA_GRAPH"] = "0"

        dll_path = resolve_bridge_lib_path(config.dll_path)
        if not dll_path.exists():
            raise FileNotFoundError(
                f"Native RWKV bridge library not found at: {dll_path}\n"
                "How to fix:\n"
                "  1. Build native/CMakeLists.txt (see README), OR\n"
                "  2. Set RWKV_BRIDGE_LIB=/path/to/rwkv_duplex_bridge.dll(.so), OR\n"
                "  3. Run with --mock to preview the WebRTC UI without a GPU."
            )

        inferred_phase = 2 if ("l2" in config.model_path.lower() or "duplex" in config.model_path.lower()) else 1
        model_p = resolve_model_path(config.model_path, phase=inferred_phase)
        if not model_p.exists():
            raise FileNotFoundError(
                f"RWKV model weight not found at: {model_p}\n"
                "How to fix (pick any one):\n"
                "  1. Drop any RWKV-7 .rwkvq or .pth file into models/ (auto-detected!), OR\n"
                "  2. Run `python scripts/setup.py --model /path/to/your_model.rwkvq`, OR\n"
                "  3. Pass `--model /path/to/your_model.rwkvq` (or set RWKV_MODEL_PATH), OR\n"
                "  4. Run with `--mock` to test without a GPU/model."
            )

        vocab_p = resolve_vocab_path(config.vocab_path)
        if not vocab_p.exists():
            raise FileNotFoundError(
                f"RWKV vocabulary file not found at: {vocab_p}\n"
                "Expected bundled `assets/rwkv_vocab_v20230424.txt` or set RWKV_VOCAB_PATH."
            )

        if os.name == "nt":
            for d in _collect_windows_dll_dirs(dll_path):
                self._dll_cookies.append(os.add_dll_directory(str(d)))

        self._lib = ctypes.CDLL(str(dll_path))
        self._bind_signatures()

        model_path = str(model_p)
        vocab_path = str(vocab_p)
        tune_cache = str(resolve_path(config.tune_cache)) if config.tune_cache else ""
        if config.tune_cache_dir:
            tc_dir_path = resolve_path(config.tune_cache_dir)
            tc_dir_path.mkdir(parents=True, exist_ok=True)
            tune_cache_dir = str(tc_dir_path)
        else:
            tune_cache_dir = ""

        ptr = self._lib.rwkv_duplex_engine_create(
            model_path.encode("utf-8"),
            vocab_path.encode("utf-8"),
            1 if config.use_wkv32 else 0,
            1 if config.chunk_load else 0,
            config.cmix_sparse.encode("utf-8"),
            tune_cache.encode("utf-8"),
            0,
            tune_cache_dir.encode("utf-8"),
        )
        if not ptr:
            raise RWKVBackendError(f"Failed to load RWKV model: {self._last_error()}")
        self._engine = ctypes.c_void_p(ptr)

        c_info = _CRwkvModelInfo()
        rc = self._lib.rwkv_duplex_engine_info(self._engine, ctypes.byref(c_info))
        self._check(rc, "engine_info")
        self._info = ModelInfo(
            vocab_size=int(c_info.vocab_size),
            hidden_size=int(c_info.hidden_size),
            num_layers=int(c_info.num_layers),
            use_wkv32=bool(c_info.use_wkv32),
            shift_bytes=int(c_info.shift_bytes),
            wkv_bytes=int(c_info.wkv_bytes),
            elapsed_bytes=int(c_info.elapsed_bytes),
            total_state_bytes=int(c_info.total_state_bytes),
        )
        self._model_name = Path(model_path).name

    def _bind_signatures(self) -> None:
        lib = self._lib
        assert lib is not None
        vp = ctypes.c_void_p
        i32 = ctypes.c_int32
        i64 = ctypes.c_int64
        u16 = ctypes.c_uint16
        u64 = ctypes.c_uint64
        f32 = ctypes.c_float
        f64 = ctypes.c_double
        cstr = ctypes.c_char_p

        lib.rwkv_duplex_last_error.argtypes = []
        lib.rwkv_duplex_last_error.restype = cstr

        lib.rwkv_duplex_engine_create.argtypes = [
            cstr, cstr, i32, i32, cstr, cstr, i32, cstr
        ]
        lib.rwkv_duplex_engine_create.restype = vp
        lib.rwkv_duplex_engine_destroy.argtypes = [vp]
        lib.rwkv_duplex_engine_destroy.restype = None
        lib.rwkv_duplex_engine_info.argtypes = [vp, ctypes.POINTER(_CRwkvModelInfo)]
        lib.rwkv_duplex_engine_info.restype = i32

        lib.rwkv_duplex_encode.argtypes = [
            vp, cstr, i32, ctypes.POINTER(i32), i32, ctypes.POINTER(i32)
        ]
        lib.rwkv_duplex_encode.restype = i32
        lib.rwkv_duplex_decode.argtypes = [
            vp, ctypes.POINTER(i32), i32, ctypes.c_char_p, i32, ctypes.POINTER(i32)
        ]
        lib.rwkv_duplex_decode.restype = i32

        lib.rwkv_duplex_state_create.argtypes = [vp]
        lib.rwkv_duplex_state_create.restype = vp
        lib.rwkv_duplex_state_load_pth.argtypes = [vp, cstr]
        lib.rwkv_duplex_state_load_pth.restype = vp
        lib.rwkv_duplex_state_reset.argtypes = [vp, vp]
        lib.rwkv_duplex_state_reset.restype = i32
        lib.rwkv_duplex_state_reset_sampler.argtypes = [vp]
        lib.rwkv_duplex_state_reset_sampler.restype = i32
        lib.rwkv_duplex_state_copy_d2d.argtypes = [vp, vp, vp]
        lib.rwkv_duplex_state_copy_d2d.restype = i32
        lib.rwkv_duplex_state_get_elapsed.argtypes = [vp, ctypes.POINTER(i32)]
        lib.rwkv_duplex_state_get_elapsed.restype = i32
        lib.rwkv_duplex_state_destroy.argtypes = [vp]
        lib.rwkv_duplex_state_destroy.restype = None

        lib.rwkv_duplex_forward_prefill.argtypes = [
            vp, vp, ctypes.POINTER(i64), i32, i32
        ]
        lib.rwkv_duplex_forward_prefill.restype = i32
        lib.rwkv_duplex_forward_decode.argtypes = [vp, vp, i64]
        lib.rwkv_duplex_forward_decode.restype = i32
        lib.rwkv_duplex_forward_embeds_host_f16.argtypes = [
            vp, vp, ctypes.POINTER(u16), i32, i32
        ]
        lib.rwkv_duplex_forward_embeds_host_f16.restype = i32
        lib.rwkv_duplex_forward_embeds_device_f16.argtypes = [vp, vp, vp, i32, i32]
        lib.rwkv_duplex_forward_embeds_device_f16.restype = i32
        lib.rwkv_duplex_lookup_raw_embeds_host_f16.argtypes = [
            vp, ctypes.POINTER(i32), i32, ctypes.POINTER(u16)
        ]
        lib.rwkv_duplex_lookup_raw_embeds_host_f16.restype = i32

        lib.rwkv_duplex_sample.argtypes = [
            vp, ctypes.POINTER(_CRwkvSampleParams), ctypes.POINTER(i32)
        ]
        lib.rwkv_duplex_sample.restype = i32
        lib.rwkv_duplex_get_logits_f32.argtypes = [vp, ctypes.POINTER(f32), i32]
        lib.rwkv_duplex_get_logits_f32.restype = i32
        lib.rwkv_duplex_get_token_logits_f32.argtypes = [
            vp, ctypes.POINTER(i32), i32, ctypes.POINTER(f32)
        ]
        lib.rwkv_duplex_get_token_logits_f32.restype = i32

        lib.rwkv_duplex_ring_create.argtypes = [vp, i32]
        lib.rwkv_duplex_ring_create.restype = vp
        lib.rwkv_duplex_ring_capture.argtypes = [vp, i32, vp, ctypes.POINTER(f64)]
        lib.rwkv_duplex_ring_capture.restype = i32
        lib.rwkv_duplex_ring_restore.argtypes = [vp, i32, vp, i32, ctypes.POINTER(f64)]
        lib.rwkv_duplex_ring_restore.restype = i32
        lib.rwkv_duplex_ring_bytes_per_slot.argtypes = [vp, ctypes.POINTER(u64)]
        lib.rwkv_duplex_ring_bytes_per_slot.restype = i32
        lib.rwkv_duplex_ring_destroy.argtypes = [vp]
        lib.rwkv_duplex_ring_destroy.restype = None

        lib.rwkv_duplex_cuda_mem_info.argtypes = [
            ctypes.POINTER(u64), ctypes.POINTER(u64)
        ]
        lib.rwkv_duplex_cuda_mem_info.restype = i32

    def _last_error(self) -> str:
        assert self._lib is not None
        raw = self._lib.rwkv_duplex_last_error()
        return raw.decode("utf-8", errors="replace") if raw else ""

    def _check(self, rc: int, op: str) -> None:
        if rc != 0:
            raise RWKVBackendError(f"{op} failed (rc={rc}): {self._last_error()}")

    @property
    def name(self) -> str:
        return f"rwkv_lightning_cuda ({self._model_name})"

    @property
    def info(self) -> ModelInfo:
        return self._info

    def encode(self, text: str) -> list[int]:
        assert self._lib is not None and self._engine is not None
        data = text.encode("utf-8")
        if not data:
            return []
        cap = max(len(data) + 16, 64)
        buf = (ctypes.c_int32 * cap)()
        out_len = ctypes.c_int32(0)
        rc = self._lib.rwkv_duplex_encode(
            self._engine, data, len(data), buf, cap, ctypes.byref(out_len)
        )
        if rc == 1:
            cap = out_len.value
            buf = (ctypes.c_int32 * cap)()
            rc = self._lib.rwkv_duplex_encode(
                self._engine, data, len(data), buf, cap, ctypes.byref(out_len)
            )
        self._check(rc, "encode")
        return [int(buf[i]) for i in range(out_len.value)]

    def decode(self, token_ids: Sequence[int]) -> str:
        assert self._lib is not None and self._engine is not None
        if not token_ids:
            return ""
        n = len(token_ids)
        ids_arr = (ctypes.c_int32 * n)(*(int(x) for x in token_ids))
        cap = max(n * 8 + 16, 64)
        out_buf = ctypes.create_string_buffer(cap)
        out_len = ctypes.c_int32(0)
        rc = self._lib.rwkv_duplex_decode(
            self._engine, ids_arr, n, out_buf, cap, ctypes.byref(out_len)
        )
        if rc == 1:
            cap = out_len.value + 1
            out_buf = ctypes.create_string_buffer(cap)
            rc = self._lib.rwkv_duplex_decode(
                self._engine, ids_arr, n, out_buf, cap, ctypes.byref(out_len)
            )
        self._check(rc, "decode")
        return out_buf.raw[: out_len.value].decode("utf-8", errors="replace")

    def create_state(self) -> NativeRWKVState:
        assert self._lib is not None and self._engine is not None
        ptr = self._lib.rwkv_duplex_state_create(self._engine)
        if not ptr:
            raise RWKVBackendError(f"create_state failed: {self._last_error()}")
        return NativeRWKVState(self, ctypes.c_void_p(ptr))

    def load_state_pth(self, pth_path: str) -> NativeRWKVState:
        assert self._lib is not None and self._engine is not None
        ptr = self._lib.rwkv_duplex_state_load_pth(
            self._engine, str(resolve_path(pth_path)).encode("utf-8")
        )
        if not ptr:
            raise RWKVBackendError(f"load_state_pth failed: {self._last_error()}")
        return NativeRWKVState(self, ctypes.c_void_p(ptr))

    def reset_state(self, state: NativeRWKVState) -> None:
        assert self._lib is not None and self._engine is not None
        rc = self._lib.rwkv_duplex_state_reset(self._engine, state.ptr)
        self._check(rc, "reset_state")

    def reset_sampler(self, state: NativeRWKVState) -> None:
        assert self._lib is not None
        rc = self._lib.rwkv_duplex_state_reset_sampler(state.ptr)
        self._check(rc, "reset_sampler")

    def copy_state_d2d(self, src: NativeRWKVState, dst: NativeRWKVState) -> None:
        assert self._lib is not None and self._engine is not None
        rc = self._lib.rwkv_duplex_state_copy_d2d(self._engine, src.ptr, dst.ptr)
        self._check(rc, "copy_state_d2d")

    def get_elapsed(self, state: NativeRWKVState) -> int:
        assert self._lib is not None
        out = ctypes.c_int32(0)
        rc = self._lib.rwkv_duplex_state_get_elapsed(state.ptr, ctypes.byref(out))
        self._check(rc, "get_elapsed")
        return int(out.value)

    def destroy_state(self, state: NativeRWKVState) -> None:
        if self._lib is not None and state.ptr:
            self._lib.rwkv_duplex_state_destroy(state.ptr)
            state.ptr = None  # type: ignore[assignment]

    def forward_prefill(
        self, state: NativeRWKVState, token_ids: Sequence[int], chunk_size: int = 128
    ) -> None:
        assert self._lib is not None and self._engine is not None
        if not token_ids:
            return
        arr = np.ascontiguousarray(token_ids, dtype=np.int64)
        rc = self._lib.rwkv_duplex_forward_prefill(
            self._engine,
            state.ptr,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            len(arr),
            int(chunk_size),
        )
        self._check(rc, "forward_prefill")

    def forward_decode(self, state: NativeRWKVState, token_id: int) -> None:
        assert self._lib is not None and self._engine is not None
        rc = self._lib.rwkv_duplex_forward_decode(self._engine, state.ptr, int(token_id))
        self._check(rc, "forward_decode")

    def forward_embeds_f16(
        self, state: NativeRWKVState, embeds_f16: np.ndarray, apply_ln0: bool = True
    ) -> None:
        assert self._lib is not None and self._engine is not None
        arr = np.ascontiguousarray(embeds_f16, dtype=np.float16)
        if arr.ndim != 2 or arr.shape[1] != self._info.hidden_size:
            raise ValueError(
                f"Expected embeds shape [T, {self._info.hidden_size}], got {arr.shape}"
            )
        bits = arr.view(np.uint16)
        rc = self._lib.rwkv_duplex_forward_embeds_host_f16(
            self._engine,
            state.ptr,
            bits.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(arr.shape[0]),
            1 if apply_ln0 else 0,
        )
        self._check(rc, "forward_embeds_f16")

    def forward_embeds_device_ptr(
        self, state: NativeRWKVState, device_ptr: int, seq_len: int, apply_ln0: bool = True
    ) -> None:
        assert self._lib is not None and self._engine is not None
        rc = self._lib.rwkv_duplex_forward_embeds_device_f16(
            self._engine,
            state.ptr,
            ctypes.c_void_p(int(device_ptr)),
            int(seq_len),
            1 if apply_ln0 else 0,
        )
        self._check(rc, "forward_embeds_device_ptr")

    def lookup_raw_embeds_f16(self, token_ids: Sequence[int]) -> np.ndarray:
        assert self._lib is not None and self._engine is not None
        n = len(token_ids)
        ids = (ctypes.c_int32 * n)(*(int(x) for x in token_ids))
        out = np.empty((n, self._info.hidden_size), dtype=np.uint16)
        rc = self._lib.rwkv_duplex_lookup_raw_embeds_host_f16(
            self._engine,
            ids,
            n,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        )
        self._check(rc, "lookup_raw_embeds_f16")
        return out.view(np.float16)

    def sample(self, state: NativeRWKVState, params: SamplingConfig) -> int:
        assert self._lib is not None
        c_params = _CRwkvSampleParams(
            temperature=params.temperature,
            top_k=params.top_k,
            top_p=params.top_p,
            alpha_presence=params.alpha_presence,
            alpha_frequency=params.alpha_frequency,
            alpha_decay=params.alpha_decay,
        )
        out_tok = ctypes.c_int32(0)
        rc = self._lib.rwkv_duplex_sample(
            state.ptr, ctypes.byref(c_params), ctypes.byref(out_tok)
        )
        self._check(rc, "sample")
        return int(out_tok.value)

    def get_logits_f32(self, state: NativeRWKVState) -> np.ndarray:
        assert self._lib is not None
        out = np.empty((self._info.vocab_size,), dtype=np.float32)
        rc = self._lib.rwkv_duplex_get_logits_f32(
            state.ptr,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._info.vocab_size,
        )
        self._check(rc, "get_logits_f32")
        return out

    def get_token_logits_f32(
        self, state: NativeRWKVState, token_ids: Sequence[int]
    ) -> np.ndarray:
        assert self._lib is not None
        n = len(token_ids)
        ids = (ctypes.c_int32 * n)(*(int(x) for x in token_ids))
        out = np.empty((n,), dtype=np.float32)
        rc = self._lib.rwkv_duplex_get_token_logits_f32(
            state.ptr,
            ids,
            n,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self._check(rc, "get_token_logits_f32")
        return out

    def create_native_ring(self, capacity: int) -> ctypes.c_void_p:
        assert self._lib is not None and self._engine is not None
        ptr = self._lib.rwkv_duplex_ring_create(self._engine, int(capacity))
        if not ptr:
            raise RWKVBackendError(f"ring_create failed: {self._last_error()}")
        return ctypes.c_void_p(ptr)

    def capture_native_ring(
        self, ring: ctypes.c_void_p, slot_index: int, state: NativeRWKVState
    ) -> float:
        assert self._lib is not None
        elapsed_ms = ctypes.c_double(0.0)
        rc = self._lib.rwkv_duplex_ring_capture(
            ring, int(slot_index), state.ptr, ctypes.byref(elapsed_ms)
        )
        self._check(rc, "ring_capture")
        return float(elapsed_ms.value)

    def restore_native_ring(
        self,
        ring: ctypes.c_void_p,
        slot_index: int,
        state: NativeRWKVState,
        restore_sampler_penalties: bool = False,
    ) -> float:
        assert self._lib is not None
        elapsed_ms = ctypes.c_double(0.0)
        rc = self._lib.rwkv_duplex_ring_restore(
            ring,
            int(slot_index),
            state.ptr,
            1 if restore_sampler_penalties else 0,
            ctypes.byref(elapsed_ms),
        )
        self._check(rc, "ring_restore")
        return float(elapsed_ms.value)

    def ring_bytes_per_slot(self, ring: ctypes.c_void_p) -> int:
        assert self._lib is not None
        out = ctypes.c_uint64(0)
        rc = self._lib.rwkv_duplex_ring_bytes_per_slot(ring, ctypes.byref(out))
        self._check(rc, "ring_bytes_per_slot")
        return int(out.value)

    def destroy_native_ring(self, ring: ctypes.c_void_p) -> None:
        if self._lib is not None and ring:
            self._lib.rwkv_duplex_ring_destroy(ring)

    def vram_info_mb(self) -> tuple[float, float] | None:
        if self._lib is None:
            return None
        free_b = ctypes.c_uint64(0)
        total_b = ctypes.c_uint64(0)
        rc = self._lib.rwkv_duplex_cuda_mem_info(
            ctypes.byref(free_b), ctypes.byref(total_b)
        )
        if rc != 0:
            return None
        used_mb = (total_b.value - free_b.value) / (1024.0 * 1024.0)
        total_mb = total_b.value / (1024.0 * 1024.0)
        return used_mb, total_mb

    def close(self) -> None:
        if self._lib is not None and self._engine is not None:
            self._lib.rwkv_duplex_engine_destroy(self._engine)
            self._engine = None
        for cookie in self._dll_cookies:
            try:
                cookie.close()
            except Exception:
                pass
        self._dll_cookies.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Deterministic CPU Mock Backend (for fast unit tests without GPU weights)
# ---------------------------------------------------------------------------


@dataclass
class _MockState:
    history_tokens: list[int]
    decay_factor: float
    logits: np.ndarray
    elapsed: int = 0
    reply_cursor: int = 0
    scripted_reply_tokens: list[int] | None = None


class MockRWKVBackend:
    """Fast, deterministic mock RWKV backend simulating RNN decay & state rollback."""

    def __init__(self, vocab_size: int = 4096, hidden_size: int = 256) -> None:
        self._vocab = vocab_size
        self._hidden = hidden_size
        self._info = ModelInfo(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=4,
            use_wkv32=False,
            shift_bytes=4 * 2 * hidden_size * 2,
            wkv_bytes=4 * (hidden_size // 64) * 64 * 64 * 2,
            elapsed_bytes=4,
            total_state_bytes=4 * 2 * hidden_size * 2 + 4 * (hidden_size // 64) * 64 * 64 * 2 + 4,
        )
        self._scripted_reply = "好的，我明白了，这是实时全双工测试回复，你可以随时打断我。"

    @property
    def name(self) -> str:
        return "MockRWKVBackend (CPU)"

    @property
    def info(self) -> ModelInfo:
        return self._info

    def set_scripted_reply(self, text: str) -> None:
        self._scripted_reply = text

    def encode(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        return [b + 1 for b in raw]

    def decode(self, token_ids: Sequence[int]) -> str:
        raw = bytes((int(t) - 1) & 0xFF for t in token_ids if 1 <= int(t) <= 256)
        return raw.decode("utf-8", errors="replace")

    def create_state(self) -> _MockState:
        return _MockState(
            history_tokens=[],
            decay_factor=1.0,
            logits=np.zeros((self._vocab,), dtype=np.float32),
            elapsed=0,
        )

    def load_state_pth(self, pth_path: str) -> _MockState:
        return self.create_state()

    def reset_state(self, state: _MockState) -> None:
        state.history_tokens.clear()
        state.decay_factor = 1.0
        state.logits.fill(0.0)
        state.elapsed = 0
        state.reply_cursor = 0
        state.scripted_reply_tokens = None

    def reset_sampler(self, state: _MockState) -> None:
        state.reply_cursor = 0
        state.scripted_reply_tokens = None

    def copy_state_d2d(self, src: _MockState, dst: _MockState) -> None:
        dst.history_tokens = list(src.history_tokens)
        dst.decay_factor = src.decay_factor
        dst.logits = src.logits.copy()
        dst.elapsed = src.elapsed
        dst.reply_cursor = src.reply_cursor
        dst.scripted_reply_tokens = (
            list(src.scripted_reply_tokens) if src.scripted_reply_tokens is not None else None
        )

    def get_elapsed(self, state: _MockState) -> int:
        return state.elapsed

    def destroy_state(self, state: _MockState) -> None:
        pass

    def _recompute_logits(self, state: _MockState) -> None:
        digest = hashlib.sha256(
            bytes(t & 0xFF for t in state.history_tokens[-64:])
        ).digest()
        seed = int.from_bytes(digest[:4], "little")
        rng = np.random.default_rng(seed)
        state.logits = (rng.standard_normal(self._vocab).astype(np.float32)) * state.decay_factor

    def forward_prefill(
        self, state: _MockState, token_ids: Sequence[int], chunk_size: int = 128
    ) -> None:
        for tid in token_ids:
            self.forward_decode(state, int(tid))

    def forward_decode(self, state: _MockState, token_id: int) -> None:
        state.history_tokens.append(int(token_id))
        state.elapsed += 1
        state.decay_factor *= 0.999
        self._recompute_logits(state)

    def forward_embeds_f16(
        self, state: _MockState, embeds_f16: np.ndarray, apply_ln0: bool = True
    ) -> None:
        for row in embeds_f16:
            tok = int(abs(float(np.sum(row))) * 100) % 250 + 1
            self.forward_decode(state, tok)

    def forward_embeds_device_ptr(
        self, state: _MockState, device_ptr: int, seq_len: int, apply_ln0: bool = True
    ) -> None:
        for i in range(seq_len):
            self.forward_decode(state, (device_ptr + i) % 250 + 1)

    def lookup_raw_embeds_f16(self, token_ids: Sequence[int]) -> np.ndarray:
        return np.zeros((len(token_ids), self._hidden), dtype=np.float16)

    def sample(self, state: _MockState, params: SamplingConfig) -> int:
        if state.scripted_reply_tokens is None:
            state.scripted_reply_tokens = self.encode(self._scripted_reply) + [0]
            state.reply_cursor = 0
        if state.reply_cursor < len(state.scripted_reply_tokens):
            tok = state.scripted_reply_tokens[state.reply_cursor]
            state.reply_cursor += 1
            return tok
        return 0

    def get_logits_f32(self, state: _MockState) -> np.ndarray:
        return state.logits.copy()

    def get_token_logits_f32(
        self, state: _MockState, token_ids: Sequence[int]
    ) -> np.ndarray:
        return np.array([state.logits[int(i)] for i in token_ids], dtype=np.float32)

    def create_native_ring(self, capacity: int) -> list[_MockState | None]:
        return [None] * capacity

    def capture_native_ring(
        self, ring: list[_MockState | None], slot_index: int, state: _MockState
    ) -> float:
        t0 = time.perf_counter()
        ring[slot_index] = copy.deepcopy(state)
        return (time.perf_counter() - t0) * 1000.0

    def restore_native_ring(
        self,
        ring: list[_MockState | None],
        slot_index: int,
        state: _MockState,
        restore_sampler_penalties: bool = False,
    ) -> float:
        t0 = time.perf_counter()
        snap = ring[slot_index]
        if snap is None:
            raise RuntimeError(f"Empty mock ring slot {slot_index}")
        self.copy_state_d2d(snap, state)
        if not restore_sampler_penalties:
            self.reset_sampler(state)
        return (time.perf_counter() - t0) * 1000.0

    def ring_bytes_per_slot(self, ring: list[_MockState | None]) -> int:
        return self._info.total_state_bytes

    def destroy_native_ring(self, ring: list[_MockState | None]) -> None:
        ring.clear()

    def vram_info_mb(self) -> tuple[float, float] | None:
        return None

    def close(self) -> None:
        pass


def create_rwkv_backend(config: RWKVConfig) -> RWKVBackend:
    if config.backend == "mock":
        return MockRWKVBackend()
    return NativeRWKVBackend(config)
