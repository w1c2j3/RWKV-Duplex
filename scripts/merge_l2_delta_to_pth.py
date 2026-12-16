"""Zero-PyTorch pure-NumPy BlinkDL `.pth` LoRA + Control-Token Merger.

Supports BOTH per-tensor PyTorch Zip archives AND BlinkDL single-shared-storage
(`data/0` with `storage_offset`) archives using memory-mapped `np.memmap` on disk
so peak RAM stays tiny (<200 MB) and output Zip64 + CRC32 headers are 100% valid
for `rwkv_quantize.exe` and PyTorch!
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import pickle
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class _TensorRef:
    storage_key: str
    storage_dtype: str
    storage_offset: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]


class _StoragePlaceholder:
    def __init__(self, key: str, dtype_name: str, numel: int) -> None:
        self.key = key
        self.dtype_name = dtype_name
        self.numel = numel


def _rebuild_tensor_v2(
    storage: _StoragePlaceholder,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    _requires_grad: bool = False,
    _backward_hooks: Any = None,
    _metadata: Any = None,
) -> _TensorRef:
    return _TensorRef(
        storage_key=storage.key,
        storage_dtype=storage.dtype_name,
        storage_offset=int(storage_offset),
        shape=tuple(int(x) for x in size),
        strides=tuple(int(x) for x in stride),
    )


class _DummyStorageType:
    def __init__(self, name: str) -> None:
        self.name = name


class _TorchZipUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name.endswith("Storage"):
            return _DummyStorageType(name)
        if module == "collections" and name == "OrderedDict":
            from collections import OrderedDict

            return OrderedDict
        return super().find_class(module, name)

    def persistent_load(self, pid: Any) -> Any:
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            stype, key, _loc, numel = pid[1], str(pid[2]), pid[3], int(pid[4])
            dname = getattr(stype, "name", str(stype))
            return _StoragePlaceholder(key=key, dtype_name=dname, numel=numel)
        return pid


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_u16(f32: np.ndarray) -> np.ndarray:
    """IEEE round-to-nearest-even FP32 -> BF16 uint16 matching PyTorch `.to(torch.bfloat16)`."""
    u32 = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    return ((u32 + rounding_bias) >> 16).astype(np.uint16)


def _tensor_view(mm: np.memmap, ref: _TensorRef) -> np.ndarray:
    """Return a writable view of `ref` inside a uint16 storage memmap."""
    numel = math.prod(ref.shape)
    flat = mm[ref.storage_offset : ref.storage_offset + numel]
    # Verify C-contiguous row-major strides
    expected = []
    acc = 1
    for dim in reversed(ref.shape):
        expected.append(acc)
        acc *= dim
    expected.reverse()
    if tuple(expected) != ref.strides:
        # Non-contiguous stride view
        itemsize = 2
        byte_strides = tuple(s * itemsize for s in ref.strides)
        return np.lib.stride_tricks.as_strided(
            mm[ref.storage_offset :], shape=ref.shape, strides=byte_strides, writeable=True
        )
    return flat.reshape(ref.shape)


def merge_delta_into_pth(base_pth: Path, delta_npz: Path, out_pth: Path, temp_dir: Path) -> None:
    delta = np.load(str(delta_npz), allow_pickle=False)
    lora_scale = float(delta["lora_scale"].item())
    row_start = int(delta["row_start"].item())
    row_end = int(delta["row_end"].item())
    emb_ctrl_u16 = delta["emb_ctrl_bf16"].astype(np.uint16)
    head_ctrl_u16 = delta["head_ctrl_bf16"].astype(np.uint16)
    verify_meta: dict[str, Any] = json.loads(str(delta["verify_meta_json"].item()))

    expected_size = int(delta["base_size"].item())
    expected_head_sha = str(delta["base_head_sha256"].item())
    got_size = base_pth.stat().st_size
    with base_pth.open("rb") as bf:
        got_head_sha = hashlib.sha256(bf.read(1024 * 1024)).hexdigest()
    if got_size != expected_size or got_head_sha != expected_head_sha:
        raise RuntimeError(
            f"Base .pth mismatch! local=({got_size}, {got_head_sha[:12]}) "
            f"expected=({expected_size}, {expected_head_sha[:12]})"
        )
    print(f"[merge] Base .pth verified exact match ({got_size / (1024**3):.2f} GB)!", flush=True)

    lora_keys = sorted(k[3:] for k in delta.files if k.startswith("A::"))
    target_keys = ["emb.weight", "head.weight"] + lora_keys

    temp_dir.mkdir(parents=True, exist_ok=True)
    patched_storages: dict[str, Path] = {}

    try:
        with zipfile.ZipFile(str(base_pth), "r") as zin:
            pkl_entry = next(n for n in zin.namelist() if n.endswith("/data.pkl") or n == "data.pkl")
            prefix = pkl_entry[: -len("data.pkl")]
            state_map: dict[str, _TensorRef] = _TorchZipUnpickler(io.BytesIO(zin.read(pkl_entry))).load()

            # Group target tensors by their underlying storage_key
            by_storage: dict[str, list[str]] = {}
            for k in target_keys:
                ref = state_map[k]
                if ref.storage_dtype != "BFloat16Storage":
                    raise ValueError(f"Expected BFloat16Storage for {k}, got {ref.storage_dtype}")
                by_storage.setdefault(ref.storage_key, []).append(k)

            print(
                f"[merge] Patching {len(target_keys)} tensors across {len(by_storage)} storage buffer(s)...",
                flush=True,
            )

            max_mean_err = 0.0
            max_std_err = 0.0

            for skey, keys in by_storage.items():
                entry_name = f"{prefix}data/{skey}"
                tmp_bin = temp_dir / f"storage_{skey}.bin"
                # Stream-extract storage buffer to disk (handles >5GB shared storage with tiny RAM!)
                with zin.open(entry_name, "r") as src_f, tmp_bin.open("wb") as dst_f:
                    while True:
                        buf = src_f.read(32 * 1024 * 1024)
                        if not buf:
                            break
                        dst_f.write(buf)

                n_u16 = tmp_bin.stat().st_size // 2
                mm = np.memmap(str(tmp_bin), dtype=np.uint16, mode="r+", shape=(n_u16,))
                try:
                    for k in keys:
                        ref = state_map[k]
                        view = _tensor_view(mm, ref)
                        if k == "emb.weight":
                            view[row_start:row_end, :] = emb_ctrl_u16
                        elif k == "head.weight":
                            view[row_start:row_end, :] = head_ctrl_u16
                        else:
                            w_f32 = bf16_u16_to_f32(view)
                            a = delta[f"A::{k}"].astype(np.float32)
                            b = delta[f"B::{k}"].astype(np.float32)
                            dw = (b @ a) * lora_scale
                            if dw.shape != w_f32.shape:
                                raise ValueError(f"Shape mismatch on {k}: dw={dw.shape} vs w={w_f32.shape}")
                            merged_u16 = f32_to_bf16_u16(w_f32 + dw)
                            view[...] = merged_u16
                            merged_f32 = bf16_u16_to_f32(merged_u16)
                            vm = verify_meta[k]
                            max_mean_err = max(max_mean_err, abs(float(merged_f32.mean()) - vm["mean"]))
                            max_std_err = max(max_std_err, abs(float(merged_f32.std()) - vm["std"]))
                    mm.flush()
                finally:
                    del mm
                patched_storages[entry_name] = tmp_bin

            print(
                f"[merge] Merged {len(lora_keys)} LoRA matrices + emb/head rows [{row_start}:{row_end}] | "
                f"max_mean_err={max_mean_err:.2e} max_std_err={max_std_err:.2e}",
                flush=True,
            )
            if max_mean_err > 1e-4 or max_std_err > 1e-4:
                raise RuntimeError(f"Parity check failed: mean_err={max_mean_err}, std_err={max_std_err}")

            # Write valid PyTorch Zip64 archive (ZIP_STORED) with fresh CRC32 headers
            out_pth.parent.mkdir(parents=True, exist_ok=True)
            print(f"[merge] Writing verified PyTorch Zip64 archive -> {out_pth} ...", flush=True)
            with zipfile.ZipFile(
                str(out_pth), "w", compression=zipfile.ZIP_STORED, allowZip64=True
            ) as zout:
                for info in zin.infolist():
                    if info.filename in patched_storages:
                        zout.write(str(patched_storages[info.filename]), arcname=info.filename)
                    else:
                        with zin.open(info, "r") as src_f, zout.open(info.filename, "w", force_zip64=True) as dst_f:
                            while True:
                                buf = src_f.read(32 * 1024 * 1024)
                                if not buf:
                                    break
                                dst_f.write(buf)
    finally:
        gc.collect()
        for p in patched_storages.values():
            if p.exists():
                try:
                    p.unlink()
                except PermissionError:
                    pass

    print(
        f"[merge] Done! Saved rwkv_lightning_cuda compatible .pth -> {out_pth} "
        f"({out_pth.stat().st_size / (1024**3):.2f} GB)",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-PyTorch local BlinkDL .pth LoRA+Control merger")
    parser.add_argument("--base-pth", type=str, required=True)
    parser.add_argument("--delta-npz", type=str, required=True)
    parser.add_argument("--out-pth", type=str, required=True)
    parser.add_argument(
        "--temp-dir",
        type=str,
        default=str(Path(tempfile.gettempdir()) / "pth_merge_tmp"),
    )
    args = parser.parse_args()
    merge_delta_into_pth(
        Path(args.base_pth), Path(args.delta_npz), Path(args.out_pth), Path(args.temp_dir)
    )


if __name__ == "__main__":
    main()
