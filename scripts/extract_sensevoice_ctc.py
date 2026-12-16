"""Zero-PyTorch, minimal-bandwidth extractor for FunAudioLLM/SenseVoiceSmall CTC ASR head.

Uses HTTP Range requests on the HuggingFace PyTorch `.pt` ZIP archive so we only download
the zip central directory (~64 KB), `data.pkl` (~60 KB), and the 3 small tensors needed
for local CTC ASR (`embed.weight`, `ctc.ctc_lo.weight`, `ctc.ctc_lo.bias` ≈ 49 MB total
instead of the full 893 MB checkpoint), plus `chn_jpn_yue_eng_ko_spectok.bpe.model` (~400 KB)
parsed with a self-contained protobuf wire reader (zero `torch` or `sentencepiece` deps).
"""

from __future__ import annotations

import argparse
import io
import json
import pickle
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

HF_BASE = "https://huggingface.co/FunAudioLLM/SenseVoiceSmall/resolve/main"


def _http_get(url: str, byte_range: tuple[int, int] | None = None, timeout: int = 60) -> tuple[bytes, dict[str, str]]:
    headers = {"User-Agent": "RWKV-Full-Duplex/1.0"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
        meta = {k.lower(): v for k, v in resp.headers.items()}
        return data, meta


def _http_content_length(url: str) -> int:
    data, meta = _http_get(url, byte_range=(0, 0))
    del data
    cr = meta.get("content-range", "")
    if "/" in cr:
        return int(cr.split("/")[-1])
    return int(meta["content-length"])


@dataclass
class _ZipEntry:
    name: str
    compress_type: int
    comp_size: int
    uncomp_size: int
    local_header_offset: int


def _read_remote_zip_directory(url: str, total_size: int) -> dict[str, _ZipEntry]:
    tail_len = min(total_size, 131072)
    tail, _ = _http_get(url, (total_size - tail_len, total_size - 1))
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos < 0:
        raise RuntimeError("Could not find ZIP EOCD signature in remote model.pt")
    _, _, _, _, total_entries, cd_size, cd_offset = struct.unpack_from("<4sHHHHII", tail, eocd_pos)
    if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
        # ZIP64 EOCD locator sits 20 bytes before standard EOCD
        loc_pos = tail.rfind(b"PK\x06\x07", 0, eocd_pos)
        if loc_pos < 0:
            raise RuntimeError("ZIP64 locator missing")
        _, _, z64_off, _ = struct.unpack_from("<4sIQI", tail, loc_pos)
        z64, _ = _http_get(url, (z64_off, z64_off + 55))
        _, _, _, _, _, _, _, total_entries, cd_size, cd_offset = struct.unpack_from("<4sQHHIIQQQQ", z64, 0)

    cd_bytes, _ = _http_get(url, (cd_offset, cd_offset + cd_size - 1))
    entries: dict[str, _ZipEntry] = {}
    pos = 0
    while pos < len(cd_bytes):
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _sig, _vm, _vn, _flg, ctype, _mt, _md, _crc,
            csize, usize, nlen, elen, clen, _ds, _ia, _ea, lho,
        ) = struct.unpack_from("<4sHHHHHHIIIHHHHHII", cd_bytes, pos)
        name = cd_bytes[pos + 46 : pos + 46 + nlen].decode("utf-8")
        extra = cd_bytes[pos + 46 + nlen : pos + 46 + nlen + elen]
        # Handle ZIP64 extra field if needed
        if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF or lho == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                hid, hsz = struct.unpack_from("<HH", extra, ep)
                if hid == 0x0001:
                    fp = ep + 4
                    if usize == 0xFFFFFFFF:
                        usize = struct.unpack_from("<Q", extra, fp)[0]; fp += 8
                    if csize == 0xFFFFFFFF:
                        csize = struct.unpack_from("<Q", extra, fp)[0]; fp += 8
                    if lho == 0xFFFFFFFF:
                        lho = struct.unpack_from("<Q", extra, fp)[0]; fp += 8
                    break
                ep += 4 + hsz
        entries[name] = _ZipEntry(name, ctype, csize, usize, lho)
        pos += 46 + nlen + elen + clen
    return entries


def _fetch_zip_entry(url: str, entry: _ZipEntry) -> bytes:
    if entry.compress_type != 0:
        raise RuntimeError(f"Expected uncompressed ZIP_STORED entry for {entry.name}, got {entry.compress_type}")
    lh, _ = _http_get(url, (entry.local_header_offset, entry.local_header_offset + 29))
    _, _, _, _, _, _, _, _, _, nlen, elen = struct.unpack_from("<4sHHHHHIIIHH", lh, 0)
    data_start = entry.local_header_offset + 30 + nlen + elen
    data_end = data_start + entry.comp_size - 1
    data, _ = _http_get(url, (data_start, data_end), timeout=180)
    if len(data) != entry.uncomp_size:
        raise RuntimeError(f"Short read for {entry.name}: got {len(data)} vs {entry.uncomp_size}")
    return data


@dataclass
class _StorageRef:
    key: str
    dtype_name: str
    numel: int


@dataclass
class _TensorRef:
    storage: _StorageRef
    offset: int
    shape: tuple[int, ...]


def _parse_torch_data_pkl(pkl_bytes: bytes) -> dict[str, _TensorRef]:
    import collections

    def _rebuild_tensor_v2(storage: _StorageRef, offset: int, size: tuple[int, ...], *_args: Any) -> _TensorRef:
        return _TensorRef(storage=storage, offset=int(offset), shape=tuple(int(x) for x in size))

    def _rebuild_parameter(data: Any, *_args: Any) -> Any:
        return data

    class _DummyType:
        def __init__(self, name: str) -> None:
            self.__name__ = name

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return {"_dummy": self.__name__, "args": args, "kwargs": kwargs}

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if module == "torch._utils" and name == "_rebuild_parameter":
                return _rebuild_parameter
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            if module.startswith("torch"):
                return _DummyType(name)
            return super().find_class(module, name)

        def persistent_load(self, pid: Any) -> Any:
            # ('storage', StorageType, key, location, numel)
            if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                stype = pid[1]
                dname = getattr(stype, "__name__", str(stype))
                return _StorageRef(key=str(pid[2]), dtype_name=dname, numel=int(pid[4]))
            return pid

    obj = _Unpickler(io.BytesIO(pkl_bytes)).load()
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    return {k: v for k, v in obj.items() if isinstance(v, _TensorRef)}


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _parse_sentencepiece_pieces(bpe_bytes: bytes) -> list[str]:
    """Minimal protobuf wire-format parser extracting `ModelProto.pieces[].piece` strings."""
    pieces: list[str] = []
    pos = 0
    n = len(bpe_bytes)
    while pos < n:
        tag, pos = _read_varint(bpe_bytes, pos)
        field_no = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            _, pos = _read_varint(bpe_bytes, pos)
        elif wire_type == 1:
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(bpe_bytes, pos)
            payload = bpe_bytes[pos : pos + length]
            pos += length
            if field_no == 1:  # ModelProto.pieces (repeated SentencePiece)
                sp_pos = 0
                piece_str = ""
                while sp_pos < len(payload):
                    stag, sp_pos = _read_varint(payload, sp_pos)
                    sfield = stag >> 3
                    swire = stag & 0x07
                    if swire == 0:
                        _, sp_pos = _read_varint(payload, sp_pos)
                    elif swire == 1:
                        sp_pos += 8
                    elif swire == 2:
                        sl, sp_pos = _read_varint(payload, sp_pos)
                        if sfield == 1:  # SentencePiece.piece
                            piece_str = payload[sp_pos : sp_pos + sl].decode("utf-8", errors="replace")
                        sp_pos += sl
                    elif swire == 5:
                        sp_pos += 4
                    else:
                        break
                pieces.append(piece_str)
        elif wire_type == 5:
            pos += 4
        else:
            break
    return pieces


def _bytes_to_array(raw: bytes, ref: _TensorRef) -> np.ndarray:
    dtype_map = {
        "FloatStorage": np.float32,
        "HalfStorage": np.float16,
        "DoubleStorage": np.float64,
        "LongStorage": np.int64,
        "IntStorage": np.int32,
    }
    dt = dtype_map.get(ref.storage.dtype_name)
    if dt is None:
        raise ValueError(f"Unsupported storage dtype: {ref.storage.dtype_name}")
    arr = np.frombuffer(raw, dtype=dt)
    numel = int(np.prod(ref.shape))
    return arr[ref.offset : ref.offset + numel].reshape(ref.shape).copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract SenseVoiceSmall CTC ASR head + BPE vocab")
    parser.add_argument(
        "--out-npz",
        type=str,
        default="checkpoints/g1n-2.9b-l2/local_bundle/sensevoice_ctc.npz",
    )
    args = parser.parse_args()

    model_url = f"{HF_BASE}/model.pt"
    bpe_url = f"{HF_BASE}/chn_jpn_yue_eng_ko_spectok.bpe.model"

    print(f"[ctc-extract] Querying remote {model_url} ...")
    total_size = _http_content_length(model_url)
    print(f"[ctc-extract] Remote model.pt size = {total_size / (1024**2):.2f} MB (using HTTP Range)")
    entries = _read_remote_zip_directory(model_url, total_size)
    pkl_entry = next(e for name, e in entries.items() if name.endswith("data.pkl"))
    prefix = pkl_entry.name[: -len("data.pkl")]
    print(f"[ctc-extract] Fetching {pkl_entry.name} ({pkl_entry.comp_size / 1024:.1f} KB)...")
    tensor_map = _parse_torch_data_pkl(_fetch_zip_entry(model_url, pkl_entry))
    print(f"[ctc-extract] Indexed {len(tensor_map)} tensors in model.pt")

    needed = ["embed.weight", "ctc.ctc_lo.weight", "ctc.ctc_lo.bias"]
    arrays: dict[str, np.ndarray] = {}
    storage_cache: dict[str, bytes] = {}
    for k in needed:
        if k not in tensor_map:
            candidates = [tk for tk in tensor_map if "ctc" in tk or "embed" in tk]
            raise KeyError(f"Tensor {k!r} not found; candidates={candidates[:20]}")
        ref = tensor_map[k]
        s_name = f"{prefix}data/{ref.storage.key}"
        if s_name not in storage_cache:
            ent = entries[s_name]
            print(f"[ctc-extract] Range-fetching {k} ({s_name}, {ent.comp_size / (1024**2):.2f} MB)...")
            storage_cache[s_name] = _fetch_zip_entry(model_url, ent)
        arr = _bytes_to_array(storage_cache[s_name], ref)
        print(f"[ctc-extract]   {k}: shape={arr.shape}, dtype={arr.dtype}")
        arrays[k] = arr

    print(f"[ctc-extract] Fetching SentencePiece BPE vocab ({bpe_url})...")
    bpe_bytes, _ = _http_get(bpe_url)
    tokens = _parse_sentencepiece_pieces(bpe_bytes)
    vocab_dim = int(arrays["ctc.ctc_lo.weight"].shape[0])
    print(f"[ctc-extract] Parsed {len(tokens)} BPE tokens (ctc_lo vocab={vocab_dim}) | sample={tokens[20:30]}")
    if len(tokens) != vocab_dim:
        raise RuntimeError(f"Vocab mismatch: BPE has {len(tokens)} pieces vs ctc_lo {vocab_dim}")

    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        embed_weight=arrays["embed.weight"].astype(np.float32),
        ctc_weight_f16=arrays["ctc.ctc_lo.weight"].astype(np.float16),
        ctc_bias=arrays["ctc.ctc_lo.bias"].astype(np.float32),
        tokens_json=np.array(json.dumps(tokens, ensure_ascii=False)),
        lid_dict_json=np.array(
            json.dumps({"auto": 0, "zh": 3, "en": 4, "yue": 7, "ja": 11, "ko": 12, "nospeech": 13})
        ),
        textnorm_dict_json=np.array(json.dumps({"withitn": 14, "woitn": 15})),
    )
    print(
        f"[ctc-extract] Saved {out_path} ({out_path.stat().st_size / (1024**2):.2f} MB)!"
    )


if __name__ == "__main__":
    main()
