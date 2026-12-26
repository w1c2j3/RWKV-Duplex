#!/usr/bin/env python3
"""Packages the RWKV-SpeechChat Dual-Mode Mobile Offline Bundle (`models/mobile_bundle/`).

Produces a self-contained directory served by `python -m py_duplex serve` at `/mobile-bundle/`
so the Flutter App (e.g. on OnePlus 15 / SM8850) can download & verify all offline assets over LAN:
  - `voices_anime8/`   : 8 studio-dry 24 kHz anime anchor WAVs (~1.5 MB) + `voices.json`
  - `sensevoice_int8/` : SenseVoice-Small INT8 ONNX (`sherpa-onnx` Android/iOS ASR)
  - `zipvoice_int8/`   : ZipVoice-Distill INT8 ONNX + `espeak-ng-data/` (`sherpa-onnx` bilingual 8-voice TTS)
  - `vocab/`           : `rwkv_vocab_v20230424.txt`
  - `projectors/`      : Optional (`--include-projectors`) `content_proj.onnx`, `ctrl_input.onnx`, `ctrl_head.onnx`
                         (verified vs PyTorch; raw `.pth` training checkpoints are NEVER bundled)
  - `llm/`             : Optional RWKV-7 1.5B mobile weights (`.gguf` or QNN `.so`/`.bin`) if placed in bundle
  - `manifest.json`    : Explicit allowlisted paths, exact byte sizes, SHA-256 hashes, and target SoC metadata
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_duplex.voices import ANIME8_VOICES  # noqa: E402

ANIME_META = [(v.id, v.name_zh, v.tag) for v in ANIME8_VOICES]
FORBIDDEN_SUFFIXES = {".pth", ".pt", ".part", ".tmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def link_or_copy_tree(src_dir: Path, dst_dir: Path, bundle_dir: Path) -> List[str]:
    """Recursively links/copies a directory tree (e.g. `espeak-ng-data/`) and returns allowlisted relative paths."""
    exported: List[str] = []
    if not src_dir.is_dir():
        return exported
    for src_file in sorted(src_dir.rglob("*")):
        if not src_file.is_file() or src_file.suffix.lower() in FORBIDDEN_SUFFIXES:
            continue
        rel_sub = src_file.relative_to(src_dir)
        dst_file = dst_dir / rel_sub
        link_or_copy(src_file, dst_file)
        exported.append(dst_file.relative_to(bundle_dir).as_posix())
    return exported


def clean_stale_bundle_artifacts(bundle_dir: Path, include_projectors: bool) -> None:
    """Purges any stale `.pth` / `.part` / `.tmp` files (and `projectors/` when not requested)."""
    if not bundle_dir.exists():
        return
    if not include_projectors and (bundle_dir / "projectors").exists():
        shutil.rmtree(bundle_dir / "projectors", ignore_errors=True)
    for p in list(bundle_dir.rglob("*")):
        if (p.is_file() or p.is_symlink()) and (
            p.suffix.lower() in FORBIDDEN_SUFFIXES or p.name.endswith(".source.json")
        ):
            p.unlink(missing_ok=True)


def export_voices(models_dir: Path, bundle_dir: Path) -> List[str]:
    curated = models_dir / "datasets/anime8_curated/train_raw.jsonl"
    out_dir = bundle_dir / "voices_anime8"
    by_spk: Dict[str, List[Dict[str, Any]]] = {}
    if curated.is_file():
        for line in curated.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_spk.setdefault(r["speaker"], []).append(r)

    voices_out: List[Dict[str, Any]] = []
    exported_rels: List[str] = []
    for spk_id, name_zh, tag in ANIME_META:
        rows = [
            r
            for r in by_spk.get(spk_id, [])
            if r.get("text", "") and r["text"][0] not in "，。…！？、,.!?" and "、" not in r["text"][:4]
        ] or by_spk.get(spk_id, [])
        if not rows:
            continue
        # Pick cleanest mid-length studio clip (3.6-4.8s, clean balanced RMS ~0.09)
        best = min(
            rows,
            key=lambda r: abs(r.get("dur_s", 4.2) - 4.2) + abs(r.get("rms", 0.09) - 0.09) * 8.0,
        )
        raw_audio = Path(best["audio"])
        candidates = [raw_audio, models_dir / raw_audio, models_dir.parent / raw_audio, ROOT / raw_audio]
        src_wav = next((c for c in candidates if c.is_file()), None)
        if src_wav is None:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        dst_wav = out_dir / f"{spk_id}.wav"
        shutil.copy2(src_wav, dst_wav)
        rel_wav = f"voices_anime8/{spk_id}.wav"
        exported_rels.append(rel_wav)
        voices_out.append({
            "id": spk_id,
            "name": name_zh,
            "tag": tag,
            "wav": rel_wav,
            "prompt_text": best["text"],
            "dur_s": best.get("dur_s", 0.0),
        })
        print(
            f"  [voice] {spk_id:10s} ({name_zh}) dur={best.get('dur_s', 0):.2f}s | {best['text'][:28]}",
            flush=True,
        )

    if voices_out:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "voices.json").write_text(
            json.dumps({"voices": voices_out}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        exported_rels.append("voices_anime8/voices.json")
        return exported_rels

    # Preserve pre-populated studio voice anchors in `<bundle_dir>/voices_anime8` or `<models_dir>/voices_anime8`
    for pre_dir in (out_dir, models_dir / "voices_anime8"):
        meta_json = pre_dir / "voices.json"
        if not meta_json.is_file():
            continue
        try:
            parsed = json.loads(meta_json.read_text(encoding="utf-8"))
        except Exception:
            continue
        entries = parsed.get("voices") if isinstance(parsed, dict) else None
        if not entries:
            continue
        valid_rels: List[str] = []
        out_dir.mkdir(parents=True, exist_ok=True)
        for item in entries:
            spk_id = str(item.get("id", "")).strip()
            if not spk_id:
                continue
            src_w = pre_dir / f"{spk_id}.wav"
            dst_w = out_dir / f"{spk_id}.wav"
            if src_w.is_file():
                if src_w.resolve() != dst_w.resolve():
                    link_or_copy(src_w, dst_w)
                valid_rels.append(f"voices_anime8/{spk_id}.wav")
        if valid_rels:
            dst_meta = out_dir / "voices.json"
            if meta_json.resolve() != dst_meta.resolve():
                shutil.copy2(meta_json, dst_meta)
            valid_rels.append("voices_anime8/voices.json")
            print(f"  [voice] Reused {len(valid_rels) - 1} pre-packaged voice anchors from {pre_dir}", flush=True)
            return valid_rels

    return []


def export_projectors_onnx(models_dir: Path, bundle_dir: Path) -> List[str]:
    """Exports verified ONNX projectors (`content_proj.onnx`, `ctrl_input.onnx`, `ctrl_head.onnx`).

    NEVER copies or links raw `.pth` PyTorch checkpoints into `<bundle_dir>`.
    """
    import numpy as np
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    proj_dir = bundle_dir / "projectors"
    proj_dir.mkdir(parents=True, exist_ok=True)
    c_pth = models_dir / "puff_1p5b/content_proj_best.pth"
    k_pth = models_dir / "puff_1p5b/ctrl_adapter_best.pth"
    exported: List[str] = []

    if c_pth.is_file():
        t = torch.load(c_pth, map_location="cpu", weights_only=False)
        if all(f"content.audio_proj.{k}" in t for k in ("w1", "b1", "w2", "b2", "aud_bos", "aud_eos")):
            class ContentProjNet(nn.Module):
                def __init__(self, sd: Dict[str, Any]) -> None:
                    super().__init__()
                    self.w1 = nn.Parameter(sd["content.audio_proj.w1"].float())
                    self.b1 = nn.Parameter(sd["content.audio_proj.b1"].float())
                    self.w2 = nn.Parameter(sd["content.audio_proj.w2"].float())
                    self.b2 = nn.Parameter(sd["content.audio_proj.b2"].float())
                    self.aud_bos = nn.Parameter(sd["content.audio_proj.aud_bos"].float().view(1, -1))
                    self.aud_eos = nn.Parameter(sd["content.audio_proj.aud_eos"].float().view(1, -1))

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    h = torch.nn.functional.silu(torch.matmul(x, self.w1.t()) + self.b1)
                    y = torch.matmul(h, self.w2.t()) + self.b2
                    return torch.cat([self.aud_bos, y, self.aud_eos], dim=0)

            net = ContentProjNet(t).eval()
            dummy = torch.randn(10, t["content.audio_proj.w1"].shape[1])
            onnx_out = proj_dir / "content_proj.onnx"
            torch.onnx.export(
                net,
                dummy,
                str(onnx_out),
                input_names=["stacked_sv"],
                output_names=["audio_embeds"],
                dynamic_axes={"stacked_sv": {0: "n_stack"}, "audio_embeds": {0: "n_out"}},
                opset_version=17,
                dynamo=False,
            )
            sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
            out_ort = sess.run(None, {"stacked_sv": dummy.numpy()})[0]
            diff = float(np.max(np.abs(out_ort - net(dummy).detach().numpy())))
            exported.append("projectors/content_proj.onnx")
            print(
                f"  [onnx] content_proj.onnx OK (max_abs_diff={diff:.2e}, size={onnx_out.stat().st_size / 1024 / 1024:.1f} MB)",
                flush=True,
            )

    if k_pth.is_file():
        t = torch.load(k_pth, map_location="cpu", weights_only=False)
        if "ctrl.audio_adapter.w1" in t and "ctrl.turn_head.weight" in t:
            class CtrlInputNet(nn.Module):
                def __init__(self, sd: Dict[str, Any]) -> None:
                    super().__init__()
                    self.w1 = nn.Parameter(sd["ctrl.audio_adapter.w1"].float())
                    self.b1 = nn.Parameter(sd["ctrl.audio_adapter.b1"].float())
                    self.w2 = nn.Parameter(sd["ctrl.audio_adapter.w2"].float())
                    self.b2 = nn.Parameter(sd["ctrl.audio_adapter.b2"].float())
                    self.ew = nn.Parameter(sd["ctrl.emo_evt_proj.weight"].float())
                    self.eb = nn.Parameter(sd["ctrl.emo_evt_proj.bias"].float())
                    self.pw = nn.Parameter(sd["ctrl.prosody_proj.weight"].float())
                    self.pb = nn.Parameter(sd["ctrl.prosody_proj.bias"].float())
                    self.ag = nn.Parameter(sd["ctrl.agent_state_emb"].float())

                def forward(
                    self, ac: torch.Tensor, pr: torch.Tensor, pros: torch.Tensor, ag_idx: torch.Tensor
                ) -> torch.Tensor:
                    h = torch.nn.functional.silu(torch.matmul(ac, self.w1.t()) + self.b1)
                    z = torch.matmul(h, self.w2.t()) + self.b2
                    z = z + (torch.matmul(pr, self.ew.t()) + self.eb)
                    z = z + (torch.matmul(pros, self.pw.t()) + self.pb)
                    z = z + torch.nn.functional.embedding(ag_idx, self.ag)
                    return z

            class CtrlHeadNet(nn.Module):
                def __init__(self, sd: Dict[str, Any]) -> None:
                    super().__init__()
                    self.hw = nn.Parameter(sd["ctrl.turn_head.weight"].float())
                    self.hb = nn.Parameter(sd["ctrl.turn_head.bias"].float())

                def forward(self, h: torch.Tensor) -> torch.Tensor:
                    return torch.softmax(torch.matmul(h, self.hw.t()) + self.hb, dim=-1)

            c_in = CtrlInputNet(t).eval()
            d_ac = torch.randn(1, 512)
            d_pr = torch.randn(1, 1024)
            d_pros = torch.randn(1, 8)
            d_ag = torch.tensor([1], dtype=torch.long)
            onnx_in = proj_dir / "ctrl_input.onnx"
            torch.onnx.export(
                c_in,
                (d_ac, d_pr, d_pros, d_ag),
                str(onnx_in),
                input_names=["ac", "pr", "prosody", "agent_state"],
                output_names=["z_embed"],
                opset_version=17,
                dynamo=False,
            )
            c_hd = CtrlHeadNet(t).eval()
            d_h = torch.randn(1, t["ctrl.turn_head.weight"].shape[1])
            onnx_hd = proj_dir / "ctrl_head.onnx"
            torch.onnx.export(
                c_hd,
                d_h,
                str(onnx_hd),
                input_names=["rwkv_hidden"],
                output_names=["ctrl_probs"],
                opset_version=17,
                dynamo=False,
            )
            s1 = ort.InferenceSession(str(onnx_in), providers=["CPUExecutionProvider"])
            o1 = s1.run(
                None,
                {"ac": d_ac.numpy(), "pr": d_pr.numpy(), "prosody": d_pros.numpy(), "agent_state": d_ag.numpy()},
            )[0]
            diff1 = float(np.max(np.abs(o1 - c_in(d_ac, d_pr, d_pros, d_ag).detach().numpy())))
            s2 = ort.InferenceSession(str(onnx_hd), providers=["CPUExecutionProvider"])
            o2 = s2.run(None, {"rwkv_hidden": d_h.numpy()})[0]
            diff2 = float(np.max(np.abs(o2 - c_hd(d_h).detach().numpy())))
            exported.extend(["projectors/ctrl_input.onnx", "projectors/ctrl_head.onnx"])
            print(
                f"  [onnx] ctrl_input.onnx OK (diff={diff1:.2e}, {onnx_in.stat().st_size / 1024 / 1024:.1f} MB) | "
                f"ctrl_head.onnx OK (diff={diff2:.2e}, {onnx_hd.stat().st_size / 1024:.1f} KB)",
                flush=True,
            )

    return exported


def stage_core_runtime_assets(models_dir: Path, bundle_dir: Path) -> List[str]:
    """Stages SenseVoice INT8, ZipVoice INT8 (+ recursive `espeak-ng-data/`), vocab, and optional mobile LLM weights."""
    exported: List[str] = []

    sv_src = models_dir / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    if sv_src.is_dir():
        for fn in ("model.int8.onnx", "tokens.txt"):
            if (sv_src / fn).is_file():
                link_or_copy(sv_src / fn, bundle_dir / "sensevoice_int8" / fn)
                exported.append(f"sensevoice_int8/{fn}")

    zv_src = models_dir / "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
    if zv_src.is_dir():
        for fn in ("encoder.int8.onnx", "decoder.int8.onnx", "vocos_24khz.onnx", "tokens.txt", "lexicon.txt"):
            if (zv_src / fn).is_file():
                link_or_copy(zv_src / fn, bundle_dir / "zipvoice_int8" / fn)
                exported.append(f"zipvoice_int8/{fn}")
        espeak_rels = link_or_copy_tree(
            zv_src / "espeak-ng-data",
            bundle_dir / "zipvoice_int8/espeak-ng-data",
            bundle_dir,
        )
        if espeak_rels:
            exported.extend(espeak_rels)
            print(f"  [zipvoice] Linked espeak-ng-data ({len(espeak_rels)} files)", flush=True)

    vocab_candidates = (
        models_dir / "rwkv_vocab_v20230424.txt",
        models_dir / "vocab/rwkv_vocab_v20230424.txt",
        ROOT / "src/rwkv/rwkv_vocab_v20230424.txt",
    )
    vocab_src = next((p for p in vocab_candidates if p.is_file()), None)
    if vocab_src is not None:
        dst_vocab = bundle_dir / "vocab/rwkv_vocab_v20230424.txt"
        if vocab_src.resolve() != dst_vocab.resolve():
            link_or_copy(vocab_src, dst_vocab)
        exported.append("vocab/rwkv_vocab_v20230424.txt")

    llm_dir = bundle_dir / "llm"
    if llm_dir.is_dir():
        for p in sorted(llm_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".gguf", ".so", ".bin"}:
                exported.append(p.relative_to(bundle_dir).as_posix())

    return exported


def check_missing_core_assets(allowed: Set[str], include_projectors: bool) -> List[str]:
    missing: List[str] = []
    if "vocab/rwkv_vocab_v20230424.txt" not in allowed:
        missing.append("vocab (vocab/rwkv_vocab_v20230424.txt)")
    if "voices_anime8/voices.json" not in allowed or not all(
        f"voices_anime8/{vid}.wav" in allowed for vid, _, _ in ANIME_META
    ):
        missing.append("voices_anime8 (8 anime voice WAV anchors + voices.json)")
    if not all(f"sensevoice_int8/{fn}" in allowed for fn in ("model.int8.onnx", "tokens.txt")):
        missing.append("sensevoice_int8 (model.int8.onnx + tokens.txt)")
    if not (
        all(
            f"zipvoice_int8/{fn}" in allowed
            for fn in ("encoder.int8.onnx", "decoder.int8.onnx", "vocos_24khz.onnx", "tokens.txt", "lexicon.txt")
        )
        and any(r.startswith("zipvoice_int8/espeak-ng-data/") for r in allowed)
    ):
        missing.append("zipvoice_int8 (ONNX models + tokens/lexicon + espeak-ng-data/)")
    if include_projectors and not all(
        f"projectors/{fn}" in allowed for fn in ("content_proj.onnx", "ctrl_input.onnx", "ctrl_head.onnx")
    ):
        missing.append("projectors (content_proj.onnx + ctrl_input.onnx + ctrl_head.onnx)")
    return missing


def write_allowlisted_manifest(bundle_dir: Path, allowed_rels: Sequence[str]) -> Dict[str, Any]:
    files: List[Dict[str, Any]] = []
    total_bytes = 0
    for rel in sorted(set(allowed_rels)):
        p = bundle_dir / rel
        if not p.is_file() or p.suffix.lower() in FORBIDDEN_SUFFIXES:
            continue
        sz = p.stat().st_size
        total_bytes += sz
        files.append({
            "path": rel,
            "url": f"/mobile-bundle/{rel}",
            "size": sz,
            "sha256": sha256_file(p),
        })

    manifest = {
        "schema": "rwkv-duplex-mobile-bundle-v1",
        "target_devices": ["OnePlus 15 (SM8850 / QNN HTP v81)", "Android arm64-v8a", "iOS arm64"],
        "recommended_backends": {
            "snapdragon_sm8850": "qnn_htp_v81",
            "android_universal": "llamacpp_gguf_q4_k_m",
            "ios": "web_rwkv_metal",
        },
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "files": files,
    }
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[bundle] READY: {len(files)} files, {manifest['total_mb']:.1f} MB -> {bundle_dir / 'manifest.json'}")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m py_duplex export-mobile",
        description="Export verified offline mobile bundle (SenseVoice INT8 + ZipVoice INT8/espeak-ng-data + 8 anime voices + vocab).",
    )
    ap.add_argument(
        "--models-dir",
        type=Path,
        default=ROOT / "models",
        help="Root models directory containing SenseVoice/ZipVoice/datasets (default: models/)",
    )
    ap.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Destination mobile bundle directory (default: <models-dir>/mobile_bundle)",
    )
    ap.add_argument(
        "--include-projectors",
        action="store_true",
        help="Also export optional Zero-ASR ONNX projectors (content_proj.onnx, ctrl_input.onnx, ctrl_head.onnx); never bundles .pth checkpoints",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with non-zero status if any required core assets (vocab, voices_anime8, sensevoice_int8, zipvoice_int8) are missing",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    models_dir: Path = args.models_dir
    bundle_dir: Path = args.bundle_dir if args.bundle_dir is not None else (models_dir / "mobile_bundle")

    bundle_dir.mkdir(parents=True, exist_ok=True)
    clean_stale_bundle_artifacts(bundle_dir, include_projectors=args.include_projectors)

    allowed_rels: List[str] = []

    print("[1/3] Exporting 8 studio anime voice anchors...", flush=True)
    allowed_rels.extend(export_voices(models_dir, bundle_dir))

    if args.include_projectors:
        print("[2/3] Exporting optional ONNX projectors (no raw .pth checkpoints)...", flush=True)
        allowed_rels.extend(export_projectors_onnx(models_dir, bundle_dir))
    else:
        print("[2/3] Skipping optional ONNX projectors (pass --include-projectors to include)...", flush=True)

    print("[3/3] Staging offline runtime assets & building allowlisted manifest...", flush=True)
    allowed_rels.extend(stage_core_runtime_assets(models_dir, bundle_dir))
    clean_stale_bundle_artifacts(bundle_dir, include_projectors=args.include_projectors)

    missing = check_missing_core_assets(set(allowed_rels), include_projectors=args.include_projectors)
    if missing:
        msg = "[bundle] Missing core mobile bundle assets:\n  - " + "\n  - ".join(missing)
        if args.strict:
            print(f"{msg}\n[bundle] Aborting due to --strict.", file=sys.stderr, flush=True)
            return 1
        print(f"{msg}\n[bundle] Continuing in non-strict mode (pass --strict to fail).", file=sys.stderr, flush=True)

    write_allowlisted_manifest(bundle_dir, allowed_rels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
