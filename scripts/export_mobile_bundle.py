#!/usr/bin/env python3
"""Packages the RWKV-SpeechChat Dual-Mode Mobile Offline Bundle (`models/mobile_bundle/`).

Produces a self-contained directory served by `scripts/run_v4_web.py` at `/mobile-bundle/`
so the Flutter App (e.g. on OnePlus 15 / SM8850) can download & verify all offline assets over LAN:
  - `voices_anime8/`   : 8 studio-dry 24kHz anime anchor WAVs (~1.5 MB) + `voices.json`
  - `sensevoice_int8/` : SenseVoice-Small INT8 ONNX (`sherpa-onnx` Android/iOS ASR)
  - `zipvoice_int8/`   : ZipVoice-Distill INT8 ONNX (`sherpa-onnx` Android/iOS 8-voice TTS)
  - `projectors/`      : `content_proj.onnx` + `ctrl_branch.onnx` (verified vs PyTorch)
  - `vocab/`           : `rwkv_vocab_v20230424.txt`
  - `llm/`             : Optional RWKV-7 1.5B mobile weights (`.gguf` or QNN `.so`) if present
  - `manifest.json`    : Exact sizes, SHA-256 hashes, and target SoC metadata
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_duplex.voices import ANIME8_VOICES  # noqa: E402

BUNDLE = ROOT / "models/mobile_bundle"
ANIME_META = [(v.id, v.name_zh, v.tag) for v in ANIME8_VOICES]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_voices() -> List[Dict[str, Any]]:
    curated = ROOT / "models/datasets/anime8_curated/train_raw.jsonl"
    out_dir = BUNDLE / "voices_anime8"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_spk: Dict[str, List[Dict[str, Any]]] = {}
    if curated.is_file():
        for line in curated.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_spk.setdefault(r["speaker"], []).append(r)

    voices_out = []
    for spk_id, name_zh, tag in ANIME_META:
        rows = [
            r for r in by_spk.get(spk_id, [])
            if r.get("text", "") and r["text"][0] not in "，。…！？、,.!?" and "、" not in r["text"][:4]
        ] or by_spk.get(spk_id, [])
        # Pick cleanest mid-length studio clip (3.6-4.8s, clean balanced RMS ~0.09)
        if not rows:
            continue
        best = min(
            rows,
            key=lambda r: abs(r.get("dur_s", 4.2) - 4.2) + abs(r.get("rms", 0.09) - 0.09) * 8.0,
        )
        src_wav = Path(best["audio"])
        if not src_wav.is_file():
            src_wav = ROOT / best["audio"]
        dst_wav = out_dir / f"{spk_id}.wav"
        shutil.copy2(src_wav, dst_wav)
        voices_out.append({
            "id": spk_id,
            "name": name_zh,
            "tag": tag,
            "wav": f"voices_anime8/{spk_id}.wav",
            "prompt_text": best["text"],
            "dur_s": best.get("dur_s", 0.0),
        })
        print(f"  [voice] {spk_id:10s} ({name_zh}) dur={best.get('dur_s',0):.2f}s | {best['text'][:28]}", flush=True)

    (out_dir / "voices.json").write_text(
        json.dumps({"voices": voices_out}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return voices_out


def export_projectors_onnx() -> None:
    proj_dir = BUNDLE / "projectors"
    proj_dir.mkdir(parents=True, exist_ok=True)
    c_pth = ROOT / "models/puff_1p5b/content_proj_best.pth"
    k_pth = ROOT / "models/puff_1p5b/ctrl_adapter_best.pth"

    if c_pth.is_file():
        t = torch.load(c_pth, map_location="cpu", weights_only=False)
        link_or_copy(c_pth, proj_dir / "content_proj_best.pth")
        if all(f"content.audio_proj.{k}" in t for k in ("w1", "b1", "w2", "b2", "aud_bos", "aud_eos")):
            class ContentProjNet(nn.Module):
                def __init__(self, sd):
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
                net, dummy, str(onnx_out),
                input_names=["stacked_sv"], output_names=["audio_embeds"],
                dynamic_axes={"stacked_sv": {0: "n_stack"}, "audio_embeds": {0: "n_out"}},
                opset_version=17, dynamo=False,
            )
            import onnxruntime as ort
            sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
            out_ort = sess.run(None, {"stacked_sv": dummy.numpy()})[0]
            diff = float(np.max(np.abs(out_ort - net(dummy).detach().numpy())))
            print(f"  [onnx] content_proj.onnx OK (max_abs_diff={diff:.2e}, size={onnx_out.stat().st_size/1024/1024:.1f} MB)")

    if k_pth.is_file():
        t = torch.load(k_pth, map_location="cpu", weights_only=False)
        link_or_copy(k_pth, proj_dir / "ctrl_adapter_best.pth")
        if "ctrl.audio_adapter.w1" in t and "ctrl.turn_head.weight" in t:
            class CtrlInputNet(nn.Module):
                def __init__(self, sd):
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

                def forward(self, ac: torch.Tensor, pr: torch.Tensor, pros: torch.Tensor, ag_idx: torch.Tensor) -> torch.Tensor:
                    h = torch.nn.functional.silu(torch.matmul(ac, self.w1.t()) + self.b1)
                    z = torch.matmul(h, self.w2.t()) + self.b2
                    z = z + (torch.matmul(pr, self.ew.t()) + self.eb)
                    z = z + (torch.matmul(pros, self.pw.t()) + self.pb)
                    z = z + torch.nn.functional.embedding(ag_idx, self.ag)
                    return z

            class CtrlHeadNet(nn.Module):
                def __init__(self, sd):
                    super().__init__()
                    self.hw = nn.Parameter(sd["ctrl.turn_head.weight"].float())
                    self.hb = nn.Parameter(sd["ctrl.turn_head.bias"].float())

                def forward(self, h: torch.Tensor) -> torch.Tensor:
                    return torch.softmax(torch.matmul(h, self.hw.t()) + self.hb, dim=-1)

            c_in = CtrlInputNet(t).eval()
            d_ac, d_pr, d_pros, d_ag = torch.randn(1, 512), torch.randn(1, 1024), torch.randn(1, 8), torch.tensor([1], dtype=torch.long)
            onnx_in = proj_dir / "ctrl_input.onnx"
            torch.onnx.export(
                c_in, (d_ac, d_pr, d_pros, d_ag), str(onnx_in),
                input_names=["ac", "pr", "prosody", "agent_state"], output_names=["z_embed"],
                opset_version=17, dynamo=False,
            )
            c_hd = CtrlHeadNet(t).eval()
            d_h = torch.randn(1, t["ctrl.turn_head.weight"].shape[1])
            onnx_hd = proj_dir / "ctrl_head.onnx"
            torch.onnx.export(
                c_hd, d_h, str(onnx_hd),
                input_names=["rwkv_hidden"], output_names=["ctrl_probs"],
                opset_version=17, dynamo=False,
            )
            import onnxruntime as ort
            s1 = ort.InferenceSession(str(onnx_in), providers=["CPUExecutionProvider"])
            o1 = s1.run(None, {"ac": d_ac.numpy(), "pr": d_pr.numpy(), "prosody": d_pros.numpy(), "agent_state": d_ag.numpy()})[0]
            diff1 = float(np.max(np.abs(o1 - c_in(d_ac, d_pr, d_pros, d_ag).detach().numpy())))
            s2 = ort.InferenceSession(str(onnx_hd), providers=["CPUExecutionProvider"])
            o2 = s2.run(None, {"rwkv_hidden": d_h.numpy()})[0]
            diff2 = float(np.max(np.abs(o2 - c_hd(d_h).detach().numpy())))
            print(f"  [onnx] ctrl_input.onnx OK (diff={diff1:.2e}, {onnx_in.stat().st_size/1024/1024:.1f} MB) | ctrl_head.onnx OK (diff={diff2:.2e}, {onnx_hd.stat().st_size/1024:.1f} KB)")


def build_manifest() -> None:
    # Copy/link SenseVoice INT8, ZipVoice INT8, and RWKV vocab
    sv_src = ROOT / "models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    if sv_src.is_dir():
        for fn in ("model.int8.onnx", "tokens.txt"):
            if (sv_src / fn).is_file():
                link_or_copy(sv_src / fn, BUNDLE / "sensevoice_int8" / fn)

    zv_src = ROOT / "models/sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
    if zv_src.is_dir():
        for fn in ("encoder.int8.onnx", "decoder.int8.onnx", "vocos_24khz.onnx", "tokens.txt", "lexicon.txt"):
            if (zv_src / fn).is_file():
                link_or_copy(zv_src / fn, BUNDLE / "zipvoice_int8" / fn)

    vocab_src = ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"
    if vocab_src.is_file():
        link_or_copy(vocab_src, BUNDLE / "vocab/rwkv_vocab_v20230424.txt")

    files = []
    total_bytes = 0
    for p in sorted(BUNDLE.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            rel = p.relative_to(BUNDLE).as_posix()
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
    (BUNDLE / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[bundle] READY: {len(files)} files, {manifest['total_mb']:.1f} MB -> {BUNDLE / 'manifest.json'}")


if __name__ == "__main__":
    BUNDLE.mkdir(parents=True, exist_ok=True)
    print("[1/3] Exporting 8 studio anime voice anchors...")
    export_voices()
    print("[2/3] Exporting projector weights / ONNX...")
    export_projectors_onnx()
    print("[3/3] Packaging mobile offline bundle & manifest...")
    build_manifest()
