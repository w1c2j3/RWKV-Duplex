"""Export trained Phase 2 L2 audio frontend to lightweight local ONNX + NumPy bundle.

Runs on Colab (where PyTorch + FunASR are installed) after training so the local
Windows `RWKV-Full-Duplex` runtime can execute real-time 360ms L2 streaming with
ONLY `onnxruntime` + `numpy` + `scipy` + `rwkv_duplex_bridge.dll` (zero PyTorch
dependency and zero extra VRAM on RTX 5070 Ti).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def export_projector_npz(projector_pt: str | Path, out_npz: str | Path) -> Path:
    """Convert PyTorch `audio_projector.pt` to pure-NumPy `.npz`."""
    import torch

    ckpt = torch.load(str(projector_pt), map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    cfg = ckpt["config"]
    arrays: dict[str, Any] = {
        "config_json": np.array(json.dumps(cfg)),
    }
    for k, v in sd.items():
        arrays[k] = v.detach().float().cpu().numpy()
    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(out_path), **arrays)
    return out_path


def _parse_am_mvn(mvn_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse FunASR Kaldi-style `am.mvn` into `(add_shift, rescale)` float32 vectors."""
    lines = mvn_path.read_text(encoding="utf-8").splitlines()
    add_shift: np.ndarray | None = None
    rescale: np.ndarray | None = None
    mode = ""
    for line in lines:
        s = line.strip()
        if "<AddShift>" in s:
            mode = "shift"
            continue
        if "<Rescale>" in s:
            mode = "rescale"
            continue
        if "<LearnRateCoef>" in s:
            lb = s.find("[")
            rb = s.rfind("]")
            if lb != -1 and rb != -1:
                vals = np.fromstring(s[lb + 1 : rb], sep=" ", dtype=np.float32)
                if mode == "shift":
                    add_shift = vals
                elif mode == "rescale":
                    rescale = vals
    if add_shift is None or rescale is None:
        raise ValueError(f"Failed to parse AddShift/Rescale from {mvn_path}")
    return add_shift, rescale


def export_sensevoice_encoder_onnx(
    out_dir: str | Path,
    *,
    model_id: str = "FunAudioLLM/SenseVoiceSmall",
    opset: int = 17,
) -> tuple[Path, Path]:
    """Export frozen SenseVoiceSmall SAN-M encoder to ONNX + frontend CMVN/LFR `.npz`."""
    import torch
    from funasr import AutoModel

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    am = AutoModel(
        model=model_id,
        hub="hf",
        device="cpu",
        disable_update=True,
        disable_pbar=True,
    )
    encoder = am.model.encoder.eval().cpu().float()
    frontend = am.kwargs["frontend"]

    # Export CMVN + frontend parameters
    cmvn_file = Path(am.kwargs["model_path"]) / "am.mvn"
    add_shift, rescale = _parse_am_mvn(cmvn_file)
    frontend_npz = out_path / "sensevoice_frontend.npz"
    np.savez(
        str(frontend_npz),
        add_shift=add_shift.astype(np.float32),
        rescale=rescale.astype(np.float32),
        fs=np.int32(getattr(frontend, "fs", 16000)),
        n_mels=np.int32(getattr(frontend, "n_mels", 80)),
        frame_length=np.float32(getattr(frontend, "frame_length", 25.0)),
        frame_shift=np.float32(getattr(frontend, "frame_shift", 10.0)),
        lfr_m=np.int32(getattr(frontend, "lfr_m", 7)),
        lfr_n=np.int32(getattr(frontend, "lfr_n", 6)),
    )

    class _EncoderWrapper(torch.nn.Module):
        def __init__(self, enc: torch.nn.Module) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, feats: torch.Tensor, feats_len: torch.Tensor) -> torch.Tensor:
            out, _olens = self.enc(feats, feats_len)
            return out

    wrapper = _EncoderWrapper(encoder).eval()
    dummy_t = 30  # 1.80s lookback window @ 16.67Hz = 30 LFR frames
    dummy_in = torch.randn(1, dummy_t, int(add_shift.shape[0]), dtype=torch.float32)
    dummy_len = torch.tensor([dummy_t], dtype=torch.int32)

    onnx_path = out_path / "sensevoice_encoder.onnx"
    with torch.no_grad():
        ref_out = wrapper(dummy_in, dummy_len).numpy()
        export_kwargs: dict[str, Any] = dict(
            input_names=["feats", "feats_len"],
            output_names=["encoder_out"],
            dynamic_axes={
                "feats": {0: "batch", 1: "time"},
                "feats_len": {0: "batch"},
                "encoder_out": {0: "batch", 1: "time"},
            },
            opset_version=opset,
            do_constant_folding=True,
        )
        try:
            torch.onnx.export(wrapper, (dummy_in, dummy_len), str(onnx_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(wrapper, (dummy_in, dummy_len), str(onnx_path), **export_kwargs)

    # Verify ONNX parity if onnxruntime is available
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(
            ["encoder_out"],
            {"feats": dummy_in.numpy(), "feats_len": dummy_len.numpy()},
        )[0]
        max_diff = float(np.max(np.abs(ref_out - ort_out)))
        print(f"[export_l2_bundle] SenseVoice ONNX verified: shape={ort_out.shape}, max_diff={max_diff:.6f}")
    except ImportError:
        print(f"[export_l2_bundle] Exported {onnx_path} (install onnxruntime to verify parity)")

    return onnx_path, frontend_npz


def main() -> None:
    parser = argparse.ArgumentParser(description="Export L2 audio projector & SenseVoice ONNX bundle")
    parser.add_argument("--projector-pt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--skip-sensevoice", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = export_projector_npz(args.projector_pt, out_dir / "audio_projector.npz")
    print(f"[export_l2_bundle] Exported projector -> {npz_path}")
    if not args.skip_sensevoice:
        onnx_path, fe_npz = export_sensevoice_encoder_onnx(out_dir)
        print(f"[export_l2_bundle] Exported SenseVoice -> {onnx_path}, {fe_npz}")


if __name__ == "__main__":
    main()
