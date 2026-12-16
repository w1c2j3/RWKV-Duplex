"""Remote Colab L4 / T4 bootstrapper for RWKV-7 Phase 2 L2 Full-Duplex training.

Designed to be run via `colab exec -s <session> -f scripts/colab_l2_job.py` or
`colab run --gpu L4 --timeout 0 scripts/colab_l2_job.py -- --mode smoke|train`.

Downloads RWKV-7 G1n/G1m weights + SenseVoiceSmall + SmoothConv directly on Colab
NVMe SSD (`/content/...`) at datacenter speed, installs `flash-linear-attention`
+ `peft` + `funasr`, runs Stage 2.1 -> 2.2 -> 2.3 training, and writes final
checkpoints to `/content/outputs/rwkv7_l2/final/`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ.pop("TORCH_COMPILE_DISABLE", None)

# Make @torch.compile(fullgraph=True) inside `fla` a zero-overhead pass-through so we avoid
# multi-minute inductor compile storms on variable lengths while keeping native Triton kernels.
import torch as _torch

_torch.compile = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)  # type: ignore[assignment]


def _run(cmd: list[str]) -> None:
    print(f"[colab_job] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def ensure_colab_dependencies() -> None:
    """Install required training deps inside the Colab VM if not already present."""
    needed = []
    for mod, pkg in (
        ("einops", "einops"),
        ("fla", "flash-linear-attention"),
        ("peft", "peft"),
        ("funasr", "funasr"),
        ("soundfile", "soundfile"),
        ("huggingface_hub", "huggingface_hub"),
        ("transformers", "transformers>=4.48.0"),
        ("scipy", "scipy"),
        ("onnx", "onnx"),
        ("onnxruntime", "onnxruntime"),
    ):
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        _run([sys.executable, "-m", "pip", "install", "-q", *needed])


def download_base_assets(model_file: str, work_dir: Path) -> tuple[Path, Path]:
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from huggingface_hub import hf_hub_download

    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"[colab_job] Downloading BlinkDL/rwkv7-g1/{model_file} ...", flush=True)
    pth_path = Path(
        hf_hub_download(
            repo_id="BlinkDL/rwkv7-g1",
            filename=model_file,
            local_dir=str(models_dir),
        )
    )
    vocab_path = Path(__file__).resolve().parents[1] / "assets" / "rwkv_vocab_v20230424.txt"
    if not vocab_path.is_file():
        vocab_path = models_dir / vocab_path.name
    if not vocab_path.exists():
        import urllib.request

        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/Alic-Li/rwkv_lightning_cuda/main/assets/rwkv_vocab_v20230424.txt",
            str(vocab_path),
        )
    return pth_path, vocab_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab L2 RWKV-7 Full-Duplex Training Job")
    parser.add_argument(
        "--mode",
        choices=["smoke", "prepare", "train", "all"],
        default=os.environ.get("L2_MODE", "smoke"),
    )
    parser.add_argument(
        "--model-file",
        type=str,
        default=os.environ.get("L2_MODEL_FILE", "rwkv7-g1n-2.9b-20261212-ctx65536.pth"),
        help="Filename in BlinkDL/rwkv7-g1",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=int(os.environ.get("L2_MAX_CLIPS", "150")),
        help="SmoothConv dual-channel clips (150 clips ~= 6h x 2 perspectives = 12h)",
    )
    parser.add_argument(
        "--stage",
        choices=["2.1", "2.2", "2.3", "all"],
        default=os.environ.get("L2_STAGE", "all"),
    )
    parser.add_argument("--steps-2-1", type=int, default=int(os.environ.get("L2_STEPS_2_1", "400")))
    parser.add_argument("--steps-2-2", type=int, default=int(os.environ.get("L2_STEPS_2_2", "800")))
    parser.add_argument("--steps-2-3", type=int, default=int(os.environ.get("L2_STEPS_2_3", "400")))
    parser.add_argument("--micro-batch", type=int, default=int(os.environ.get("L2_MICRO_BATCH", "4")))
    parser.add_argument("--grad-accum", type=int, default=int(os.environ.get("L2_GRAD_ACCUM", "4")))
    parser.add_argument(
        "--work-dir",
        type=str,
        default=os.environ.get("L2_WORK_DIR", "/content/rwkv_l2_work"),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=os.environ.get("L2_RUN_NAME", "run_l2"),
    )
    args, _unknown = parser.parse_known_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tar_src = Path("/content/rwkv_duplex_src.tar.gz")
    src_dir = Path("/content/rwkv_duplex_src")
    if tar_src.exists():
        import tarfile

        src_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_src, "r:gz") as tf:
            tf.extractall(src_dir)
    if src_dir.exists() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    _run(["nvidia-smi"])
    ensure_colab_dependencies()

    pth_path, vocab_path = download_base_assets(args.model_file, work_dir)
    shards_dir = work_dir / "smoothconv_shards"
    out_dir = work_dir / "outputs"

    if args.mode == "smoke":
        from rwkv_duplex.training.train_l2 import TrainL2Config, run_training

        cfg = TrainL2Config(
            base_pth=str(pth_path),
            data_dir=str(shards_dir),
            output_dir=str(out_dir / "smoke"),
            stage="all",
            smoke=True,
            export_merged_pth=True,
        )
        run_training(cfg)
        return

    if args.mode in ("prepare", "all"):
        from rwkv_duplex.training.prepare_smoothconv import prepare_smoothconv_shards

        prepare_smoothconv_shards(
            out_dir=shards_dir,
            vocab_path=vocab_path,
            max_clips=args.max_clips,
            max_seq_len=768,
            device="cuda",
            cache_dir=work_dir / "hf_cache",
        )

    if args.mode in ("train", "all"):
        from rwkv_duplex.training.train_l2 import TrainL2Config, run_training

        cfg = TrainL2Config(
            base_pth=str(pth_path),
            data_dir=str(shards_dir),
            output_dir=str(out_dir / args.run_name),
            stage=args.stage,
            steps_stage_2_1=args.steps_2_1,
            steps_stage_2_2=args.steps_2_2,
            steps_stage_2_3=args.steps_2_3,
            micro_batch_size=args.micro_batch,
            grad_accum=args.grad_accum,
            export_merged_pth=True,
        )
        run_training(cfg)

        # Also export lightweight zero-PyTorch local inference bundle (projector.npz + SenseVoice ONNX)
        final_dir = out_dir / args.run_name / "final"
        proj_pt = final_dir / "audio_projector.pt"
        if proj_pt.exists():
            try:
                from rwkv_duplex.training.export_l2_bundle import (
                    export_projector_npz,
                    export_sensevoice_encoder_onnx,
                )

                bundle_dir = final_dir / "local_bundle"
                export_projector_npz(proj_pt, bundle_dir / "audio_projector.npz")
                export_sensevoice_encoder_onnx(bundle_dir)
                print(f"[colab_job] Exported local inference bundle -> {bundle_dir}", flush=True)
            except Exception as exc:
                print(f"[colab_job] Local bundle export warning: {exc}", flush=True)


if __name__ == "__main__":
    main()
