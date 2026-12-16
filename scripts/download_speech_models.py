"""Download optional local CPU speech models (Silero VAD, Sherpa Zipformer, Kokoro ZH) to ./models."""

from __future__ import annotations

import argparse
import shutil
import tarfile
from pathlib import Path

import httpx

from rwkv_duplex.speech.tts import _detect_http_proxy

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"

URLS = {
    "silero": (
        "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
        MODELS_DIR / "silero_vad.onnx",
    ),
    "zipformer": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
        "sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2",
        MODELS_DIR / "sherpa-onnx-streaming-zipformer-bilingual-zh-en",
    ),
    "kokoro": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
        "kokoro-multi-lang-v1_1.tar.bz2",
        MODELS_DIR / "kokoro-v1.1-zh",
    ),
}


def download_file(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    proxy = _detect_http_proxy()
    print(f"Downloading {url} -> {dst} (proxy={proxy})")
    with httpx.stream("GET", url, proxy=proxy, follow_redirects=True, timeout=120.0) as r:
        r.raise_for_status()
        with dst.open("wb") as f:
            for chunk in r.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)


def download_and_extract_tar_bz2(url: str, target_dir: Path) -> None:
    if target_dir.exists():
        print(f"Already exists: {target_dir}")
        return
    archive = MODELS_DIR / f"{target_dir.name}.tar.bz2"
    download_file(url, archive)
    print(f"Extracting {archive}...")
    with tarfile.open(archive, "r:bz2") as tf:
        top = tf.getnames()[0].split("/")[0]
        tf.extractall(MODELS_DIR)
    extracted = MODELS_DIR / top
    if extracted != target_dir and extracted.exists():
        shutil.move(str(extracted), str(target_dir))
    archive.unlink(missing_ok=True)
    print(f"Ready: {target_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download local CPU speech models")
    parser.add_argument(
        "--only",
        choices=["all", "silero", "zipformer", "kokoro"],
        default="all",
    )
    args = parser.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    targets = ["silero", "zipformer", "kokoro"] if args.only == "all" else [args.only]
    for name in targets:
        url, dst = URLS[name]
        if name == "silero":
            if not dst.exists():
                download_file(url, dst)
            else:
                print(f"Already exists: {dst}")
        else:
            download_and_extract_tar_bz2(url, dst)


if __name__ == "__main__":
    main()
