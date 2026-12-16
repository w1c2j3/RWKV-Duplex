"""One-stop cross-platform setup wizard, preflight doctor, and model downloader.

Usage:
  # 1. Check what is ready vs missing for Phase 1 or Phase 2 L2-Hybrid:
  python scripts/setup.py --check
  python scripts/setup.py --check --config configs/phase2_l2.yaml

  # 2. Configure machine-local paths cleanly into gitignored `configs/<profile>.local.yaml`:
  python scripts/setup.py --model /path/to/rwkv7-2.9b-w8a16.rwkvq
  python scripts/setup.py --config configs/phase2_l2.yaml --model /path/to/l2.rwkvq --bundle-dir /path/to/local_bundle

  # 3. Interactive wizard (asks for paths with auto-detected defaults & writes local override):
  python scripts/setup.py

  # 4. Download optional offline speech assets (Silero VAD / SenseVoice CTC head):
  python scripts/setup.py --download-vad --download-ctc
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from rwkv_duplex.config import (  # noqa: E402
    AppConfig,
    resolve_bridge_lib_path,
    resolve_bundle_dir,
    resolve_model_path,
    resolve_path,
    resolve_vocab_path,
)


def _fmt_status(ok: bool, required: bool = True) -> str:
    if ok:
        return "[  OK  ]"
    return "[MISS!!]" if required else "[ OPT  ]"


def run_check(config_path: str) -> bool:
    """Print a complete preflight report for the given YAML profile."""
    cfg = AppConfig.load(config_path)
    bridge = resolve_bridge_lib_path(cfg.rwkv.dll_path)
    model = resolve_model_path(cfg.rwkv.model_path, phase=cfg.duplex.phase)
    vocab = resolve_vocab_path(cfg.rwkv.vocab_path)
    tcd = resolve_path(cfg.rwkv.tune_cache_dir) if cfg.rwkv.tune_cache_dir else None
    silero = resolve_path(cfg.speech.silero_onnx_path)
    sherpa = resolve_path(cfg.speech.sherpa_model_dir)
    kokoro = resolve_path(cfg.speech.kokoro_model_dir)

    print(f"\n=== RWKV-Full-Duplex Preflight Check ({config_path}, phase={cfg.duplex.phase}) ===")
    rows: list[tuple[bool, bool, str, str]] = [
        (bridge.exists(), True, "Native Bridge (.dll/.so)", str(bridge)),
        (model.exists(), True, "RWKV Model (.rwkvq/.pth)", str(model)),
        (vocab.exists(), True, "RWKV World Vocab", str(vocab)),
        (True, False, "Tune Cache Dir", str(tcd) if tcd else "(disabled)"),
        (silero.exists(), False, "Silero VAD ONNX (opt)", f"{silero} (fallback: RMS-VAD)"),
        (kokoro.exists(), False, "Kokoro Local TTS (opt)", f"{kokoro} (fallback: Edge-TTS)"),
    ]

    missing_l2_bundle = False
    if cfg.duplex.phase == 1:
        rows.append(
            (sherpa.exists(), False, "Sherpa Zipformer ASR (opt)", f"{sherpa} (fallback: Browser ASR)")
        )
    else:
        bundle = resolve_bundle_dir(cfg.duplex.phase2_bundle_dir)
        enc_ok = (bundle / "sensevoice_encoder.onnx").exists()
        fe_ok = (bundle / "sensevoice_frontend.npz").exists()
        proj_ok = (bundle / "audio_projector.npz").exists()
        ctc_ok = (bundle / "sensevoice_ctc.npz").exists()
        missing_l2_bundle = not (enc_ok and fe_ok and proj_ok) or (
            cfg.duplex.phase2_mode == "hybrid" and not ctc_ok
        )
        rows.extend(
            [
                (enc_ok, True, "L2 SenseVoice Encoder ONNX", str(bundle / "sensevoice_encoder.onnx")),
                (fe_ok, True, "L2 SenseVoice Frontend NPZ", str(bundle / "sensevoice_frontend.npz")),
                (proj_ok, True, "L2 Audio Projector NPZ", str(bundle / "audio_projector.npz")),
                (
                    ctc_ok,
                    cfg.duplex.phase2_mode == "hybrid",
                    "L2 SenseVoice CTC ASR Head",
                    str(bundle / "sensevoice_ctc.npz"),
                ),
            ]
        )

    all_required_ok = True
    for ok, req, label, detail in rows:
        if req and not ok:
            all_required_ok = False
        print(f"  {_fmt_status(ok, req)} {label:<28} {detail}")

    print()
    if all_required_ok:
        print("READY! Start the server with:")
        if sys.platform == "win32":
            print(f"  .\\scripts\\run_server.ps1 -Config {config_path}")
        else:
            print(f"  ./scripts/run_server.sh --config {config_path}")
    else:
        print("Missing required items marked [MISS!!]. Quick fixes:")
        if not bridge.exists():
            print(
                "  - Build native bridge: git submodule update --init --recursive && "
                "cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release "
                "-DCMAKE_CUDA_ARCHITECTURES=native && cmake --build native/build --config Release"
            )
        if cfg.duplex.phase == 2 and (not model.exists() or missing_l2_bundle):
            print("  - Download the matching L2 checkpoint and audio bundle (see README.md, step 3).")
        elif not model.exists():
            print("  - Put any RWKV-7 .rwkvq/.pth into models/ (auto-detected) OR run:")
            print(f"      python scripts/setup.py --config {config_path} --model /path/to/your_model.rwkvq")
        print("  - Or preview the WebRTC UI right now without GPU/models: python -m rwkv_duplex.server.app --mock")
    return all_required_ok


def _update_yaml_file(target: Path, patch: dict[str, Any]) -> None:
    existing: dict[str, Any] = {}
    if target.exists():
        with target.open("r", encoding="utf-8") as f:
            existing = yaml.safe_load(f) or {}

    def _merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                _merge(dst[k], v)
            else:
                dst[k] = v
        return dst

    merged = _merge(existing, patch)
    target.parent.mkdir(parents=True, exist_ok=True)
    header = "# Machine-local overrides generated by scripts/setup.py (gitignored)\n"
    target.write_text(
        header + yaml.safe_dump(merged, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    print(f"[setup] Updated {target}")


def _to_portable_str(path_str: str) -> str:
    """Store relative POSIX path if inside repo root, else normalized POSIX absolute path."""
    p = Path(path_str).expanduser()
    try:
        rel = p.resolve().relative_to(REPO_ROOT.resolve())
        return rel.as_posix()
    except Exception:
        return p.as_posix()


def main() -> None:
    parser = argparse.ArgumentParser(description="RWKV-Full-Duplex portable setup & preflight doctor")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Target profile YAML")
    parser.add_argument("--check", action="store_true", help="Run preflight check only (no files modified)")
    parser.add_argument("--model", type=str, default="", help="Path to RWKV-7 .rwkvq or .pth weight file")
    parser.add_argument("--vocab", type=str, default="", help="Optional custom RWKV vocab file path")
    parser.add_argument("--bridge-lib", type=str, default="", help="Optional path to rwkv_duplex_bridge.dll/.so")
    parser.add_argument("--tune-cache-dir", type=str, default="", help="Optional directory for W8A16 .tune cache")
    parser.add_argument("--bundle-dir", type=str, default="", help="Optional Phase 2 local_bundle directory")
    parser.add_argument("--download-vad", action="store_true", help="Download local Silero VAD ONNX (~2MB)")
    parser.add_argument("--download-ctc", action="store_true", help="Extract SenseVoiceSmall CTC head (25MB)")
    parser.add_argument("--download-speech", action="store_true", help="Download Silero VAD + Zipformer ASR + Kokoro TTS")
    args = parser.parse_args()

    cfg_path = resolve_path(args.config)
    profile_local = cfg_path.with_name(f"{cfg_path.stem}.local.yaml")
    shared_local = REPO_ROOT / "configs" / "local.yaml"

    if args.download_speech:
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "download_speech_models.py"), "--only", "all"],
            check=True,
        )
    elif args.download_vad:
        subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "download_speech_models.py"), "--only", "silero"],
            check=True,
        )

    if args.download_ctc:
        cfg_cur = AppConfig.load(args.config)
        bundle = resolve_bundle_dir(args.bundle_dir or cfg_cur.duplex.phase2_bundle_dir)
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "extract_sensevoice_ctc.py"),
                "--out-npz",
                str(bundle / "sensevoice_ctc.npz"),
            ],
            check=True,
        )

    has_explicit_writes = any(
        [args.model, args.vocab, args.bridge_lib, args.tune_cache_dir, args.bundle_dir]
    )

    if not args.check and not has_explicit_writes and not any(
        [args.download_vad, args.download_ctc, args.download_speech]
    ):
        # Interactive wizard
        print(f"=== RWKV-Full-Duplex Interactive Setup ({args.config}) ===")
        print("Press Enter to keep the detected default.\n")
        cur = AppConfig.load(args.config)
        cur_model = resolve_model_path(cur.rwkv.model_path, phase=cur.duplex.phase)
        m_in = input(f"RWKV model path (.rwkvq / .pth) [{cur_model}]: ").strip().strip('"').strip("'")
        if m_in:
            args.model = m_in
        tc_in = input(f"Tune cache directory [{cur.rwkv.tune_cache_dir}]: ").strip().strip('"').strip("'")
        if tc_in:
            args.tune_cache_dir = tc_in
        if cur.duplex.phase == 2:
            cur_b = resolve_bundle_dir(cur.duplex.phase2_bundle_dir)
            b_in = input(f"Phase 2 local_bundle dir [{cur_b}]: ").strip().strip('"').strip("'")
            if b_in:
                args.bundle_dir = b_in
        has_explicit_writes = any([args.model, args.tune_cache_dir, args.bundle_dir])

    if has_explicit_writes:
        shared_patch: dict[str, Any] = {}
        profile_patch: dict[str, Any] = {}

        if args.bridge_lib:
            shared_patch.setdefault("rwkv", {})["dll_path"] = _to_portable_str(args.bridge_lib)
        if args.vocab:
            shared_patch.setdefault("rwkv", {})["vocab_path"] = _to_portable_str(args.vocab)
        if args.tune_cache_dir:
            shared_patch.setdefault("rwkv", {})["tune_cache_dir"] = _to_portable_str(args.tune_cache_dir)

        if args.model:
            profile_patch.setdefault("rwkv", {})["model_path"] = _to_portable_str(args.model)
        if args.bundle_dir:
            profile_patch.setdefault("duplex", {})["phase2_bundle_dir"] = _to_portable_str(args.bundle_dir)

        if shared_patch:
            _update_yaml_file(shared_local, shared_patch)
        if profile_patch:
            _update_yaml_file(profile_local, profile_patch)

    ok = run_check(args.config)
    if args.check and not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
