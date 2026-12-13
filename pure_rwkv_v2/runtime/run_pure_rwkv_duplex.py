#!/usr/bin/env python3
"""Standalone Pure-RWKV 2.0 Runner & Compatibility C++ Duplex Launcher.

Modes:
  1. `self_check` (default): Separately verifies (a) required compatibility C++ runtime assets,
     (b) Pure-RWKV 2.0 3-model architecture forward sanity, and (c) optional `data_raw/` dataset
     inventory. Fails if required runtime assets are missing (unless `--modules-only` is set).
  2. `cpp_wav`: Runs the compatibility C++/CUDA `duplex_s2s_cli` backend on a 16kHz input WAV ->
     24kHz output WAV, printing the actual frontend, weights, and decoding mode.
  3. `live_web`: Launches the isolated WebSocket mic UI on port 18888 driving `duplex_s2s_cli
     --stream-stdio` over the binary RDX1/RDX2 protocol.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

PURE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PURE_ROOT.parent
for p in (str(REPO_ROOT), str(PURE_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_CPP_CLI = REPO_ROOT / "build/duplex_s2s_cli"
DEFAULT_MIMI = REPO_ROOT / "models/mimi/model.safetensors"
DEFAULT_THINKER = REPO_ROOT / "models/rwkv7-2.9b-duplex-s2-merged.pth"
DEFAULT_THINKER_CKPT = REPO_ROOT / "models/checkpoints/thinker_s2_sensevoice_overlay.pth"
DEFAULT_TALKER = REPO_ROOT / "models/rwkv7-0.4b-talker-s3b-merged.pth"
DEFAULT_TALKER_CKPT = REPO_ROOT / "models/checkpoints/talker_s3b_depth.pth"
DEFAULT_VOCAB = REPO_ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"


def describe_compat_backend(args: argparse.Namespace) -> str:
    frontend = (
        f"SenseVoice({Path(args.sensevoice_enc).name})"
        if getattr(args, "sensevoice_enc", "")
        else f"Mimi({Path(args.mimi).name})"
    )
    talker_name = Path(args.talker).name if args.talker else "NONE"
    mode = "continuous" if getattr(args, "talker_continuous", False) else "direct-token"
    return (
        f"Compat C++ CLI | Frontend={frontend} | Thinker={Path(args.thinker).name} | "
        f"Talker={talker_name} (8-CB, {mode})"
    )


def validate_runtime_assets(args: argparse.Namespace, *, allow_synthetic_fallback: bool = False) -> list[str]:
    missing: list[str] = []
    required: list[tuple[str, Path]] = [
        ("cpp_duplex_cli", Path(args.cpp_cli)),
        ("thinker", Path(args.thinker)),
        ("vocab", Path(args.vocab)),
    ]
    if getattr(args, "sensevoice_enc", ""):
        required.append(("sensevoice_enc", Path(args.sensevoice_enc)))
    else:
        required.append(("mimi_codec", Path(args.mimi)))
    if not allow_synthetic_fallback:
        required.append(("talker", Path(args.talker)))
        required.append(("mimi_codec", Path(args.mimi)))
    seen: set[str] = set()
    for name, path in required:
        if name in seen:
            continue
        seen.add(name)
        if not path.exists():
            missing.append(f"{name}: {path}")
    return missing


def build_cpp_cmd(args: argparse.Namespace, extra: list[str]) -> list[str]:
    cmd = [
        str(args.cpp_cli),
        "--mimi", str(args.mimi),
        "--thinker", str(args.thinker),
        "--vocab", str(args.vocab),
        "--temperature", str(args.temperature),
        "--top-p", str(args.top_p),
        "--rep-penalty", str(args.rep_penalty),
    ]
    if getattr(args, "sensevoice_enc", ""):
        cmd.extend(["--sensevoice-enc", str(args.sensevoice_enc)])
    if args.thinker_ckpt and Path(args.thinker_ckpt).exists():
        cmd.extend(["--thinker-ckpt", str(args.thinker_ckpt)])
    if args.talker and Path(args.talker).exists():
        cmd.extend(["--talker", str(args.talker)])
    if args.talker_ckpt and Path(args.talker_ckpt).exists():
        cmd.extend(["--talker-ckpt", str(args.talker_ckpt)])
    if getattr(args, "talker_continuous", False):
        cmd.append("--talker-continuous")
    if getattr(args, "allow_synthetic_fallback", False):
        cmd.append("--allow-synthetic-fallback")
    if getattr(args, "force_speak_after", -1) >= 0:
        cmd.extend(["--force-speak-after", str(args.force_speak_after)])
    cmd.extend(extra)
    return cmd


def run_self_check(args: argparse.Namespace) -> int:
    import torch
    from pure_rwkv_v2.models.dual_clock_thinker import DualClockRWKV7Thinker
    from pure_rwkv_v2.models.dual_delay_talker import DualDelayRWKV7Talker, DualDelayTalkerConfig
    from pure_rwkv_v2.models.init_utils import init_rwkv7_scratch_weights_
    from pure_rwkv_v2.models.rwkv7_ear import RWKV7CausalEar, RWKV7EarConfig
    from train_py.models.rwkv7_fla import RWKV7Backbone, RWKV7Dims

    print("=== [1/3] Compatibility C++ Backend & Required Assets ===")
    print(f"  [INFO] Backend config: {describe_compat_backend(args)}")
    print("  [NOTE] Pure-RWKV 2.0 3-model weights are not yet wired into duplex_s2s_cli; this checks compat assets.")
    required_assets = {
        "cpp_duplex_cli": Path(args.cpp_cli),
        "mimi_codec": Path(args.mimi),
        "thinker_2p9b_s2": Path(args.thinker),
        "talker_0p4b_s3b": Path(args.talker),
        "vocab": Path(args.vocab),
    }
    optional_assets = {
        "thinker_overlay": Path(args.thinker_ckpt),
        "talker_depth": Path(args.talker_ckpt),
    }
    if args.sensevoice_enc:
        required_assets["sensevoice_enc"] = Path(args.sensevoice_enc)

    missing_required: list[str] = []
    for k, p in required_assets.items():
        ok = p.exists()
        sz = f"{p.stat().st_size / 1024**2:.1f} MB" if ok else "MISSING"
        print(f"  [{'OK' if ok else 'MISS'}] {k:18s}: {p} ({sz})")
        if not ok:
            missing_required.append(k)
    for k, p in optional_assets.items():
        ok = p.exists()
        sz = f"{p.stat().st_size / 1024**2:.1f} MB" if ok else "OPTIONAL-MISSING"
        print(f"  [{'OK' if ok else 'OPT '}] {k:18s}: {p} ({sz})")

    print("\n=== [2/3] Pure-RWKV 2.0 3-Model Architecture Forward Sanity (Random Init) ===")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    ear = RWKV7CausalEar(RWKV7EarConfig(n_layers=8, d_model=768, d_ffn=2688), dtype=dt).to(device)
    n_ear = sum(p.numel() for p in ear.parameters()) - sum(p.numel() for p in ear.aux_ctc_head.parameters())
    mel = torch.randn(1, 32, 80, device=device)  # 4 frames @ 12.5 Hz (320 ms)
    t0 = time.perf_counter()
    feat, st_ear, _ = ear(mel, force_recurrent_ref=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ear_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  [OK] RWKV7CausalEar (8L, D=768) : {n_ear/1e6:.1f}M params | out={tuple(feat.shape)} | 4 frames in {ear_ms:.1f}ms on {device}")

    tdims = RWKV7Dims(vocab_size=65536, d_model=256, n_layers=2, d_ffn=896, head_size=64)
    thinker = DualClockRWKV7Thinker(
        init_rwkv7_scratch_weights_(RWKV7Backbone(tdims, dtype=dt)),
        audio_feat_dim=512,
        adapter_hidden_dim=512,
    ).to(device)
    st_t = thinker.init_state(1, device=device)
    res_a = thinker.step_clock_a_80ms(feat[:, :1, :], 65530, st_t)
    btoks, _, st_b, aborted = thinker.burst_decode_clock_b([10, 20], res_a.next_state, max_tokens=4)
    print(f"  [OK] DualClockRWKV7Thinker      : Clock-A tok={res_a.text_token} hidden={tuple(res_a.post_ln_hidden.shape)} | Clock-B burst={btoks} aborted={aborted}")

    tk_dims = RWKV7Dims(vocab_size=65536, d_model=256, n_layers=2, d_ffn=896, head_size=64)
    talker = DualDelayRWKV7Talker(
        init_rwkv7_scratch_weights_(RWKV7Backbone(tk_dims, dtype=dt)),
        DualDelayTalkerConfig(thinker_d_model=256, depth_d_model=256, depth_n_layers=4, depth_d_ffn=896, num_codebooks=16),
    ).to(device)
    sp_st, prev_c = talker.prefill_speaker_prompt(torch.randint(0, 2048, (1, 8, 16), device=device))
    codes_out, _ = talker.step_80ms(100, prev_c, sp_st, thinker_hidden=res_a.post_ln_hidden)
    print(f"  [OK] DualDelayRWKV7Talker+4LRWKV: speaker prompt OK | 80ms codes={tuple(codes_out.shape)}")

    print("\n=== [3/3] Optional Dataset Inventory (`pure_rwkv_v2/data_raw`) ===")
    raw_dir = PURE_ROOT / "data_raw"
    if not raw_dir.exists():
        print(f"  [SKIP] {raw_dir} not found (optional for inference-only check)")
    else:
        for item in sorted(raw_dir.iterdir()):
            rp = item.resolve()
            if rp.is_dir():
                gb = sum(f.stat().st_size for f in rp.rglob("*") if f.is_file()) / 1024**3
                print(f"  [DIR ] {item.name:28s}: {gb:6.2f} GB -> {rp}")
            elif rp.exists():
                mb = rp.stat().st_size / 1024**2
                print(f"  [FILE] {item.name:28s}: {mb:6.1f} MB")

    assets_ok = (len(missing_required) == 0)
    print("\n=== Self-Check Summary ===")
    print(f"  modules_forward : PASS")
    print(f"  compat_assets   : {'PASS' if assets_ok else 'FAIL (missing: ' + ', '.join(missing_required) + ')'}")
    if not assets_ok and not getattr(args, "modules_only", False):
        print("\nPURE_RWKV_V2_SELF_CHECK_FAILED")
        return 1
    print("\nPURE_RWKV_V2_SELF_CHECK_PASSED")
    return 0


def run_cpp_wav(args: argparse.Namespace) -> int:
    if not args.in_wav or not args.out_wav:
        print("ERROR: --in-wav and --out-wav are required in cpp_wav mode.", file=sys.stderr)
        return 1
    missing = validate_runtime_assets(args, allow_synthetic_fallback=args.allow_synthetic_fallback)
    if missing:
        print("ERROR: Missing required runtime assets:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1
    extra = ["--in-wav", str(args.in_wav), "--out-wav", str(args.out_wav)]
    if args.trailing_silence_frames > 0:
        extra.extend(["--trailing-silence-frames", str(args.trailing_silence_frames)])
    cmd = build_cpp_cmd(args, extra)
    print(f"[Compat C++] {describe_compat_backend(args)}", flush=True)
    print("[Compat C++] Executing:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"[Compat C++] Saved 24kHz output to {args.out_wav}")
    return 0


def run_live_web(args: argparse.Namespace) -> int:
    import uvicorn
    from pure_rwkv_v2.runtime.web_app import create_live_web_app

    missing = validate_runtime_assets(args, allow_synthetic_fallback=args.allow_synthetic_fallback)
    if missing:
        print("ERROR: Missing required runtime assets:\n  " + "\n  ".join(missing), file=sys.stderr)
        return 1

    backend_label = describe_compat_backend(args)
    print(f"[Compat C++ Web] {backend_label}", flush=True)
    app = create_live_web_app(
        lambda: build_cpp_cmd(args, ["--stream-stdio"]),
        backend_label=backend_label,
    )
    uvicorn.run(app, host=args.host, port=args.port, ws="auto", log_level="info")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone Pure-RWKV 2.0 Runner & Compat C++ Launcher")
    ap.add_argument("--mode", choices=["self_check", "cpp_wav", "live_web"], default="self_check")
    ap.add_argument("--cpp-cli", default=str(DEFAULT_CPP_CLI))
    ap.add_argument("--mimi", default=str(DEFAULT_MIMI))
    ap.add_argument("--sensevoice-enc", default="", help="Optional SenseVoice causal encoder for S2 overlay alignment")
    ap.add_argument("--thinker", default=str(DEFAULT_THINKER))
    ap.add_argument("--thinker-ckpt", default=str(DEFAULT_THINKER_CKPT))
    ap.add_argument("--talker", default=str(DEFAULT_TALKER))
    ap.add_argument("--talker-ckpt", default=str(DEFAULT_TALKER_CKPT))
    ap.add_argument("--talker-continuous", action="store_true", help="Enable continuous char-queue Talker mode")
    ap.add_argument("--allow-synthetic-fallback", action="store_true", help="Explicit demo flag allowing synthetic Talker/Depth fallback")
    ap.add_argument("--modules-only", action="store_true", help="In self_check mode, pass even if C++ compat assets are missing")
    ap.add_argument("--vocab", default=str(DEFAULT_VOCAB))
    ap.add_argument("--in-wav", default="")
    ap.add_argument("--out-wav", default="")
    ap.add_argument("--trailing-silence-frames", type=int, default=0, help="Extra 80ms silence frames appended after WAV EOF for Q&A reply")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18888)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--rep-penalty", type=float, default=1.15)
    ap.add_argument("--force-speak-after", type=int, default=-1, help="Optional frame index to force agent speak (debug/demo)")
    args = ap.parse_args()

    if args.mode == "self_check":
        return run_self_check(args)
    if args.mode == "cpp_wav":
        return run_cpp_wav(args)
    return run_live_web(args)


if __name__ == "__main__":
    raise SystemExit(main())
