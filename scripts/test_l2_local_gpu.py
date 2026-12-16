"""End-to-end local RTX 5070 Ti evaluation for trained Phase 2 L2 RWKV-7 Full-Duplex model.

Tests:
1. W8A16 `.rwkvq` loading via `rwkv_lightning_cuda` + zero-PyTorch `OnnxSenseVoiceAudioFrontend`
2. Per-360ms-slice latency budget (`frontend_ms + rwkv_step_ms << 360ms`) and VRAM footprint
3. Real WAV (or synthetic silence/speech) native turn-taking (`<|incomplete|>`, `<|ignore|>`, `<|response|>`)
4. Assistant streaming text emission + interruption detection
"""

from __future__ import annotations

import argparse
import json
import math
import time
import wave
from pathlib import Path

import numpy as np

from rwkv_duplex.config import RWKVConfig, SamplingConfig
from rwkv_duplex.core.l2_runtime import L2TimeSliceEngine
from rwkv_duplex.core.rwkv_backend import NativeRWKVBackend
from rwkv_duplex.perception.audio_encoder import OnnxSenseVoiceAudioFrontend


def _load_wav_16k_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        raise ValueError(f"Unsupported wav sample width: {sw}")
    if ch > 1:
        data = data.reshape(-1, ch)[:, 0]
    if sr != 16000:
        from scipy.signal import resample_poly

        g = math.gcd(16000, sr)
        data = resample_poly(data, 16000 // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained Phase 2 L2 model on local GPU")
    parser.add_argument("--model", type=str, required=True, help="Path to trained .rwkvq model")
    parser.add_argument("--bundle-dir", type=str, required=True, help="Path to local_bundle dir")
    parser.add_argument("--wav", type=str, default="", help="Optional 16k/48k WAV clip to replay")
    parser.add_argument("--max-slices", type=int, default=40)
    parser.add_argument("--response-threshold", type=float, default=0.45)
    args = parser.parse_args()

    from rwkv_duplex.config import AppConfig

    app_cfg = AppConfig.load("configs/phase2_l2.yaml")
    bundle = Path(args.bundle_dir)
    cfg = app_cfg.rwkv.model_copy(
        update={
            "backend": "native",
            "model_path": args.model,
            "tune_cache": "",
        }
    )
    print(f"[test_l2] Loading rwkv_lightning_cuda model: {args.model}")
    t0 = time.perf_counter()
    backend = NativeRWKVBackend(cfg)
    print(f"[test_l2] Loaded {backend.name} in {time.perf_counter() - t0:.2f}s | info={backend.info}")

    frontend = OnnxSenseVoiceAudioFrontend(
        encoder_onnx_path=bundle / "sensevoice_encoder.onnx",
        frontend_npz_path=bundle / "sensevoice_frontend.npz",
        projector_npz_path=bundle / "audio_projector.npz",
    )
    engine = L2TimeSliceEngine(
        backend,
        frontend,
        sampling=SamplingConfig(temperature=0.5, top_k=20, top_p=0.5, stop_tokens=[0]),
        response_threshold=args.response_threshold,
        max_tokens_per_slice=8,
    )
    state = backend.create_state()

    step_samples = 5760  # 360ms @ 16kHz
    if args.wav:
        pcm = _load_wav_16k_mono(Path(args.wav))
    else:
        # Synthetic smoke waveform: 3 silence slices + 4 speech-like modulated slices + 4 silence slices
        rng = np.random.default_rng(42)
        t = np.arange(step_samples * 4, dtype=np.float32) / 16000.0
        voiced = (0.15 * np.sin(2 * math.pi * 220 * t) * (0.5 + 0.5 * np.sin(2 * math.pi * 4 * t))).astype(
            np.float32
        )
        quiet = (rng.normal(0.0, 0.001, step_samples * 3)).astype(np.float32)
        tail = (rng.normal(0.0, 0.001, step_samples * 5)).astype(np.float32)
        pcm = np.concatenate([quiet, voiced, tail])

    n_slices = min(args.max_slices, max(1, len(pcm) // step_samples))
    fe_times: list[float] = []
    rw_times: list[float] = []
    decisions: list[dict[str, object]] = []

    print(f"\n[test_l2] Running {n_slices} x 360ms time-slices...")
    for i in range(n_slices):
        chunk = pcm[i * step_samples : (i + 1) * step_samples]
        dec = engine.step_timeslice(state, chunk)
        fe_times.append(dec.frontend_ms)
        rw_times.append(dec.rwkv_step_ms)
        decisions.append(
            {
                "slice": dec.slice_index,
                "t_s": round((dec.slice_index + 1) * 0.36, 2),
                "ctrl": dec.control_token.value,
                "probs": dec.control_probs,
                "text": dec.emitted_text,
                "ended": dec.turn_ended,
                "interrupted": dec.interrupted,
                "fe_ms": dec.frontend_ms,
                "rwkv_ms": dec.rwkv_step_ms,
            }
        )
        print(
            f"  [{dec.slice_index:02d} @ {(dec.slice_index + 1) * 0.36:5.2f}s] "
            f"{dec.control_token.value:<14} "
            f"P(inc={dec.control_probs['incomplete']:.2f}, ign={dec.control_probs['ignore']:.2f}, res={dec.control_probs['response']:.2f}) | "
            f"fe={dec.frontend_ms:5.1f}ms rwkv={dec.rwkv_step_ms:5.1f}ms | "
            f"text={dec.emitted_text!r}"
        )

    vram = backend.vram_info_mb()
    summary = {
        "slices": n_slices,
        "mean_frontend_ms": round(float(np.mean(fe_times[1:] or fe_times)), 2),
        "mean_rwkv_step_ms": round(float(np.mean(rw_times[1:] or rw_times)), 2),
        "total_slice_ms": round(
            float(np.mean(fe_times[1:] or fe_times) + np.mean(rw_times[1:] or rw_times)), 2
        ),
        "realtime_budget_ms": 360.0,
        "vram_used_mb": round(vram[0], 1) if vram else None,
        "vram_total_mb": round(vram[1], 1) if vram else None,
    }
    print("\n[test_l2] Summary:", json.dumps(summary, indent=2, ensure_ascii=False))

    # Bonus: L_PID silence stability test — verify text intelligence & recall survive 30 slices (~10.8s) of silence
    backend.reset_state(state)
    frontend.reset()
    secret_prompt = "User: 请记住我的专属验证码是 936418，等下我会问你。\n\nAssistant: <think>\n</think>\n好的，我记住了，你的验证码是 936418。"
    backend.forward_prefill(state, backend.encode(secret_prompt))
    quiet_slice = np.random.default_rng(7).normal(0.0, 0.0005, step_samples).astype(np.float32)
    for _ in range(30):
        engine.step_timeslice(state, quiet_slice, force_control_id=65533)  # <|ignore|>
    query = "\n\nUser: 我刚才让你记住的专属验证码是多少？直接回答数字。\n\nAssistant: <think>\n</think>\n"
    backend.forward_prefill(state, backend.encode(query))
    backend.reset_sampler(state)
    recall_ids: list[int] = []
    for _ in range(24):
        tok = backend.sample(state, SamplingConfig(temperature=0.01, top_k=1, top_p=1.0, stop_tokens=[0]))
        if tok == 0:
            break
        recall_ids.append(tok)
        backend.forward_decode(state, tok)
    recall_text = backend.decode(recall_ids)
    print(f"[test_l2] Post-L_PID 10.8s-silence recall check (expect 936418): {recall_text!r}")

    backend.destroy_state(state)
    backend.close()


if __name__ == "__main__":
    main()
