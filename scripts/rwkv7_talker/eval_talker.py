#!/usr/bin/env python3
"""Evaluate RWKV-7 0.4B 12Hz Talker: synthesize all 8 speakers, measure ECAPA Top-1, RTF, VRAM, & save WAVs."""
from __future__ import annotations

import argparse
import json
import os
os.environ.setdefault("MIOPEN_FIND_MODE", "2")  # FAST mode: avoids 18s per-length conv tuning on ROCm!
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors import safe_open

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from g2p_zh import text_to_phoneme_ids, text_to_syllable_triples
from model import ID_TO_SPEAKER, RWKV7Backbone, RWKV7Talker12Hz, SPEAKER_IDS, TalkerConfig
from tokenizer import RWKVWorldTokenizer

OOD_SENTENCES = [
    ("march7th", "成都明天有小阵雨，气温一点八度到十二点六度，出门记得带把伞哦！"),
    ("furina", "哎呀，这可是本水神亲自为你安排的重庆夜景路线，绝对精彩绝伦！"),
    ("firefly", "今天加班这么晚一定很累吧，回去早点洗个热水澡休息，明天会更好的。"),
    ("kafka", "别急，慢慢把你想说的告诉我，我在认真听着呢，随时可以打断我。"),
    ("silverwolf", "这版量化模型只占四点五G显存，延迟压到了三百毫秒，效率还算不错。"),
    ("zhongli", "以普遍理性而论，傍晚时分去南滨路观江景、赏晚霞，确是极佳的选择。"),
    ("danheng", "我已经记录好了行程，明天上午九点半出发，注意提前检查随身物品。"),
    ("aventurine", "朋友，这次押注可稳赢不赔，重庆的夜市和小吃绝对不会让你失望。"),
]


def _load_ecapa_speaker_encoder(
    ecapa_model_pt: str,
    base_qwen_dir: str,
    qwen_dir: str,
    device: torch.device,
):
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSSpeakerEncoderConfig
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSSpeakerEncoder

    if ecapa_model_pt and Path(ecapa_model_pt).is_file():
        ck = torch.load(ecapa_model_pt, map_location="cpu", weights_only=False)
        spk_cfg = Qwen3TTSSpeakerEncoderConfig(**ck["config"])
        enc = Qwen3TTSSpeakerEncoder(spk_cfg)
        enc.load_state_dict(ck["state_dict"], strict=True)
        return enc.to(device=device, dtype=torch.float32).eval()

    for cand_str in (base_qwen_dir, qwen_dir):
        if not cand_str:
            continue
        cand = Path(cand_str)
        if not ((cand / "config.json").is_file() and (cand / "model.safetensors").is_file()):
            continue
        cfg = json.loads((cand / "config.json").read_text(encoding="utf-8"))
        if "speaker_encoder_config" not in cfg:
            continue
        sd = {}
        with safe_open(str(cand / "model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("speaker_encoder."):
                    sd[k[len("speaker_encoder."):]] = f.get_tensor(k)
        if sd:
            spk_cfg = Qwen3TTSSpeakerEncoderConfig(**cfg["speaker_encoder_config"])
            enc = Qwen3TTSSpeakerEncoder(spk_cfg)
            enc.load_state_dict(sd, strict=True)
            return enc.to(device=device, dtype=torch.float32).eval()
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--backbone-pth", default=str(ROOT / "models/rwkv7-g1d-0.4b-20260210-ctx8192.pth"))
    ap.add_argument("--vocab", default=str(ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"))
    ap.add_argument("--qwen-dir", default=str(ROOT / "models/Qwen3-TTS-12Hz-0.6B-Anime8/best"))
    ap.add_argument("--base-qwen-dir", default=str(ROOT / "models/Qwen3-TTS-12Hz-0.6B-Base"))
    ap.add_argument("--ecapa-model-pt", default=str(ROOT / "models/ecapa_speaker_encoder.pt"))
    ap.add_argument("--ecapa-pt", default=str(ROOT / "models/datasets/anime8_curated/speaker_init_embeds.pt"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs/eval_samples"))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--temp-g0", type=float, default=0.35)
    ap.add_argument("--temp-rest", type=float, default=0.25)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    args = ap.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = RWKVWorldTokenizer(args.vocab)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    raw_cfg = dict(ck["cfg"])
    if "xattn_layers" in raw_cfg and isinstance(raw_cfg["xattn_layers"], list):
        raw_cfg["xattn_layers"] = tuple(raw_cfg["xattn_layers"])
    cfg = TalkerConfig(**raw_cfg)
    use_syllable = cfg.arch_mode == "syllable_xattn_depth_rwkv"
    use_pinyin = cfg.arch_mode in ("pinyin_xattn_depth_rwkv", "pinyin_pure_rwkv")
    def _encode_text(t: str):
        if use_syllable:
            return text_to_syllable_triples(t)
        if use_pinyin:
            return text_to_phoneme_ids(t)
        return tok.encode(t)
    bb = RWKV7Backbone.from_pretrained_pth(args.backbone_pth, with_lm_head=False)
    talker = RWKV7Talker12Hz(bb, cfg)
    talker.load_state_dict(ck["model"], strict=True)
    talker = talker.to(device=device, dtype=torch.bfloat16)
    talker.eval()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        talker_vram_mb = torch.cuda.memory_allocated(device) / (1024 * 1024)
    else:
        talker_vram_mb = 0.0
    print(f"[eval] RWKV-7 0.4B Talker VRAM (bf16): {talker_vram_mb:.1f} MiB", flush=True)

    # Load frozen 12Hz speech_tokenizer + ECAPA speaker encoder (CustomVoice Anime8 drops speaker_encoder, so check --base-qwen-dir / --ecapa-model-pt!)
    from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
    from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer

    st_dir = Path(args.qwen_dir) / "speech_tokenizer"
    if st_dir.is_dir():
        speech_tok = Qwen3TTSTokenizer.from_pretrained(str(st_dir), device_map=str(device))
        spk_enc = _load_ecapa_speaker_encoder(args.ecapa_model_pt, args.base_qwen_dir, args.qwen_dir, device)
    else:
        from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel

        qwrap = Qwen3TTSModel.from_pretrained(args.qwen_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=str(device))
        speech_tok = qwrap.model.speech_tokenizer
        spk_enc = qwrap.model.speaker_encoder
        qwrap.model.talker = None
        if spk_enc is None:
            spk_enc = _load_ecapa_speaker_encoder(args.ecapa_model_pt, args.base_qwen_dir, args.qwen_dir, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ecapa_bank = {}
    if Path(args.ecapa_pt).is_file():
        raw_bank = torch.load(args.ecapa_pt, map_location="cpu", weights_only=False)
        for k, v in raw_bank.items():
            ecapa_bank[k] = F.normalize(v["embed"].float(), dim=0)

    # Warmup
    warm_ids = _encode_text("你好。")
    _ = talker.generate(0, warm_ids, max_frames=20)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    results = []
    concat_wavs = []
    ecapa_hits = 0
    ecapa_total = 0

    for idx, (spk, text) in enumerate(OOD_SENTENCES):
        sid = SPEAKER_IDS[spk]
        tids = _encode_text(text)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        gen_kw = dict(max_frames=200, min_frames=8, temp_g0=args.temp_g0, temp_rest=args.temp_rest)
        if cfg.arch_mode in ("pinyin_xattn_depth_rwkv", "syllable_xattn_depth_rwkv") and args.cfg_scale > 1.0:
            gen_kw["cfg_scale"] = args.cfg_scale
        codes = talker.generate(sid, tids, **gen_kw)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_gen = time.perf_counter() - t0

        T = int(codes.shape[0])
        if T == 0:
            print(f"  [{idx}] {spk}: EMPTY output!", flush=True)
            if ecapa_bank and spk_enc is not None:
                ecapa_total += 1
            results.append({
                "idx": idx,
                "speaker": spk,
                "text": text,
                "frames": 0,
                "dur_s": 0.0,
                "gen_ms": round(t_gen * 1000, 1),
                "dec_ms": 0.0,
                "gen_fps": 0.0,
                "rtf": 0.0,
                "ecapa_top1": "n/a",
                "ecapa_match": False,
                "target_sim": 0.0,
                "wav": "",
            })
            continue

        t1 = time.perf_counter()
        wavs, sr = speech_tok.decode([{"audio_codes": codes.to(device)}])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_dec = time.perf_counter() - t1

        wav = np.asarray(wavs[0], dtype=np.float32)
        dur = len(wav) / float(sr)
        rtf = (t_gen + t_dec) / max(dur, 1e-3)
        fps = T / max(t_gen, 1e-3)

        wav_path = out_dir / f"{idx:02d}_{spk}.wav"
        sf.write(str(wav_path), wav, sr)
        concat_wavs.append(wav)
        concat_wavs.append(np.zeros(int(sr * 0.45), dtype=np.float32))

        # ECAPA speaker verification
        top1_spk, top1_sim, target_sim = "n/a", 0.0, 0.0
        if ecapa_bank and spk_enc is not None:
            spk_dtype = next(spk_enc.parameters()).dtype
            with torch.no_grad():
                mel = mel_spectrogram(
                    torch.from_numpy(wav).unsqueeze(0),
                    n_fft=1024, num_mels=128, sampling_rate=24000,
                    hop_size=256, win_size=1024, fmin=0, fmax=12000,
                ).transpose(1, 2).to(device=device, dtype=spk_dtype)
                emb = F.normalize(spk_enc(mel)[0].float().cpu(), dim=0)
            sims = {k: float(torch.dot(emb, ref).item()) for k, ref in ecapa_bank.items()}
            top1_spk = max(sims, key=sims.get)
            top1_sim = sims[top1_spk]
            target_sim = sims.get(spk, 0.0)
            ecapa_total += 1
            if top1_spk == spk:
                ecapa_hits += 1

        row = {
            "idx": idx,
            "speaker": spk,
            "text": text,
            "frames": T,
            "dur_s": round(dur, 2),
            "gen_ms": round(t_gen * 1000, 1),
            "dec_ms": round(t_dec * 1000, 1),
            "gen_fps": round(fps, 1),
            "rtf": round(rtf, 3),
            "ecapa_top1": top1_spk,
            "ecapa_match": top1_spk == spk,
            "target_sim": round(target_sim, 3),
            "wav": str(wav_path),
        }
        results.append(row)
        print(
            f"  [{idx}] {spk:10s} T={T:3d} ({dur:.2f}s) gen={t_gen*1000:5.0f}ms ({fps:5.1f}fps) "
            f"dec={t_dec*1000:4.0f}ms RTF={rtf:.3f} ECAPA={top1_spk}({target_sim:.3f}) | {text[:24]}",
            flush=True,
        )

    if concat_wavs:
        sf.write(str(out_dir / "all_8_voices_showcase.wav"), np.concatenate(concat_wavs), 24000)

    summary = {
        "ckpt": args.ckpt,
        "talker_vram_mib": round(talker_vram_mb, 1),
        "ecapa_top1_acc": f"{ecapa_hits}/{ecapa_total}" if ecapa_total else "n/a",
        "avg_rtf": round(sum(r["rtf"] for r in results) / max(1, len(results)), 3),
        "avg_gen_fps": round(sum(r["gen_fps"] for r in results) / max(1, len(results)), 1),
        "results": results,
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\n[eval] SUMMARY: {json.dumps({k: v for k, v in summary.items() if k != 'results'}, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
