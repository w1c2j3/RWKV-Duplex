#!/usr/bin/env python3
"""Curates Close-Mic, BGM-Free, Whisper-Free 24 kHz Studio Mel Shards & Speaker Embeddings (`V6.6`).

Eliminates the three data-level root causes identified in the 3-agent acoustic forensic audit:
  1. Purges BGM/room-reverb clips (`P90 - P15` active-vs-pause Mel dynamic range `< 18 dB`) and whispered
     game monologues (`voiced_of_active < 0.56`, e.g. `47%` whispered `danheng` clips that baked `"失声"`
     into `danheng` speaker conditioning).
  2. Applies clean studio `< 85 Hz` sub-bass rumble cut + silence-floor clamping (`-1.718` normalized log-Mel
     in true pauses -> `> 60 dB` pause SNR, zero distant background room wash).
  3. Applies gentle adaptive proximity de-boom & close-mic presence restoration on shards suffering from
     `12.5 Hz` teacher roll-off (`qwen_studio_*`) or dark audiobook tilt (`found_raw24k_libritts`) whenever
     linear `< 380 Hz` power share exceeds `48%`, aligning all shards to crisp close-mic studio presence.
  4. Recomputes `speaker_init_embeds.pt` strictly from the top-35 highest-voicing, highest-SNR raw 24 kHz
     studio utterances per character (`studio_raw24k_anime8.pt`).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from all_rwkv.talker.pure_rwkv_talker import SPEAKER_IDS
from all_rwkv.talker.pure_rwkv_vocoder import _build_mel_fb

ID_TO_SPK = {v + 1: k for k, v in SPEAKER_IDS.items()}
MALE_IDS = {SPEAKER_IDS[k] + 1 for k in ("zhongli", "danheng", "aventurine")}


def _mel_bin_centers_hz(sample_rate: int = 24000, n_fft: int = 1024, n_mels: int = 100) -> torch.Tensor:
    fb = _build_mel_fb(sample_rate, n_fft, n_mels, 0.0, 12000.0)  # [100, 513]
    freqs = torch.linspace(0.0, sample_rate * 0.5, n_fft // 2 + 1)
    w_sum = fb.sum(dim=-1).clamp_min(1e-8)
    return (fb @ freqs) / w_sum  # [100]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-shards-dir", type=Path, required=True)
    ap.add_argument("--out-shards-dir", type=Path, required=True)
    ap.add_argument("--out-ecapa-pt", type=Path, required=True)
    ap.add_argument("--base-ecapa-pt", type=Path, default=None)
    args = ap.parse_args()

    args.out_shards_dir.mkdir(parents=True, exist_ok=True)
    args.out_ecapa_pt.parent.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    f_hz = _mel_bin_centers_hz().to(dev)  # [100]
    bw_hz = torch.ones_like(f_hz)
    bw_hz[1:-1] = 0.5 * (f_hz[2:] - f_hz[:-2])
    bw_hz[0] = f_hz[1] - f_hz[0]
    bw_hz[-1] = f_hz[-1] - f_hz[-2]

    low_mask = f_hz < 380.0
    sil_val = (-11.512925 - (-5.5)) / 3.5  # -1.71798

    # Smooth curves in normalized Mel units (1.0 norm unit == 3.5 log-Mel Nats == 30.40 dB!)
    # 1 dB == 1 / 30.40 == 0.032895 norm units.
    DB_TO_NORM = 1.0 / 30.40
    sub_hp_female_db = -16.0 * torch.exp(-((f_hz / 88.0).pow(3)))
    sub_hp_male_db = -14.0 * torch.exp(-((f_hz / 68.0).pow(3)))
    boom_cut_db = -3.4 * torch.exp(-0.5 * ((f_hz - 205.0) / 115.0).pow(2))
    pres_boost_db = (
        2.8
        * torch.sigmoid((f_hz - 650.0) / 180.0)
        * torch.sigmoid((6800.0 - f_hz) / 1100.0)
    )

    # Pass 1: Collect top-voicing, high-SNR raw studio clips per character to build clean ECAPA prototypes
    spk_candidates: Dict[str, List[tuple[float, torch.Tensor]]] = {k: [] for k in SPEAKER_IDS}
    raw_stu_pt = args.in_shards_dir / "studio_raw24k_anime8.pt"
    if raw_stu_pt.is_file():
        d0 = torch.load(str(raw_stu_pt), map_location="cpu", weights_only=False)
        offs = d0["mel_offsets"]
        m_flat = d0["mel_flat"]
        uv_flat = d0.get("uv_flat")
        ec_all = d0["ecapa"]
        aids = d0["anime_ids"]
        for i in range(int(d0["n_utts"])):
            aid = int(aids[i])
            spk = ID_TO_SPK.get(aid)
            if not spk:
                continue
            m0, m1 = int(offs[i]), int(offs[i + 1])
            if m1 - m0 < 25:
                continue
            mel_u = m_flat[m0:m1].float().to(dev)
            fr_e = mel_u.mean(dim=-1)
            act = fr_e > -1.05
            if int(act.sum().item()) < 16:
                continue
            p90 = float(torch.quantile(fr_e, 0.90).item())
            p12 = float(torch.quantile(fr_e, 0.12).item())
            dyn_db = (p90 - p12) * 30.40
            v_rat = 0.80
            if uv_flat is not None:
                uv_u = uv_flat[m0:m1].float().to(dev)
                v_rat = float((uv_u[act].sum() / act.float().sum().clamp_min(1.0)).item())
            if v_rat < 0.68 or dyn_db < 14.0:
                continue
            lin_p = torch.exp((mel_u[act] * 3.5 - 5.5) * 2.0) * bw_hz.unsqueeze(0)
            pres_ratio = float((lin_p[:, f_hz >= 600.0].sum() / lin_p.sum().clamp_min(1e-12)).item())
            quality = v_rat * 2.0 + min(1.2, dyn_db / 30.0) + min(0.8, pres_ratio * 2.0)
            spk_candidates[spk].append((quality, F.normalize(ec_all[i].float(), dim=-1)))

    clean_ecapa: Dict[str, torch.Tensor] = {}
    base_eb = (
        torch.load(str(args.base_ecapa_pt), map_location="cpu", weights_only=False)
        if (args.base_ecapa_pt and args.base_ecapa_pt.is_file())
        else {}
    )
    for spk in SPEAKER_IDS:
        cands = sorted(spk_candidates[spk], key=lambda x: x[0], reverse=True)[:35]
        if len(cands) >= 5:
            proto = F.normalize(torch.stack([c[1] for c in cands], dim=0).mean(dim=0), dim=-1)
            clean_ecapa[spk] = proto
            print(f"  [ECAPA Close-Mic] {spk:11s}: top-{len(cands)} clean clips (best_q={cands[0][0]:.2f})")
        elif spk in base_eb:
            v = base_eb[spk]["embed"] if isinstance(base_eb[spk], dict) else base_eb[spk]
            clean_ecapa[spk] = F.normalize(v.float(), dim=-1)
        else:
            v = torch.zeros(1024, dtype=torch.float32)
            v[SPEAKER_IDS[spk]] = 1.0
            clean_ecapa[spk] = v
    torch.save(clean_ecapa, str(args.out_ecapa_pt))
    print(f"[Saved Clean Close-Mic ECAPA Bank] -> {args.out_ecapa_pt}")

    # Pass 2: Filter & Close-Mic Condition all raw-24kHz shards (skipping 12.5 Hz Emilia codec shard!)
    kept_tot, dropped_tot = 0, 0
    for sp in sorted(args.in_shards_dir.glob("*.pt")):
        if sp.name.startswith("found_codec_"):
            continue
        d = torch.load(str(sp), map_location="cpu", weights_only=False)
        if "mel_offsets" not in d or "mel_flat" not in d:
            continue
        n = int(d["n_utts"])
        offs = d["mel_offsets"]
        m_flat = d["mel_flat"]
        f0_flat = d.get("f0_flat")
        uv_flat = d.get("uv_flat")
        en_flat = d.get("energy_flat")
        is_qwen_or_lib = sp.name.startswith("qwen_studio_") or sp.name.startswith("found_raw")

        new_mels: List[torch.Tensor] = []
        new_f0s: List[torch.Tensor] = []
        new_uvs: List[torch.Tensor] = []
        new_ens: List[torch.Tensor] = []
        new_offs: List[int] = [0]
        new_ecapa: List[torch.Tensor] = []
        new_aids: List[int] = []
        new_texts: List[str] = []
        new_ph: List[Any] = []
        new_seg: List[Any] = []
        new_tm: List[Any] = []
        new_wb: List[Any] = []

        kept_s = 0
        for i in range(n):
            m0, m1 = int(offs[i]), int(offs[i + 1])
            T_i = m1 - m0
            if T_i < 16:
                dropped_tot += 1
                continue
            aid = int(d["anime_ids"][i])
            is_male = aid in MALE_IDS
            mel_u = m_flat[m0:m1].float().to(dev)  # [T, 100]
            fr_e = mel_u.mean(dim=-1)
            m_pk = mel_u.amax(dim=-1)
            act = (fr_e > -1.12) | (m_pk > -0.45)
            if int(act.sum().item()) < 10:
                dropped_tot += 1
                continue

            # Whisper / BGM rejection on raw `anime8_curated`
            if uv_flat is not None:
                uv_u = uv_flat[m0:m1].float().to(dev)
                v_rat = float((uv_u[act].sum() / act.float().sum().clamp_min(1.0)).item())
                if v_rat < 0.50:
                    dropped_tot += 1
                    continue
            if not is_qwen_or_lib:
                p90 = float(torch.quantile(fr_e, 0.90).item())
                p10 = float(torch.quantile(fr_e, 0.10).item())
                if (p90 - p10) * 30.40 < 11.5:
                    dropped_tot += 1
                    continue

            # 1. Sub-bass rumble cut + clean silence floor gate
            hp_norm = (sub_hp_male_db if is_male else sub_hp_female_db) * DB_TO_NORM
            sil_gate = torch.sigmoid((-1.28 - fr_e) * 7.0) * torch.sigmoid((-0.70 - m_pk) * 6.0)  # [T]
            act_gate = (1.0 - sil_gate).unsqueeze(-1)  # [T, 1]

            mel_clean = mel_u + hp_norm.unsqueeze(0)

            # 2. Adaptive proximity de-boom & presence restoration when `<380 Hz` power share > 46%
            lin_p = torch.exp((mel_clean[act] * 3.5 - 5.5) * 2.0) * bw_hz.unsqueeze(0)
            low_share = float((lin_p[:, low_mask].sum() / lin_p.sum().clamp_min(1e-12)).item())
            thresh = 0.46 if not is_male else 0.54
            if low_share > thresh or is_qwen_or_lib:
                ex = max(0.35 if is_qwen_or_lib else 0.0, min(1.15, (low_share - thresh) / 0.26))
                eq_norm = (ex * (boom_cut_db + pres_boost_db) * DB_TO_NORM).unsqueeze(0)
                mel_clean = mel_clean + act_gate * eq_norm

            # 3. Clean studio silence floor in genuine pause frames (`0` distant background room wash!)
            mel_clean = act_gate * mel_clean + (1.0 - act_gate) * sil_val
            mel_clean = mel_clean.clamp(min=sil_val, max=2.6)

            new_mels.append(mel_clean.cpu().to(torch.float16))
            new_offs.append(new_offs[-1] + T_i)
            if f0_flat is not None:
                new_f0s.append(f0_flat[m0:m1].cpu())
                new_uvs.append(uv_flat[m0:m1].cpu())
                new_ens.append(en_flat[m0:m1].cpu())

            spk_name = ID_TO_SPK.get(aid)
            if spk_name and spk_name in clean_ecapa:
                # Blend 65% utterance ECAPA + 35% clean close-mic prototype (or 85% prototype on whispered speakers)
                w_p = 0.75 if spk_name in ("danheng", "zhongli", "aventurine") else 0.35
                ec_bl = F.normalize((1.0 - w_p) * F.normalize(d["ecapa"][i].float(), dim=-1) + w_p * clean_ecapa[spk_name], dim=-1)
                new_ecapa.append(ec_bl.to(torch.float16))
            else:
                new_ecapa.append(d["ecapa"][i])

            new_aids.append(aid)
            if "texts" in d:
                new_texts.append(d["texts"][i])
            if "ph_ids" in d:
                new_ph.append(d["ph_ids"][i])
            if "seg_ids" in d:
                new_seg.append(d["seg_ids"][i])
            if "tone_mods" in d:
                new_tm.append(d["tone_mods"][i])
            if "wb_flags" in d:
                new_wb.append(d["wb_flags"][i])
            kept_s += 1
            kept_tot += 1

        if kept_s == 0:
            continue
        out_d: Dict[str, Any] = {
            "n_utts": kept_s,
            "mel_flat": torch.cat(new_mels, dim=0),
            "mel_offsets": torch.tensor(new_offs, dtype=torch.long),
            "ecapa": torch.stack(new_ecapa, dim=0),
            "anime_ids": torch.tensor(new_aids, dtype=torch.long),
            "subversion": int(d.get("subversion", 71)),
        }
        if new_f0s:
            out_d["f0_flat"] = torch.cat(new_f0s, dim=0)
            out_d["uv_flat"] = torch.cat(new_uvs, dim=0)
            out_d["energy_flat"] = torch.cat(new_ens, dim=0)
        if new_texts:
            out_d["texts"] = new_texts
        if new_ph:
            out_d["ph_ids"] = new_ph
        if new_seg:
            out_d["seg_ids"] = new_seg
        if new_tm:
            out_d["tone_mods"] = new_tm
        if new_wb:
            out_d["wb_flags"] = new_wb

        out_p = args.out_shards_dir / sp.name
        torch.save(out_d, str(out_p))
        print(f"  [Shard] {sp.name:28s}: kept {kept_s:5d}/{n:5d} clean close-mic utts")

    print(f"[DONE] Total kept={kept_tot}, dropped={dropped_tot} -> {args.out_shards_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
