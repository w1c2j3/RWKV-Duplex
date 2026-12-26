#!/usr/bin/env python3
"""Multi-Speaker Qwen3-TTS-12Hz-0.6B/1.7B CustomVoice SFT Trainer.

Fixes three upstream `sft_12hz.py` bugs and extends to balanced multi-speaker CustomVoice SFT:
  1. Applies `talker.text_projection(...)` on text embeddings (required for 0.6B where 2048 != 1024).
  2. Computes exact zero-shift `F.cross_entropy` on both Talker codec-0 and CodePredictor codec-1..15
     (avoids `ForCausalLMLoss` double-shift bug and uses exact pre-frame `past_hidden`).
  3. Initializes each speaker slot (`spk_id = 3000..`) with the speaker's mean ECAPA embedding,
     trains with exact inference-aligned `language="Chinese"` / `"Auto"` prefixes, and exports a
     standalone `tts_model_type="custom_voice"` checkpoint directly compatible with
     `FasterQwen3TTS.generate_custom_voice_streaming`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import save_file
from torch.utils.data import DataLoader, Dataset


def prepare_codes_and_speakers(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    base_dir = Path(args.init_model_path)
    dev = torch.device(args.device)

    print(f"[prepare] Loading base model from {base_dir} on {dev}...", flush=True)
    wrap = Qwen3TTSModel.from_pretrained(
        str(base_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map=str(dev)
    )
    m = wrap.model
    st = m.speech_tokenizer

    for split in ("train", "val"):
        in_p = data_dir / f"{split}_raw.jsonl"
        out_p = data_dir / f"{split}_codes.jsonl"
        rows = [json.loads(line) for line in in_p.read_text(encoding="utf-8").splitlines() if line.strip()]
        print(f"[prepare] Encoding {split}: {len(rows)} utterances...", flush=True)
        t0 = time.perf_counter()
        out_rows = []
        bs = args.encode_batch_size
        for i in range(0, len(rows), bs):
            chunk = rows[i : i + bs]
            paths = [r["audio"] for r in chunk]
            enc = st.encode(paths)
            for r, code in zip(chunk, enc.audio_codes):
                arr = code.cpu().tolist()
                if len(arr) < 8 or len(arr) > 220:
                    continue
                r2 = dict(r)
                r2["audio_codes"] = arr
                out_rows.append(r2)
            if (i // bs) % 10 == 0 or i + bs >= len(rows):
                print(
                    f"  [{split}] {min(i + bs, len(rows))}/{len(rows)} "
                    f"({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )
        with out_p.open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[prepare] Wrote {len(out_rows)} encoded rows -> {out_p}", flush=True)

    # Compute mean ECAPA speaker embedding per speaker from up to 32 clean train clips (3-6s preferred)
    train_rows = [
        json.loads(line)
        for line in (data_dir / "train_codes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_spk: Dict[str, List[Dict[str, Any]]] = {}
    for r in train_rows:
        by_spk.setdefault(r["speaker"], []).append(r)

    spk_init: Dict[str, Dict[str, Any]] = {}
    with torch.no_grad():
        for spk, srows in sorted(by_spk.items()):
            # Prefer mid-length studio utterances (3.0s - 6.5s) for cleanest ECAPA speaker vector
            srows_sorted = sorted(srows, key=lambda x: abs(x.get("dur_s", 4.5) - 4.5))[:32]
            vecs = []
            for r in srows_sorted:
                w24, _ = librosa.load(r["audio"], sr=24000, mono=True)
                mel = (
                    mel_spectrogram(
                        torch.from_numpy(w24).unsqueeze(0),
                        n_fft=1024,
                        num_mels=128,
                        sampling_rate=24000,
                        hop_size=256,
                        win_size=1024,
                        fmin=0,
                        fmax=12000,
                    )
                    .transpose(1, 2)
                    .to(dev, dtype=m.dtype)
                )
                vec = m.speaker_encoder(mel)[0].float()
                vecs.append(vec)
            mean_vec = torch.stack(vecs, dim=0).mean(dim=0)
            # Match original ECAPA average norm (not unit-shrunk!) so scale matches pretrained distribution
            avg_norm = torch.stack([v.norm() for v in vecs]).mean()
            mean_vec = mean_vec * (avg_norm / (mean_vec.norm() + 1e-8))
            spk_init[spk] = {
                "spk_id": int(srows[0]["spk_id"]),
                "speaker_zh": srows[0].get("speaker_zh", spk),
                "embed": mean_vec.cpu(),
                "n_clips": len(srows),
                "norm": float(mean_vec.norm().item()),
            }
            print(
                f"  [ecapa] {spk:12s} id={srows[0]['spk_id']} clips={len(srows):3d} norm={mean_vec.norm().item():.3f}",
                flush=True,
            )

    torch.save(spk_init, data_dir / "speaker_init_embeds.pt")
    print(f"[prepare] Saved speaker embeddings -> {data_dir / 'speaker_init_embeds.pt'}", flush=True)


class MultiSpeakerTTSDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]], wrap: Qwen3TTSModel, is_train: bool = True):
        self.rows = rows
        self.is_train = is_train
        self.samples: List[Dict[str, Any]] = []
        for r in rows:
            in_ids = wrap._tokenize_texts([wrap._build_assistant_text(r["text"])])[0]  # [1, L]
            role_ids = in_ids[0, :3].clone()
            txt_ids = in_ids[0, 3:-5].clone()
            codes = torch.tensor(r["audio_codes"], dtype=torch.long)  # [T, 16]
            self.samples.append({
                "role_ids": role_ids,
                "txt_ids": txt_ids,
                "codes": codes,
                "spk_id": int(r["spk_id"]),
                "speaker": r["speaker"],
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def build_batch_embeddings(
    batch: List[Dict[str, Any]],
    m: Any,
    use_chinese_prob: float,
    rng: random.Random,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds exact inference-aligned batched sequences (right-padded) and exact non-shifted targets.

    Returns:
      seq_in:        [B, S_max, H]
      attn_mask:     [B, S_max] (1 for valid, 0 for right pad)
      target_c0:     [B, S_max] (-100 outside audio+eos prediction slots)
      cp_h_mask:     [B, S_max] (True at exact `past_hidden` slots [L_pre-1 .. L_pre-1+T-1])
      flat_codes:    [N_total_frames, 16] (concatenated target codes aligned 1:1 with `cp_h_mask`)
    """
    cfg = m.config
    tc = cfg.talker_config
    dev = m.talker.device
    text_emb = lambda ids: m.talker.text_projection(m.talker.get_text_embeddings()(ids))
    codec_emb = m.talker.get_input_embeddings()
    cp_embs = m.talker.code_predictor.get_input_embeddings()

    tts_bos, tts_eos, tts_pad = text_emb(
        torch.tensor([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]], device=dev)
    ).chunk(3, dim=1)
    # Remove batch dim -> [1, H]
    tts_bos = tts_bos.squeeze(0)
    tts_eos = tts_eos.squeeze(0)
    tts_pad = tts_pad.squeeze(0)

    lang_zh = tc.codec_language_id["chinese"]
    seqs = []
    t_c0_list = []
    cp_masks = []
    all_codes = []

    for item in batch:
        role_ids = item["role_ids"].to(dev)
        txt_ids = item["txt_ids"].to(dev)
        codes = item["codes"].to(dev)  # [T, 16]
        spk_id = item["spk_id"]
        T = codes.shape[0]

        use_zh = rng.random() < use_chinese_prob
        if use_zh:
            c_pre_ids = torch.tensor(
                [tc.codec_think_id, tc.codec_think_bos_id, lang_zh, tc.codec_think_eos_id, spk_id, tc.codec_pad_id],
                device=dev,
                dtype=torch.long,
            )
            e_pre_txt = torch.cat([tts_pad.expand(5, -1), tts_bos], dim=0)
        else:
            c_pre_ids = torch.tensor(
                [tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id, spk_id, tc.codec_pad_id],
                device=dev,
                dtype=torch.long,
            )
            e_pre_txt = torch.cat([tts_pad.expand(4, -1), tts_bos], dim=0)

        e_role = text_emb(role_ids.unsqueeze(0)).squeeze(0)
        e_pre = e_pre_txt + codec_emb(c_pre_ids)

        n_txt = txt_ids.shape[0]
        e_txt_toks = torch.cat([text_emb(txt_ids.unsqueeze(0)).squeeze(0), tts_eos], dim=0)
        e_txt = e_txt_toks + codec_emb(torch.full((n_txt + 1,), tc.codec_pad_id, device=dev, dtype=torch.long))
        e_bos = tts_pad + codec_emb(torch.tensor([tc.codec_bos_id], device=dev, dtype=torch.long))

        # Audio frames 0..T-1 (sum of codec_0 + code_predictor embeddings 1..15 + tts_pad)
        e_aud = codec_emb(codes[:, 0]) + tts_pad.expand(T, -1)
        for q in range(1, 16):
            e_aud = e_aud + cp_embs[q - 1](codes[:, q])

        seq = torch.cat([e_role, e_pre, e_txt, e_bos, e_aud], dim=0)  # [L_pre + T, H]
        L_pre = e_role.shape[0] + e_pre.shape[0] + e_txt.shape[0] + 1
        S = seq.shape[0]

        t_c0 = torch.full((S,), -100, device=dev, dtype=torch.long)
        # Position L_pre - 1 (codec_bos) predicts codes[0, 0]; L_pre + T - 1 predicts codec_eos!
        t_c0[L_pre - 1 : L_pre - 1 + T] = codes[:, 0]
        t_c0[L_pre - 1 + T] = tc.codec_eos_token_id

        cp_m = torch.zeros((S,), device=dev, dtype=torch.bool)
        cp_m[L_pre - 1 : L_pre - 1 + T] = True

        seqs.append(seq)
        t_c0_list.append(t_c0)
        cp_masks.append(cp_m)
        all_codes.append(codes)

    B = len(batch)
    S_max = max(s.shape[0] for s in seqs)
    H = seqs[0].shape[1]
    seq_in = torch.zeros((B, S_max, H), device=dev, dtype=seqs[0].dtype)
    attn_mask = torch.zeros((B, S_max), device=dev, dtype=torch.long)
    target_c0 = torch.full((B, S_max), -100, device=dev, dtype=torch.long)
    cp_h_mask = torch.zeros((B, S_max), device=dev, dtype=torch.bool)

    for i, (seq, t_c0, cp_m) in enumerate(zip(seqs, t_c0_list, cp_masks)):
        S = seq.shape[0]
        seq_in[i, :S] = seq
        attn_mask[i, :S] = 1
        target_c0[i, :S] = t_c0
        cp_h_mask[i, :S] = cp_m

    flat_codes = torch.cat(all_codes, dim=0)
    return seq_in, attn_mask, target_c0, cp_h_mask, flat_codes


def compute_step_loss(
    m: Any,
    batch: List[Dict[str, Any]],
    use_chinese_prob: float,
    rng: random.Random,
    cp_weight: float = 0.35,
    cp_chunk: int = 256,
) -> Tuple[torch.Tensor, float, float]:
    seq_in, attn_mask, target_c0, cp_h_mask, flat_codes = build_batch_embeddings(
        batch, m, use_chinese_prob, rng
    )
    m.talker.rope_deltas = None
    out = m.talker(
        inputs_embeds=seq_in,
        attention_mask=attn_mask,
        labels=None,
        output_hidden_states=True,
        use_cache=False,
    )
    V = out.logits.size(-1)
    loss_c0 = F.cross_entropy(
        out.logits.float().reshape(-1, V), target_c0.reshape(-1), ignore_index=-100
    )

    hs = out.hidden_states[0][-1]  # [B, S_max, H]
    past_h = hs[cp_h_mask]  # [N_frames, H]
    assert past_h.shape[0] == flat_codes.shape[0], f"{past_h.shape[0]} vs {flat_codes.shape[0]}"

    codec_emb = m.talker.get_input_embeddings()
    cp_embs = m.talker.code_predictor.get_input_embeddings()
    N = flat_codes.shape[0]
    loss_cp_acc = torch.zeros((), device=seq_in.device, dtype=torch.float32)

    for s0 in range(0, N, cp_chunk):
        s1 = min(N, s0 + cp_chunk)
        ph = past_h[s0:s1]
        fc = flat_codes[s0:s1]
        cp_in = [ph.unsqueeze(1), codec_emb(fc[:, :1])]
        for q in range(1, 15):
            cp_in.append(cp_embs[q - 1](fc[:, q : q + 1]))
        cp_in = torch.cat(cp_in, dim=1)  # [chunk, 16, H]
        cp_out = m.talker.code_predictor.forward_finetune(inputs_embeds=cp_in, labels=None)
        V_cp = cp_out.logits.size(-1)
        l_chunk = F.cross_entropy(
            cp_out.logits.float().reshape(-1, V_cp), fc[:, 1:].reshape(-1), reduction="sum"
        )
        loss_cp_acc = loss_cp_acc + l_chunk

    loss_cp = loss_cp_acc / float(N * 15)
    loss = loss_c0 + cp_weight * loss_cp
    return loss, float(loss_c0.item()), float(loss_cp.item())


@torch.no_grad()
def evaluate(m: Any, val_loader: DataLoader, cp_weight: float = 0.35) -> Tuple[float, float, float]:
    m.eval()
    rng = random.Random(42)
    tot_loss = tot_c0 = tot_cp = 0.0
    n_batches = 0
    for batch in val_loader:
        loss, l_c0, l_cp = compute_step_loss(m, batch, use_chinese_prob=1.0, rng=rng, cp_weight=cp_weight)
        tot_loss += float(loss.item())
        tot_c0 += l_c0
        tot_cp += l_cp
        n_batches += 1
    m.train()
    d = max(1, n_batches)
    return tot_loss / d, tot_c0 / d, tot_cp / d


def save_custom_voice_checkpoint(
    m: Any,
    base_dir: Path,
    out_dir: Path,
    spk_init: Dict[str, Dict[str, Any]],
    meta_extra: Dict[str, Any],
) -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(base_dir, out_dir)

    cfg_path = out_dir / "config.json"
    cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_dict["tts_model_type"] = "custom_voice"
    tc = cfg_dict.get("talker_config", {})
    tc["spk_id"] = {name: int(info["spk_id"]) for name, info in sorted(spk_init.items(), key=lambda kv: kv[1]["spk_id"])}
    tc["spk_is_dialect"] = {name: False for name in tc["spk_id"]}
    cfg_dict["talker_config"] = tc
    cfg_path.write_text(json.dumps(cfg_dict, indent=2, ensure_ascii=False), encoding="utf-8")

    # Drop speaker_encoder weights (not used in custom_voice inference -> saves disk & VRAM!)
    state_dict = {
        k: v.detach().to("cpu", dtype=torch.bfloat16).contiguous()
        for k, v in m.state_dict().items()
        if not k.startswith("speaker_encoder.")
    }
    save_file(state_dict, str(out_dir / "model.safetensors"))

    voices_meta = {
        "model_type": "custom_voice",
        "base_model": str(base_dir.name),
        "speakers": [
            {
                "id": name,
                "spk_id": int(info["spk_id"]),
                "name_zh": info.get("speaker_zh", name),
            }
            for name, info in sorted(spk_init.items(), key=lambda kv: kv[1]["spk_id"])
        ],
        **meta_extra,
    }
    (out_dir / "voices_meta.json").write_text(
        json.dumps(voices_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[save] Exported standalone CustomVoice checkpoint -> {out_dir}", flush=True)


def train_multispeaker(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    base_dir = Path(args.init_model_path)
    out_root = Path(args.output_model_path)
    out_root.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    spk_init: Dict[str, Dict[str, Any]] = torch.load(data_dir / "speaker_init_embeds.pt", weights_only=False)
    print(f"[train] Loaded {len(spk_init)} speaker ECAPA initializations:", list(spk_init.keys()), flush=True)

    wrap = Qwen3TTSModel.from_pretrained(
        str(base_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map=str(dev)
    )
    m = wrap.model

    # Drop unused modules during talker training to save VRAM
    if hasattr(m, "speaker_encoder") and m.speaker_encoder is not None:
        del m.speaker_encoder
    if hasattr(m, "speech_tokenizer") and m.speech_tokenizer is not None:
        m.speech_tokenizer.model.to("cpu")
        for p in m.speech_tokenizer.model.parameters():
            p.requires_grad_(False)
    torch.cuda.empty_cache()

    # Initialize the K speaker slots in codec_embedding from mean ECAPA speaker embeddings
    with torch.no_grad():
        emb_w = m.talker.get_input_embeddings().weight
        for name, info in spk_init.items():
            sid = int(info["spk_id"])
            emb_w[sid].copy_(info["embed"].to(emb_w.device, dtype=emb_w.dtype))

    train_rows = [json.loads(l) for l in (data_dir / "train_codes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (data_dir / "val_codes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    train_ds = MultiSpeakerTTSDataset(train_rows, wrap, is_train=True)
    val_ds = MultiSpeakerTTSDataset(val_rows, wrap, is_train=False)

    collate_raw = lambda x: x
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_raw, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_raw)

    # Verify right-padded batch parity vs single-sample forward on 2 val samples before Step 0!
    m.eval()
    if len(val_ds) >= 2:
        with torch.no_grad():
            s0, s1 = val_ds[0], val_ds[1]
            t0_n, t1_n = int(s0["codes"].shape[0]), int(s1["codes"].shape[0])
            l_batch, c0_b, cp_b = compute_step_loss(
                m, [s0, s1], use_chinese_prob=1.0, rng=random.Random(0), cp_weight=args.cp_weight
            )
            _, c0_0, cp_0 = compute_step_loss(
                m, [s0], use_chinese_prob=1.0, rng=random.Random(0), cp_weight=args.cp_weight
            )
            _, c0_1, cp_1 = compute_step_loss(
                m, [s1], use_chinese_prob=1.0, rng=random.Random(0), cp_weight=args.cp_weight
            )
            c0_single = (c0_0 * (t0_n + 1) + c0_1 * (t1_n + 1)) / float(t0_n + t1_n + 2)
            cp_single = (cp_0 * t0_n + cp_1 * t1_n) / float(max(1, t0_n + t1_n))
            l_single = c0_single + args.cp_weight * cp_single
            diff = abs(float(l_batch.item()) - l_single)
            print(
                f"[sanity] Pre-train val batch(2)={l_batch.item():.4f} (c0={c0_b:.4f}, cp={cp_b:.4f}) "
                f"vs single-weighted={l_single:.4f} (c0={c0_single:.4f}, cp={cp_single:.4f}) | abs_diff={diff:.4f}",
                flush=True,
            )
            assert diff < 0.15, f"Right-padded batch(2) vs single-sample loss mismatch: diff={diff:.4f}"
    elif len(val_ds) == 1:
        with torch.no_grad():
            l_single_t, c0_s, cp_s = compute_step_loss(
                m, [val_ds[0]], use_chinese_prob=1.0, rng=random.Random(0), cp_weight=args.cp_weight
            )
            print(f"[sanity] Pre-train val single(1) loss={l_single_t.item():.4f} (c0={c0_s:.4f}, cp={cp_s:.4f})", flush=True)

    # Evaluate initial Step-0 val loss
    v0_tot, v0_c0, v0_cp = evaluate(m, val_loader, cp_weight=args.cp_weight)
    print(f"[val epoch 0 (init)] total={v0_tot:.4f} c0={v0_c0:.4f} cp={v0_cp:.4f}", flush=True)

    no_wd_ids = set()
    for mod in m.talker.modules():
        if isinstance(mod, (torch.nn.Embedding, torch.nn.LayerNorm, torch.nn.GroupNorm)) or mod.__class__.__name__.endswith("Norm"):
            for p in mod.parameters(recurse=False):
                no_wd_ids.add(id(p))

    wd_params, nowd_params = [], []
    for name, p in m.talker.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if (
            id(p) in no_wd_ids
            or p.squeeze().ndim < 2
            or lname.endswith(".bias")
            or "emb" in lname
            or "norm" in lname
        ):
            nowd_params.append(p)
        else:
            wd_params.append(p)
    trainable_params = wd_params + nowd_params
    opt_groups = [
        g
        for g in (
            {"params": wd_params, "weight_decay": args.weight_decay},
            {"params": nowd_params, "weight_decay": 0.0},
        )
        if g["params"]
    ]
    optimizer = torch.optim.AdamW(opt_groups, lr=args.lr, betas=(0.9, 0.95))

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.num_epochs
    warmup_steps = max(10, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    rng = random.Random(args.seed)
    best_val = v0_tot
    global_step = 0
    m.train()
    optimizer.zero_grad(set_to_none=True)

    t_start = time.perf_counter()
    num_batches = len(train_loader)
    for epoch in range(1, args.num_epochs + 1):
        ep_t0 = time.perf_counter()
        ep_loss = ep_c0 = ep_cp = 0.0
        n_micro = 0
        win_loss = win_c0 = win_cp = 0.0
        win_micro = 0
        for step_idx, batch in enumerate(train_loader, start=1):
            loss, l_c0, l_cp = compute_step_loss(
                m, batch, use_chinese_prob=0.85, rng=rng, cp_weight=args.cp_weight
            )
            bi = step_idx - 1
            win_start = (bi // args.grad_accum) * args.grad_accum
            actual_accum = min(args.grad_accum, num_batches - win_start)
            (loss / actual_accum).backward()
            loss_val = float(loss.item())
            ep_loss += loss_val
            ep_c0 += l_c0
            ep_cp += l_cp
            n_micro += 1
            win_loss += loss_val
            win_c0 += l_c0
            win_cp += l_cp
            win_micro += 1

            if step_idx % args.grad_accum == 0 or step_idx == num_batches:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if (global_step % 25 == 0 or global_step == 1 or step_idx == num_batches) and win_micro > 0:
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"  ep={epoch}/{args.num_epochs} step={global_step}/{total_steps} "
                        f"lr={cur_lr:.2e} loss={win_loss/win_micro:.4f} (c0={win_c0/win_micro:.4f} cp={win_cp/win_micro:.4f}) "
                        f"elapsed={time.perf_counter()-t_start:.0f}s",
                        flush=True,
                    )
                    win_loss = win_c0 = win_cp = 0.0
                    win_micro = 0

        val_tot, val_c0, val_cp = evaluate(m, val_loader, cp_weight=args.cp_weight)
        ep_dt = time.perf_counter() - ep_t0
        print(
            f"[epoch {epoch}/{args.num_epochs} DONE in {ep_dt:.1f}s] "
            f"train={ep_loss/max(1,n_micro):.4f} | val={val_tot:.4f} (c0={val_c0:.4f}, cp={val_cp:.4f}) "
            f"| peak_vram={torch.cuda.max_memory_allocated()/1024/1024:.0f} MiB",
            flush=True,
        )
        if val_tot < best_val:
            best_val = val_tot
            save_custom_voice_checkpoint(
                m,
                base_dir,
                out_root / "best",
                spk_init,
                meta_extra={
                    "best_epoch": epoch,
                    "val_total_loss": round(val_tot, 4),
                    "val_c0_loss": round(val_c0, 4),
                    "val_cp_loss": round(val_cp, 4),
                    "init_val_total_loss": round(v0_tot, 4),
                },
            )

    # Also save final epoch if different or useful
    save_custom_voice_checkpoint(
        m,
        base_dir,
        out_root / "last",
        spk_init,
        meta_extra={"final_epoch": args.num_epochs, "best_val_total_loss": round(best_val, 4)},
    )
    print(
        f"\nTRAINING COMPLETE in {(time.perf_counter()-t_start)/60:.1f} min! "
        f"Init val={v0_tot:.4f} -> Best val={best_val:.4f}",
        flush=True,
    )


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--data-dir", default=str(root / "models/datasets/anime8_curated"))
    ap.add_argument("--init-model-path", default=str(root / "models/Qwen3-TTS-12Hz-0.6B-Base"))
    ap.add_argument("--output-model-path", default=str(root / "models/Qwen3-TTS-12Hz-0.6B-Anime8"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--encode-batch-size", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--cp-weight", type=float, default=0.35)
    ap.add_argument("--num-epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.prepare:
        prepare_codes_and_speakers(args)
    if args.train:
        train_multispeaker(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
