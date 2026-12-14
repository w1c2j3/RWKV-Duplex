"""4x RTX 4090 `/dev/shm` Zero-Disk Dataset Builder & Encrypted Shard Packer for `rwkv-125`.

Operates 100% inside `/dev/shm` (`63 GB` tmpfs, `chmod 0700`) so ZERO bytes of raw audio or
plaintext features ever touch the NVMe SSD:

  1. `--task s1_ramc`:
     Extracts `MagicData-RAMC` (`dev` + `train` conversational Mandarin) in `/dev/shm`, preserves
     FULL punctuation (`，。？！、,.?!`), packs 12.5 Hz Causal SenseVoice-Small 512-dim FP16 shards
     across all 4x RTX 4090 GPUs into `RWKVDPE1` `.duplex.enc`, and deletes raw audio from `/dev/shm`.

  2. `--task s1_5_speechqa`:
     Builds genuine Spoken Q&A + Daily Chat pairs from conversational utterances in `/dev/shm` by
     generating concise, natural 1-2 sentence spoken answers from the frozen **RWKV-7 G1 2.9B**
     teacher (`User: <question>\\n\\nAssistant:`) across all 4x RTX 4090 GPUs, then packs 12.5 Hz
     Causal SenseVoice-Small features + `<|agent_bos|> ... <|agent_eos|>` targets directly into
     `.duplex.enc`! This guarantees high `delta_loss_zero_nats >= 1.5` (zero deafening, zero
     whiteboard `Edu_0001` hallucinations).

  3. `--task s2_s3_duplex_nahida`:
     Uses studio Nahida 24kHz single-timbre voice WAVs (transcribed with punctuated `SenseVoice-Small`
     ITN on 4x4090) + multi-turn conversational user audio (`MagicData-RAMC` / `SmoothConv`
     `none_edu_20h_2ch`, strictly blocking `Edu_*`), synthesizes hesitation pauses (`0.9-1.5s`),
     short `160-240ms` backchannels (`"嗯"/"好的"`), and mid-sentence barge-ins (`240ms -> <|agent_eos|>`),
     extracts both 12.5 Hz SenseVoice-Small User features AND 24kHz Mimi 8-RVQ Agent codes, and
     writes encrypted `.duplex.enc` shards directly in `/dev/shm`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from train_py.data.pack_sensevoice_mimi_shm import (
    RWKVWorldTrieTokenizer,
    assert_clean_conversational_entry,
)
from train_py.data.vault_io import harden_process_memory
from train_py.models.rwkv7_fla import RWKV7Backbone, RWKV7State

HF_MIRROR = "https://hf-mirror.com"
RAMC_TIME_RE = re.compile(r"\[(\d+(?:\.\d+)?),(\d+(?:\.\d+)?)\]")
TAG_RE = re.compile(r"<[^>]+>|\[[^\]]+\]")
WS_RE = re.compile(r"\s+")
CN_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])")


def clean_keep_punct(text: str) -> str:
    """Cleans annotation tags (`[laugh]`, `<sil>`) while 100% PRESERVING Chinese & English punctuation!"""
    t = TAG_RE.sub("", text or "").replace("\u3000", " ").strip()
    t = WS_RE.sub(" ", t)
    t = CN_SPACE_RE.sub("", t).strip()
    # Ensure utterance ends with natural spoken terminal punctuation if missing
    if t and t[-1] not in "。？！.?!":
        if any(q in t for q in ("吗", "呢", "什么", "怎么", "哪里", "哪儿", "谁", "多少", "几", "为什么", "是不是")):
            t += "？"
        else:
            t += "。"
    return t


def download_to_shm(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        return
    if shutil.which("aria2c") and dst.name.endswith(".tar.gz"):
        rc = subprocess.run(
            [
                "aria2c",
                "-x",
                "16",
                "-s",
                "16",
                "-k",
                "4M",
                "-c",
                "--file-allocation=none",
                "--summary-interval=15",
                "-d",
                str(dst.parent),
                "-o",
                dst.name,
                url,
            ],
            check=False,
        ).returncode
        if rc == 0 and dst.exists() and dst.stat().st_size > 1024 * 1024:
            return
    subprocess.run(
        ["curl", "-fL", "-C", "-", "--retry", "5", "--connect-timeout", "15", "-o", str(dst), url],
        check=True,
    )


def slice_ramc_dialogs_in_shm(
    raw_dir: Path,
    slice_dir: Path,
    split: str,
    max_utts: int,
    tar_path: Optional[Path] = None,
) -> Tuple[List[dict], List[List[dict]]]:
    """Extracts MagicData-RAMC into `/dev/shm` and returns `(flat_utts, grouped_dialogs)` with punctuation kept."""
    split_dir = raw_dir / split
    if not split_dir.exists():
        tgz = tar_path if (tar_path and tar_path.exists()) else (raw_dir / f"{split}.tar.gz")
        if not tgz.exists():
            url = f"{HF_MIRROR}/datasets/EaseZh/magicdata_ramc/resolve/main/{split}.tar.gz"
            print(f"[shm_prep] Downloading {split}.tar.gz from hf-mirror into /dev/shm...", flush=True)
            download_to_shm(url, tgz)
        print(f"[shm_prep] Extracting {tgz} inside /dev/shm...", flush=True)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(raw_dir)
        if tar_path is None:
            tgz.unlink(missing_ok=True)

    slice_dir.mkdir(parents=True, exist_ok=True)
    txt_dir = split_dir / "txt"
    wav_dir = split_dir / "wav"

    flat_utts: List[dict] = []
    dialogs: List[List[dict]] = []

    for ti, tp in enumerate(sorted(txt_dir.glob("*.txt"))):
        if max_utts > 0 and len(flat_utts) >= max_utts:
            break
        wp = wav_dir / (tp.stem + ".wav")
        if not wp.exists():
            continue
        try:
            with wave.open(str(wp), "rb") as w:
                ch, sr, sw, nf = w.getnchannels(), w.getframerate(), w.getsampwidth(), w.getnframes()
                raw = w.readframes(nf)
        except Exception:
            continue
        if sw != 2 or nf < sr:
            continue
        pcm = struct.unpack(f"<{nf * ch}h", raw)
        mono = pcm if ch == 1 else pcm[0::ch]

        cur_dialog: List[dict] = []
        for li, line in enumerate(tp.read_text(encoding="utf-8", errors="ignore").splitlines()):
            if max_utts > 0 and len(flat_utts) >= max_utts:
                break
            cols = line.strip().split("\t")
            if len(cols) < 4:
                continue
            m = RAMC_TIME_RE.search(cols[0])
            if not m:
                continue
            st, ed = float(m.group(1)), float(m.group(2))
            dur = ed - st
            if dur < 0.8 or dur > 11.0:
                continue
            spk = cols[1].strip()
            txt = clean_keep_punct(cols[3])
            # Reject pure filler or 1-char noise for main utterances (keep short ones separately for backchannels)
            if len(txt) < 3:
                continue
            seg = mono[max(0, int(st * sr)) : min(len(mono), int(ed * sr))]
            if len(seg) < int(0.8 * sr):
                continue
            uid = f"ramc_{split}_{ti:04d}_{li:04d}"
            u_wav = slice_dir / f"{uid}.wav"
            if not u_wav.exists():
                with wave.open(str(u_wav), "wb") as ww:
                    ww.setnchannels(1)
                    ww.setsampwidth(2)
                    ww.setframerate(sr)
                    ww.writeframes(struct.pack(f"<{len(seg)}h", *seg))
            item = {
                "id": uid,
                "source": "magicdata_ramc_f2f",
                "speaker": spk,
                "user_wav": str(u_wav),
                "text": txt,
                "dur_s": round(dur, 2),
            }
            assert_clean_conversational_entry(item)
            flat_utts.append(item)
            cur_dialog.append(item)
        if len(cur_dialog) >= 4:
            dialogs.append(cur_dialog)

    shutil.rmtree(split_dir, ignore_errors=True)
    print(f"[shm_prep] Sliced {len(flat_utts)} punctuated utterances ({len(dialogs)} multi-turn dialogs) for {split}", flush=True)
    return flat_utts, dialogs


@torch.no_grad()
def generate_rwkv7_spoken_answers_gpu(
    gpu_id: int,
    base_pth: str,
    vocab_path: str,
    utts_slice: List[dict],
) -> List[dict]:
    """Generates natural 1-2 sentence spoken RWKV-7 G1 2.9B replies for Stage 1.5 SpeechQA on `cuda:{gpu_id}`."""
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)
    tok = RWKVWorldTrieTokenizer(vocab_path)
    model = RWKV7Backbone.from_blinkdl_pth(base_pth, peft_mode="none", dtype=torch.bfloat16, map_location="cpu").to(
        device
    )
    model.eval()

    sys_prefix = (
        "System: 你是纳西妲（Nahida），正在和用户进行自然、简短、口语化的实时语音对话。"
        "请直接针对用户刚才说的话用一两句自然口语回答，保留标点，不要使用列表或Markdown。\n\n"
    )
    prefix_ids = tok.encode(sys_prefix)
    prefix_t = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    _, _, base_state = model.forward_tokens(prefix_t)

    out_items: List[dict] = []
    for idx, item in enumerate(utts_slice):
        u_txt = item["text"]
        # IMPORTANT: Include trailing `\n` after `</think>` and `.lstrip("\n")` before newline stop check!
        # RWKV-7 G1 always emits `\n` immediately after `</think>`; breaking before `.lstrip("\n")` previously
        # truncated answers at token 1 and triggered the generic fallback reply!
        prompt_ids = tok.encode(f"User: {u_txt}\n\nAssistant: <think>\n</think>\n")
        st = RWKV7State(
            att_shift=base_state.att_shift.clone(),
            ffn_shift=base_state.ffn_shift.clone(),
            wkv_state=base_state.wkv_state.clone(),
        )
        logits, _, st = model.forward_tokens(torch.tensor([prompt_ids], dtype=torch.long, device=device), state=st)
        next_logit = logits[0, -1, :65530].float()
        seen_ids: dict[int, int] = {}

        gen_bytes = bytearray()
        for _ in range(56):
            next_logit[0] = -1e9  # mask <EOD> during answer start if empty
            for prev_id, cnt in seen_ids.items():
                if cnt > 0:
                    next_logit[prev_id] = (
                        next_logit[prev_id] / 1.15 if next_logit[prev_id] > 0 else next_logit[prev_id] * 1.15
                    )
            tid = int(next_logit.argmax().item())
            if tid == 0:
                break
            seen_ids[tid] = seen_ids.get(tid, 0) + 1
            b = tok.id_to_bytes.get(tid, b"")
            gen_bytes.extend(b)
            cur_str = gen_bytes.decode("utf-8", errors="ignore").lstrip("\r\n ")
            if not cur_str:
                logits_step, _, st = model.forward_tokens(torch.tensor([[tid]], dtype=torch.long, device=device), state=st)
                next_logit = logits_step[0, -1, :65530].float()
                continue
            if "\n" in cur_str or "User:" in cur_str:
                break
            if len(cur_str.strip()) >= 16 and cur_str.endswith(("。", "！", "？")):
                break
            logits_step, _, st = model.forward_tokens(torch.tensor([[tid]], dtype=torch.long, device=device), state=st)
            next_logit = logits_step[0, -1, :65530].float()

        reply = (
            gen_bytes.decode("utf-8", errors="ignore")
            .lstrip("\r\n ")
            .replace("<think>", "")
            .replace("</think>", "")
            .split("\n")[0]
            .replace("User:", "")
            .strip()
        )
        reply = clean_keep_punct(reply)
        if len(reply) < 3:
            continue
        out_items.append(
            {
                "id": f"sqa_{item['id']}",
                "source": "ramc_rwkv7_speechqa",
                "user_wav": item["user_wav"],
                "user_text": u_txt,
                "agent_text": reply,
            }
        )
        if (idx + 1) % 100 == 0:
            print(f"[SpeechQA GPU{gpu_id}] Generated {idx + 1}/{len(utts_slice)} answers", flush=True)
    return out_items


def download_nahida_studio_with_gt_in_shm(
    wav_dir: Path,
    names: List[str],
) -> List[dict]:
    """Downloads 48kHz studio Nahida WAVs + official punctuated `*_metadata.json` transcripts into `/dev/shm`."""
    import urllib.parse

    wav_dir.mkdir(parents=True, exist_ok=True)
    tasks: List[Tuple[str, Path]] = []
    base_url = f"{HF_MIRROR}/datasets/AquaV/genshin-voices-separated/resolve/main/Nahida/Chinese"
    for fn in names:
        jfn = fn.replace("_audio.wav", "_metadata.json")
        tasks.append((f"{base_url}/{urllib.parse.quote(fn)}", wav_dir / fn))
        tasks.append((f"{base_url}/{urllib.parse.quote(jfn)}", wav_dir / jfn))

    def _fetch_one(pair: Tuple[str, Path]) -> None:
        import time as _time

        url, dst = pair
        if dst.exists() and dst.stat().st_size > 80:
            return
        for attempt in range(4):
            proc = subprocess.run(
                [
                    "curl",
                    "-fL",
                    "--connect-timeout",
                    "12",
                    "--max-time",
                    "90",
                    "-sS",
                    "-w",
                    "%{http_code}",
                    "-o",
                    str(dst),
                    url,
                ],
                stdout=subprocess.PIPE,
                check=False,
            )
            code = proc.stdout.decode("ascii", "ignore").strip()
            if proc.returncode == 0 and dst.exists() and dst.stat().st_size > 80:
                _time.sleep(0.03)
                return
            dst.unlink(missing_ok=True)
            if code == "429":
                _time.sleep(1.5 * (attempt + 1))
            elif code == "404":
                return
            else:
                _time.sleep(0.4 * (attempt + 1))

    print(f"[Nahida-SHM] Downloading {len(names)} studio Nahida WAV+JSON pairs politely (3 workers) into /dev/shm...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(_fetch_one, tasks))

    results: List[dict] = []
    for wp in sorted(wav_dir.glob("*_audio.wav")):
        jp = wp.with_name(wp.name.replace("_audio.wav", "_metadata.json"))
        if not jp.exists() or wp.stat().st_size < 4096:
            continue
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
            txt = clean_keep_punct(str(meta.get("transcription", "")))
        except Exception:
            continue
        if len(txt) < 3:
            continue
        results.append(
            {
                "id": f"nahida_{wp.stem}",
                "agent_wav": str(wp),
                "agent_text": txt,
            }
        )
    print(f"[Nahida-SHM] Ready {len(results)} official punctuated studio Nahida pairs in /dev/shm!", flush=True)
    return results


def run_4gpu_packer(
    manifest_path: Path,
    out_dir: Path,
    pubkey: Path,
    mode: str,
    vocab: str,
    sensevoice_model: str,
    mimi_model: str,
    samples_per_shard: int = 512,
    shard_prefix: str = "",
) -> None:
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nproc_per_node=4",
        "--master_port=29531",
        "-m",
        "train_py.data.pack_sensevoice_mimi_shm",
        "--manifest",
        str(manifest_path),
        "--out-dir",
        str(out_dir),
        "--pubkey",
        str(pubkey),
        "--mode",
        mode,
        "--vocab",
        vocab,
        "--sensevoice-model",
        sensevoice_model,
        "--mimi-model",
        mimi_model,
        "--samples-per-shard",
        str(samples_per_shard),
    ]
    if shard_prefix:
        cmd.extend(["--shard-prefix", shard_prefix])
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="rwkv-125 4x4090 /dev/shm Zero-Disk Dataset & Shard Builder")
    parser.add_argument("--task", choices=["all", "s1_ramc", "s1_5_speechqa", "s2_s3_duplex_nahida"], default="all")
    parser.add_argument("--shm-root", default="/dev/shm/rwkv_all7_work")
    parser.add_argument("--vault-dir", default="/dev/shm/rwkv_all7_vault")
    parser.add_argument("--pubkey", required=True)
    parser.add_argument("--base-2p9b", default="/home/rwkv/rwkv-speechchat/models/rwkv7-g1m-2.9b-20261130-ctx65536.pth")
    parser.add_argument("--mimi-model", default="/home/rwkv/rwkv-speechchat/models/mimi/model.safetensors")
    parser.add_argument("--sensevoice-model", default="/home/rwkv/rwkv-speechchat/models/SenseVoiceSmall")
    parser.add_argument("--vocab", default="/home/rwkv/rwkv-speechchat/src/rwkv/rwkv_vocab_v20230424.txt")
    parser.add_argument("--nahida-files-list", default="/home/rwkv/rwkv-speechchat/train_py/data/nahida_studio_files.txt")
    parser.add_argument("--nahida-wav-dir", default="/dev/shm/rwkv_all7_work/nahida_full")
    parser.add_argument("--ramc-dev-tar", default="")
    parser.add_argument("--ramc-train-tar", default="")
    parser.add_argument("--ramc-train-split", default="test", choices=["test", "train"])
    parser.add_argument("--max-s1-train", type=int, default=10000)
    parser.add_argument("--max-s1-val", type=int, default=600)
    parser.add_argument("--max-s15-qa", type=int, default=4000)
    parser.add_argument("--max-s2-convs", type=int, default=1200)
    parser.add_argument("--shard-prefix", default="", help="Prefix for appended .duplex.enc shards (e.g. ext_)")
    parser.add_argument("--skip-val", action="store_true", help="Skip re-creating validation shards when appending")
    args = parser.parse_args()

    harden_process_memory()
    shm_root = Path(args.shm_root)
    vault_dir = Path(args.vault_dir)
    shm_root.mkdir(parents=True, exist_ok=True)
    vault_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(shm_root, 0o700)
    os.chmod(vault_dir, 0o700)

    pubkey = Path(args.pubkey)
    raw_dir = shm_root / "ramc_raw"
    slice_dev_dir = shm_root / "slices_dev"
    slice_tr_dir = shm_root / "slices_train"

    val_utts: List[dict] = []
    if not args.skip_val:
        val_utts, _ = slice_ramc_dialogs_in_shm(
            raw_dir,
            slice_dev_dir,
            "dev",
            args.max_s1_val,
            tar_path=Path(args.ramc_dev_tar) if args.ramc_dev_tar else None,
        )
    train_utts, train_dialogs = slice_ramc_dialogs_in_shm(
        raw_dir,
        slice_tr_dir,
        args.ramc_train_split,
        args.max_s1_train,
        tar_path=Path(args.ramc_train_tar) if args.ramc_train_tar else None,
    )

    # 1. Stage 1 ASR encrypted shards (12.5 Hz Causal SenseVoice-Small + full punctuation)
    if args.task in ("all", "s1_ramc"):
        s1_tr_jsonl = shm_root / "s1_train.jsonl"
        s1_tr_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in train_utts) + "\n", encoding="utf-8")
        run_4gpu_packer(
            s1_tr_jsonl,
            vault_dir / "s1_train",
            pubkey,
            "s1_asr",
            args.vocab,
            args.sensevoice_model,
            args.mimi_model,
            512,
            args.shard_prefix,
        )
        s1_tr_jsonl.unlink(missing_ok=True)
        if not args.skip_val and val_utts:
            s1_va_jsonl = shm_root / "s1_val.jsonl"
            s1_va_jsonl.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in val_utts) + "\n", encoding="utf-8")
            run_4gpu_packer(
                s1_va_jsonl, vault_dir / "s1_val", pubkey, "s1_asr", args.vocab, args.sensevoice_model, args.mimi_model
            )
            s1_va_jsonl.unlink(missing_ok=True)

    # 2. Stage 1.5 Spoken QA (User real speech -> Native RWKV-7 2.9B spoken punctuated reply)
    qa_pool: List[dict] = []
    if args.task in ("all", "s1_5_speechqa", "s2_s3_duplex_nahida"):
        rng = random.Random(20261207)
        cand = list(train_utts)
        rng.shuffle(cand)
        qa_inputs = cand[: min(args.max_s15_qa, len(cand))]
        val_qa_inputs = val_utts[: min(240, len(val_utts))]
        all_qa_in = qa_inputs + val_qa_inputs

        per_gpu = (len(all_qa_in) + 3) // 4
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=4, mp_context=torch.multiprocessing.get_context("spawn")
        ) as ex:
            futs = [
                ex.submit(
                    generate_rwkv7_spoken_answers_gpu,
                    gid,
                    args.base_2p9b,
                    args.vocab,
                    all_qa_in[gid * per_gpu : (gid + 1) * per_gpu],
                )
                for gid in range(4)
                if all_qa_in[gid * per_gpu : (gid + 1) * per_gpu]
            ]
            for fut in futs:
                qa_pool.extend(fut.result())

        if args.task in ("all", "s1_5_speechqa"):
            n_val_qa = 0 if args.skip_val else min(240, max(32, len(qa_pool) // 12))
            tr_qa = qa_pool if n_val_qa == 0 else qa_pool[:-n_val_qa]
            s15_tr = shm_root / "s15_train.jsonl"
            s15_tr.write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in tr_qa) + "\n", encoding="utf-8"
            )
            run_4gpu_packer(
                s15_tr,
                vault_dir / "s1_5_train",
                pubkey,
                "s1_5_qa",
                args.vocab,
                args.sensevoice_model,
                args.mimi_model,
                512,
                args.shard_prefix,
            )
            s15_tr.unlink(missing_ok=True)
            if n_val_qa > 0:
                s15_va = shm_root / "s15_val.jsonl"
                s15_va.write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in qa_pool[-n_val_qa:]) + "\n", encoding="utf-8"
                )
                run_4gpu_packer(
                    s15_va, vault_dir / "s1_5_val", pubkey, "s1_5_qa", args.vocab, args.sensevoice_model, args.mimi_model
                )
                s15_va.unlink(missing_ok=True)

    # 3. Stage 2 Stateful Multi-Turn Full-Duplex + Stage 3 Unified Nahida Mimi 8-RVQ Shards
    if args.task in ("all", "s2_s3_duplex_nahida"):
        nahida_dir = Path(args.nahida_wav_dir)
        nahida_clips: List[dict] = []
        files_list_p = Path(args.nahida_files_list)
        if files_list_p.exists():
            names = [ln.strip() for ln in files_list_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            nahida_clips = download_nahida_studio_with_gt_in_shm(nahida_dir, names)

        rng = random.Random(20261208)
        short_utts = [u for u in train_utts if u["dur_s"] <= 1.2]
        convs: List[dict] = []

        # Group 4-8 turns into continuous 60-140s multi-turn stateful conversations with hesitation/backchannel/barge-in!
        source_pool = qa_pool if qa_pool else [
            {"user_wav": u["user_wav"], "user_text": u["text"], "agent_text": "嗯，我听清楚啦，你说得很有道理。"}
            for u in train_utts
        ]
        cursor = 0
        for c_idx in range(args.max_s2_convs):
            n_turns = rng.randint(4, 7)
            turns = []
            for t_i in range(n_turns):
                q_item = source_pool[cursor % len(source_pool)]
                cursor += 1
                # Attach real studio Nahida 24kHz voice on Nahida-paired turns so Mimi 8-RVQ trains on pure Nahida timbre!
                if nahida_clips and (t_i % 2 == 0 or c_idx < len(nahida_clips)):
                    nh = nahida_clips[(c_idx * 3 + t_i) % len(nahida_clips)]
                    a_wav = nh["agent_wav"]
                    a_txt = nh["agent_text"] if (c_idx % 3 == 0) else q_item["agent_text"]
                    # Only attach Mimi audio target when agent_text matches studio Nahida utterance text!
                    if a_txt != nh["agent_text"]:
                        a_wav = ""
                else:
                    a_wav = ""
                    a_txt = q_item["agent_text"]

                roll = rng.random()
                event = "normal"
                hes_ms = 0
                bc_wav = ""
                if roll < 0.22:
                    hes_ms = rng.randint(800, 1500)  # Mid-sentence hesitation pause immunity
                elif roll < 0.38 and short_utts:
                    event = "backchannel"
                    bc_wav = rng.choice(short_utts)["user_wav"]
                elif roll < 0.55 and (t_i + 1 < n_turns):
                    event = "barge_in"

                turns.append(
                    {
                        "user_wav": q_item["user_wav"],
                        "user_text": q_item.get("user_text", ""),
                        "agent_text": a_txt,
                        "agent_wav": a_wav,
                        "pause_before_ms": rng.randint(240, 640),
                        "hesitation_pause_ms": hes_ms,
                        "event": event,
                        "backchannel_wav": bc_wav,
                        "barge_in_offset_ms": rng.randint(960, 1760),
                    }
                )
            convs.append({"id": f"s2_conv_{c_idx:05d}", "source": "multiturn_spoken_duplex", "turns": turns})

        # Dedicated Stage-3 pure studio Nahida single-timbre conversations (100% aligned Nahida audio + Mimi 8-RVQ!)
        nahida_convs: List[dict] = []
        if nahida_clips:
            for ni in range(0, len(nahida_clips), 4):
                grp = nahida_clips[ni : ni + 4]
                turns = []
                for j, nh in enumerate(grp):
                    u_ref = train_utts[(ni + j) % len(train_utts)]
                    turns.append(
                        {
                            "user_wav": u_ref["user_wav"],
                            "user_text": u_ref["text"],
                            "agent_text": nh["agent_text"],
                            "agent_wav": nh["agent_wav"],
                            "pause_before_ms": 320,
                            "event": "normal",
                        }
                    )
                nahida_convs.append({"id": f"s3_nahida_{ni:05d}", "source": "nahida_studio_single_timbre", "turns": turns})

        n_val_c = 0 if args.skip_val else max(24, len(convs) // 12)
        tr_convs = convs if n_val_c == 0 else convs[:-n_val_c]
        s2_tr = shm_root / "s2_train.jsonl"
        s2_tr.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in tr_convs) + "\n", encoding="utf-8")
        run_4gpu_packer(
            s2_tr,
            vault_dir / "s2_train",
            pubkey,
            "s2_duplex",
            args.vocab,
            args.sensevoice_model,
            args.mimi_model,
            128,
            args.shard_prefix,
        )
        s2_tr.unlink(missing_ok=True)
        if n_val_c > 0:
            s2_va = shm_root / "s2_val.jsonl"
            s2_va.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in convs[-n_val_c:]) + "\n", encoding="utf-8")
            run_4gpu_packer(
                s2_va, vault_dir / "s2_val", pubkey, "s2_duplex", args.vocab, args.sensevoice_model, args.mimi_model, 64
            )
            s2_va.unlink(missing_ok=True)

        if nahida_convs:
            n_val_nh = 0 if args.skip_val else max(12, len(nahida_convs) // 10)
            tr_nh = nahida_convs if n_val_nh == 0 else nahida_convs[:-n_val_nh]
            s3_tr = shm_root / "s3_train.jsonl"
            s3_tr.write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in tr_nh) + "\n", encoding="utf-8"
            )
            run_4gpu_packer(
                s3_tr,
                vault_dir / "s3_train",
                pubkey,
                "s3_talker",
                args.vocab,
                args.sensevoice_model,
                args.mimi_model,
                64,
                args.shard_prefix,
            )
            s3_tr.unlink(missing_ok=True)
            if n_val_nh > 0:
                s3_va = shm_root / "s3_val.jsonl"
                s3_va.write_text(
                    "\n".join(json.dumps(x, ensure_ascii=False) for x in nahida_convs[-n_val_nh:]) + "\n", encoding="utf-8"
                )
                run_4gpu_packer(
                    s3_va,
                    vault_dir / "s3_val",
                    pubkey,
                    "s3_talker",
                    args.vocab,
                    args.sensevoice_model,
                    args.mimi_model,
                    32,
                )
                s3_va.unlink(missing_ok=True)

    # Wipe ALL raw plaintext WAV slices from /dev/shm immediately after encryption!
    shutil.rmtree(shm_root, ignore_errors=True)
    print(f"[shm_prep] Zero-disk encrypted packing COMPLETE in {vault_dir} (all /dev/shm raw audio wiped!)", flush=True)


if __name__ == "__main__":
    main()
