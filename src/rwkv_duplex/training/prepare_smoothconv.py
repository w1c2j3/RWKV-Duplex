"""SmoothConv & DuplexConv 360ms Time-Slice feature extractor & shard packager.

Downloads dual-channel Chinese full-duplex conversations directly from Hugging Face
(`qualialabsAI/SmoothConv` and `qualialabsAI/DuplexConv`), extracts frozen 16.67Hz
SenseVoiceSmall (512d) acoustic features with causal chunked look-back, aligns
ground-truth turn labels (`complete`/`incomplete`/`backchannel`/`wait` + overlaps)
to exact 360ms time slices (6 raw frames -> 3 audio tokens), injects 15% idle/noise
slices for L_PID regularization, and writes compact `.pt` training shards.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from rwkv_duplex.protocol.timeslice import ControlTokenId, SENSEVOICE_TIMESLICE


@dataclass(frozen=True)
class UtteranceSpan:
    channel: int
    start_s: float
    end_s: float
    text: str
    turn_label: str  # "complete", "incomplete", "backchannel", "wait", etc.


@dataclass(frozen=True)
class TimeSliceWindow:
    """One self-contained packed training sequence (fits inside ctx_len=512..1024)."""

    token_ids: np.ndarray     # int32 [L], -1 at audio token slots
    labels: np.ndarray        # int32 [L], -100 on ignored positions
    audio_feats: np.ndarray   # float16 [N_slices, 6, D_enc]
    idle_mask: np.ndarray     # uint8 [L], 1 on silence/noise <|ignore|> positions
    source_id: str
    perspective: int          # 0 => ch0=User/ch1=Asst, 1 => ch1=User/ch0=Asst


def parse_smoothconv_json(raw: dict[str, Any]) -> list[UtteranceSpan]:
    """Parse SmoothConv / DuplexConv JSON annotations into sorted UtteranceSpans."""
    spans: list[UtteranceSpan] = []
    for inst in raw.get("instances", []):
        ch = int(inst.get("channelIndex", 0))
        start = float(inst.get("start", 0.0))
        end = float(inst.get("end", start))
        if end <= start:
            continue
        attrs = inst.get("attributes") or {}
        turn_label = str(attrs.get("turn", "complete")).strip().lower()
        raw_text = str(inst.get("text", ""))
        # Strip dataset annotation markup tags like <pause>, <laughter>, <breath>
        text = re.sub(r"<[^>]+>", "", raw_text)
        text = re.sub(r"\s+", " ", text).strip()
        spans.append(
            UtteranceSpan(
                channel=ch,
                start_s=start,
                end_s=end,
                text=text,
                turn_label=turn_label,
            )
        )
    spans.sort(key=lambda s: (s.start_s, s.end_s))
    return spans


def _allocate_text_to_slices(
    span: UtteranceSpan,
    slice_sec: float,
    num_slices: int,
) -> list[tuple[int, str, bool, bool]]:
    """Distribute an assistant utterance's text across 360ms slices proportionally by time.

    Returns list of `(slice_idx, text_piece, is_start, is_end)`.
    """
    if not span.text:
        return []
    s0 = max(0, int(math.floor(span.start_s / slice_sec)))
    s1 = min(num_slices - 1, max(s0, int(math.floor((span.end_s - 1e-4) / slice_sec))))
    n_slots = s1 - s0 + 1
    chars = span.text
    out: list[tuple[int, str, bool, bool]] = []
    prev_pos = 0
    for k in range(n_slots):
        frac = (k + 1) / float(n_slots)
        cur_pos = len(chars) if k == n_slots - 1 else int(round(frac * len(chars)))
        piece = chars[prev_pos:cur_pos]
        prev_pos = cur_pos
        out.append((s0 + k, piece, k == 0, k == n_slots - 1))
    return out


def build_timeslice_windows_from_dialogue(
    user_encoder_feats: np.ndarray,
    spans: Sequence[UtteranceSpan],
    *,
    user_channel: int,
    assistant_channel: int,
    encode_fn: Callable[[str], list[int]],
    source_id: str,
    max_seq_len: int = 768,
    noise_slice_ratio: float = 0.15,
    rng: random.Random | None = None,
) -> list[TimeSliceWindow]:
    """Convert one 2-channel conversation + pre-extracted User features into L2 training windows.

    Args:
        user_encoder_feats: float16/float32 array `[T_raw, D_enc]` at 16.67Hz (60ms/frame).
        spans: parsed `UtteranceSpan` list for both channels.
        user_channel / assistant_channel: channel mapping (0/1 or 1/0).
        encode_fn: RWKV tokenizer `encode(text) -> list[int]`.
    """
    rng = rng or random.Random(42)
    slice_sec = SENSEVOICE_TIMESLICE.timeslice_ms / 1000.0  # 0.36s
    raw_per_slice = int(round(SENSEVOICE_TIMESLICE.timeslice_ms / SENSEVOICE_TIMESLICE.raw_frame_ms))  # 6
    toks_per_slice = SENSEVOICE_TIMESLICE.audio_tokens_per_slice  # 3

    t_raw, d_enc = user_encoder_feats.shape
    num_slices = t_raw // raw_per_slice
    if num_slices < 4:
        return []

    user_spans = [s for s in spans if s.channel == user_channel]
    asst_spans = [s for s in spans if s.channel == assistant_channel]

    # Map assistant text pieces & interruption markers to exact 360ms slice indices
    asst_by_slice: dict[int, list[tuple[str, bool, bool, bool]]] = {}
    for sp in asst_spans:
        # Check if user interrupted this assistant utterance before it completed
        interrupted_at_s: float | None = None
        if sp.turn_label == "incomplete":
            interrupted_at_s = sp.end_s
        else:
            for u in user_spans:
                if (
                    u.turn_label != "backchannel"
                    and sp.start_s + 0.36 < u.start_s < sp.end_s - 0.15
                    and (u.end_s - u.start_s) >= 0.45
                ):
                    interrupted_at_s = u.start_s + 0.36
                    break

        allocs = _allocate_text_to_slices(sp, slice_sec, num_slices)
        for s_idx, piece, is_start, is_end in allocs:
            slice_end_s = (s_idx + 1) * slice_sec
            was_cut = interrupted_at_s is not None and slice_end_s >= interrupted_at_s
            asst_by_slice.setdefault(s_idx, []).append((piece, is_start, is_end, was_cut))
            if was_cut:
                break

    # Precompute active user span lookup per slice
    def _user_state_at(s_idx: int) -> tuple[str, bool]:
        t0 = s_idx * slice_sec
        t1 = t0 + slice_sec
        active = [u for u in user_spans if u.end_s > t0 and u.start_s < t1]
        if not active:
            return "silence", True
        # Prefer non-backchannel if overlapping
        for u in active:
            if u.turn_label == "backchannel":
                return "backchannel", False
            if u.end_s > t1 + 0.12 or u.turn_label == "incomplete":
                return "incomplete", False
        return active[-1].turn_label, False

    # Construct linear interleaved token stream + slice list, then pack into max_seq_len windows
    windows: list[TimeSliceWindow] = []
    cur_tokens: list[int] = []
    cur_labels: list[int] = []
    cur_idle: list[int] = []
    cur_feats: list[np.ndarray] = []

    def _flush_window() -> None:
        nonlocal cur_tokens, cur_labels, cur_idle, cur_feats
        if len(cur_tokens) >= 32 and len(cur_feats) >= 2 and any(y != -100 for y in cur_labels):
            windows.append(
                TimeSliceWindow(
                    token_ids=np.asarray(cur_tokens, dtype=np.int32),
                    labels=np.asarray(cur_labels, dtype=np.int32),
                    audio_feats=np.stack(cur_feats, axis=0).astype(np.float16),
                    idle_mask=np.asarray(cur_idle, dtype=np.uint8),
                    source_id=source_id,
                    perspective=user_channel,
                )
            )
        cur_tokens, cur_labels, cur_idle, cur_feats = [], [], [], []

    asst_currently_speaking = False
    consecutive_silence = 0

    for s_idx in range(num_slices):
        u_state, is_quiet = _user_state_at(s_idx)
        asst_events = asst_by_slice.get(s_idx, [])
        feat_slice = user_encoder_feats[s_idx * raw_per_slice : (s_idx + 1) * raw_per_slice]

        # Skip long runs of empty silence in the middle, keeping ~15% idle slices for L_PID
        if is_quiet and not asst_events and not asst_currently_speaking:
            consecutive_silence += 1
            if consecutive_silence > 2 and rng.random() > noise_slice_ratio:
                continue
        else:
            consecutive_silence = 0

        # Determine exact control token & assistant payload for this 360ms slice
        slice_asst_tokens: list[int] = []
        slice_is_idle = False

        if asst_events:
            has_new_start = any(ev[1] for ev in asst_events)
            # If user made a backchannel while assistant continues -> <|ignore|> then continue text!
            if u_state == "backchannel" and asst_currently_speaking and not has_new_start:
                ctrl_id = int(ControlTokenId.IGNORE)
                slice_is_idle = False
            elif has_new_start or not asst_currently_speaking:
                ctrl_id = int(ControlTokenId.RESPONSE)
                asst_currently_speaking = True
            else:
                # Continuing assistant output across slices while user is quiet
                ctrl_id = int(ControlTokenId.IGNORE) if is_quiet else int(ControlTokenId.RESPONSE)
                slice_is_idle = is_quiet

            for piece, _is_start, is_end, was_cut in asst_events:
                if piece:
                    slice_asst_tokens.extend(encode_fn(piece))
                if was_cut:
                    slice_asst_tokens.append(int(ControlTokenId.INTERRUPTED))
                    asst_currently_speaking = False
                elif is_end:
                    slice_asst_tokens.append(int(ControlTokenId.EOT))
                    asst_currently_speaking = False
        else:
            if u_state == "incomplete":
                ctrl_id = int(ControlTokenId.INCOMPLETE)
            elif u_state in ("backchannel", "silence", "wait"):
                ctrl_id = int(ControlTokenId.IGNORE)
                slice_is_idle = is_quiet
            else:
                # User finished sentence, assistant may start in next slice
                ctrl_id = int(ControlTokenId.INCOMPLETE)

        # Build exact token layout for this 360ms slice:
        #   <|a_start|> [-1, -1, -1] <|a_end|> <ctrl_id> [assistant_text_tokens...]
        # Label alignment: shifted next-token prediction happens in trainer, so `labels[i]`
        # stores the target token AT position `i` (trainer uses logits[:, :-1] vs labels[:, 1:]).
        step_toks = (
            [int(ControlTokenId.AUDIO_START)]
            + [-1] * toks_per_slice
            + [int(ControlTokenId.AUDIO_END), ctrl_id]
            + slice_asst_tokens
        )
        step_lbls = (
            [-100] * (1 + toks_per_slice + 1)  # no CE loss on predicting input audio frames
            + [ctrl_id]                         # supervise control token prediction!
            + slice_asst_tokens                 # supervise assistant spoken text + EOT/INTERRUPTED!
        )
        step_idle = (
            [1 if slice_is_idle else 0] * (1 + toks_per_slice + 1)
            + [1 if slice_is_idle else 0]
            + [0] * len(slice_asst_tokens)
        )

        # Flush window if adding this slice would exceed max_seq_len
        if len(cur_tokens) + len(step_toks) > max_seq_len:
            _flush_window()
            if len(step_toks) > max_seq_len:
                step_toks = step_toks[:max_seq_len]
                step_lbls = step_lbls[:max_seq_len]
                step_idle = step_idle[:max_seq_len]

        cur_tokens.extend(step_toks)
        cur_labels.extend(step_lbls)
        cur_idle.extend(step_idle)
        cur_feats.append(feat_slice)

    _flush_window()
    return windows


class SenseVoiceFeatureExtractor:
    """Extracts frozen 512-dim 16.67Hz SenseVoiceSmall SAN-M encoder features on GPU."""

    def __init__(self, device: str = "cuda", model_id: str = "FunAudioLLM/SenseVoiceSmall") -> None:
        self.device = device
        self.model_id = model_id
        self.encoder_dim = 512
        self._model = None
        self._frontend = None
        self._load()

    def _load(self) -> None:
        import torch
        from funasr import AutoModel

        am = AutoModel(
            model=self.model_id,
            hub="hf",
            device=self.device,
            disable_update=True,
            disable_pbar=True,
        )
        self._model = am.model.eval().to(self.device)
        self._frontend = am.kwargs["frontend"]
        for p in self._model.parameters():
            p.requires_grad_(False)
        self.encoder_dim = int(getattr(self._model.encoder, "output_size", lambda: 512)())

    @staticmethod
    def _ensure_16k_mono(wav: np.ndarray, sr: int) -> np.ndarray:
        if sr != 16000:
            from scipy.signal import resample_poly
            g = math.gcd(16000, sr)
            wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
        return np.ascontiguousarray(wav, dtype=np.float32)

    def extract_causal_chunked(
        self,
        wav_mono: np.ndarray,
        sample_rate: int = 16000,
        *,
        slice_ms: int = 360,
        lookback_ms: int = 1440,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Extract strictly causal chunked-lookback encoder features `[N_slices * 6, 512]` FP16.

        Every 360ms slice sees ONLY `[t - 1.44s, t + 0.36s]` (zero future audio beyond
        the slice boundary), matching real-time Phase 2 streaming inference 100%.
        """
        import torch

        wav = self._ensure_16k_mono(wav_mono, sample_rate)
        step_samples = int(16000 * slice_ms / 1000)       # 5760
        lookback_samples = int(16000 * lookback_ms / 1000)  # 23040
        frames_per_slice = int(round(slice_ms / 60.0))    # 6

        num_slices = len(wav) // step_samples
        if num_slices == 0:
            return np.zeros((0, self.encoder_dim), dtype=np.float16)

        all_chunks: list[np.ndarray] = []
        assert self._model is not None and self._frontend is not None

        with torch.no_grad():
            for start_s in range(0, num_slices, batch_size):
                end_s = min(num_slices, start_s + batch_size)
                feats_list = []
                lens_list = []
                for s in range(start_s, end_s):
                    seg_end = (s + 1) * step_samples
                    seg_start = max(0, seg_end - (lookback_samples + step_samples))
                    seg = wav[seg_start:seg_end]
                    if len(seg) < step_samples:
                        seg = np.pad(seg, (step_samples - len(seg), 0))
                    t_wav = torch.from_numpy(seg).unsqueeze(0)
                    fbank, fbank_len = self._frontend(t_wav, torch.tensor([len(seg)], dtype=torch.int32))
                    feats_list.append(fbank[0])
                    lens_list.append(int(fbank_len[0].item()))

                max_t = max(f.shape[0] for f in feats_list)
                d_in = feats_list[0].shape[1]
                batch_in = torch.zeros((len(feats_list), max_t, d_in), dtype=torch.float32, device=self.device)
                for idx, f in enumerate(feats_list):
                    batch_in[idx, : f.shape[0]] = f.to(self.device)
                batch_lens = torch.tensor(lens_list, dtype=torch.int32, device=self.device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
                    enc_out, enc_lens = self._model.encoder(batch_in, batch_lens)

                enc_np = enc_out.float().cpu().numpy()
                for idx, elen in enumerate(enc_lens.cpu().tolist()):
                    valid = enc_np[idx, :elen]
                    if valid.shape[0] >= frames_per_slice:
                        tail = valid[-frames_per_slice:]
                    else:
                        pad = np.zeros((frames_per_slice - valid.shape[0], self.encoder_dim), dtype=np.float32)
                        tail = np.concatenate([pad, valid], axis=0)
                    all_chunks.append(tail.astype(np.float16))

        return np.concatenate(all_chunks, axis=0)  # [num_slices * 6, 512]


class SimpleByteTrieTokenizer:
    """Pure-Python RWKV World (`rwkv_vocab_v20230424.txt`) greedy longest-match tokenizer for Colab."""

    def __init__(self, vocab_path: str | Path) -> None:
        import ast

        self.idx2token: dict[int, bytes] = {}
        self.root: dict[int, Any] = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split(" ")
                if len(parts) < 3:
                    continue
                idx = int(parts[0])
                raw_expr = " ".join(parts[1:-1])
                val = ast.literal_eval(raw_expr)
                b = val.encode("utf-8") if isinstance(val, str) else bytes(val)
                self.idx2token[idx] = b
                node = self.root
                for byte in b:
                    node = node.setdefault(byte, {})
                node[-1] = idx

    def encode(self, text: str) -> list[int]:
        data = text.encode("utf-8")
        out: list[int] = []
        i = 0
        n = len(data)
        while i < n:
            node = self.root
            best_idx = None
            best_end = i
            j = i
            while j < n and data[j] in node:
                node = node[data[j]]
                j += 1
                if -1 in node:
                    best_idx = node[-1]
                    best_end = j
            if best_idx is None:
                i += 1
            else:
                out.append(best_idx)
                i = best_end
        return out

    def decode(self, ids: Sequence[int]) -> str:
        raw = b"".join(self.idx2token.get(int(i), b"") for i in ids if int(i) in self.idx2token)
        return raw.decode("utf-8", errors="replace")


def prepare_smoothconv_shards(
    out_dir: str | Path,
    vocab_path: str | Path,
    *,
    max_clips: int = 200,
    max_seq_len: int = 768,
    shard_size: int = 256,
    device: str = "cuda",
    cache_dir: str | Path = "/content/hf_cache",
) -> dict[str, Any]:
    """Download SmoothConv clips from HuggingFace, extract causal SenseVoice features, and write `.pt` shards."""
    import soundfile as sf
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tok = SimpleByteTrieTokenizer(vocab_path)
    extractor = SenseVoiceFeatureExtractor(device=device)

    api = HfApi()
    all_files = api.list_repo_files("qualialabsAI/SmoothConv", repo_type="dataset")
    json_files = sorted(f for f in all_files if f.endswith(".json") and "2ch" in f)
    if max_clips > 0:
        json_files = json_files[:max_clips]

    print(f"[prepare_smoothconv] Found {len(json_files)} dual-channel clips to process -> {out_path}")
    t0 = time.perf_counter()
    rng = random.Random(2026)

    buffer: list[dict[str, Any]] = []
    shard_idx = 0
    total_windows = 0
    total_audio_sec = 0.0
    processed_clips = 0

    def _save_shard() -> None:
        nonlocal shard_idx, buffer
        if not buffer:
            return
        sp = out_path / f"smoothconv_shard_{shard_idx:04d}.pt"
        torch.save(buffer, str(sp))
        print(f"[prepare_smoothconv] Saved {sp.name} ({len(buffer)} windows)")
        shard_idx += 1
        buffer = []

    def _download_clip(jf: str) -> tuple[str, dict[str, Any] | None, np.ndarray | None, int, str | None]:
        wf = jf[:-5] + ".wav"
        try:
            local_j = hf_hub_download(
                "qualialabsAI/SmoothConv", jf, repo_type="dataset", cache_dir=str(cache_dir)
            )
            local_w = hf_hub_download(
                "qualialabsAI/SmoothConv", wf, repo_type="dataset", cache_dir=str(cache_dir)
            )
            with open(local_j, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
            wav, sr = sf.read(local_w, dtype="float32", always_2d=True)
            return jf, meta, wav, sr, None
        except Exception as exc:
            return jf, None, None, 0, str(exc)

    from collections import deque

    max_prefetch = 12
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending: deque[Any] = deque()
        it_files = iter(json_files)
        for _ in range(min(max_prefetch, len(json_files))):
            pending.append(pool.submit(_download_clip, next(it_files)))

        for clip_i in range(len(json_files)):
            fut = pending.popleft()
            nxt = next(it_files, None)
            if nxt is not None:
                pending.append(pool.submit(_download_clip, nxt))

            jf, meta, wav, sr, err = fut.result()
            if err is not None or meta is None or wav is None:
                print(f"[warn] Skipping {jf}: {err}", flush=True)
                continue

            if wav.shape[1] < 2:
                continue
            spans = parse_smoothconv_json(meta)
            if not spans:
                continue

            total_audio_sec += wav.shape[0] / float(sr)
            processed_clips += 1

            # Extract BOTH perspectives (ch0=User/ch1=Asst AND ch1=User/ch0=Asst) -> 2x data!
            for user_ch, asst_ch in ((0, 1), (1, 0)):
                feats = extractor.extract_causal_chunked(wav[:, user_ch], sr)
                wins = build_timeslice_windows_from_dialogue(
                    feats,
                    spans,
                    user_channel=user_ch,
                    assistant_channel=asst_ch,
                    encode_fn=tok.encode,
                    source_id=jf,
                    max_seq_len=max_seq_len,
                    rng=rng,
                )
                for w in wins:
                    buffer.append(
                        {
                            "token_ids": torch.from_numpy(w.token_ids),
                            "labels": torch.from_numpy(w.labels),
                            "audio_feats": torch.from_numpy(w.audio_feats),
                            "idle_mask": torch.from_numpy(w.idle_mask),
                            "source_id": w.source_id,
                            "perspective": w.perspective,
                        }
                    )
                    total_windows += 1
                    if len(buffer) >= shard_size:
                        _save_shard()

            if (clip_i + 1) % 10 == 0 or clip_i + 1 == len(json_files):
                elapsed = time.perf_counter() - t0
                print(
                    f"[prepare_smoothconv] {clip_i + 1}/{len(json_files)} clips | "
                    f"audio={total_audio_sec / 3600:.2f}h | windows={total_windows} | {elapsed:.1f}s",
                    flush=True,
                )

    _save_shard()
    summary = {
        "clips": processed_clips,
        "audio_hours": round(total_audio_sec / 3600.0, 3),
        "windows": total_windows,
        "shards": shard_idx,
        "encoder_dim": extractor.encoder_dim,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_path / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del extractor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SmoothConv 360ms shards for RWKV-7 L2")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--vocab", type=str, required=True)
    parser.add_argument("--max-clips", type=int, default=200)
    parser.add_argument("--max-seq-len", type=int, default=768)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    summary = prepare_smoothconv_shards(
        args.out_dir,
        args.vocab,
        max_clips=args.max_clips,
        max_seq_len=args.max_seq_len,
        device=args.device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
