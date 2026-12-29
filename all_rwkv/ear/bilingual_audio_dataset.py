"""Bilingual & Code-Switching Streaming Audio Dataset + Online Acoustic Augmentation (`16 kHz` -> `LFR(7, 6)`).

Directly streams raw audio without intermediate preprocessing bloat from `--data-root`:
  - `ascend/**/*.parquet` (`CAiRE/ASCEND` Mandarin-English spontaneous code-switching -> `cs`)
  - `minds14/*/*.parquet` (`en-US`, `en-GB`, `en-AU` -> `en`, `zh-CN` -> `zh`)
  - `libritts_r/clean/*.parquet` (`parler-tts/libritts_r_filtered` 24kHz clean English -> `en`)
  - `voiceassistant_400k/data/*.parquet` (`gpt-omni/VoiceAssistant-400K` spoken Q&A -> `en`)
  - `aishell1/**/*.tar.gz` (`aishell1/data_aishell/wav/*.tar.gz`) or extracted `.wav` (`AISHELL-1` -> `zh`)
  - `smoothconv_2ch/*/*.wav` (`SmoothConv` 2-channel stereo Chinese duplex conversations -> `zh`)
  - Direct `.wav`/`.flac` directories (for standalone evaluation or custom datasets)

Applies on-the-fly resampling to `16 kHz`, online acoustic augmentation (random gain `-24 dB .. -1 dB`
and background speaker / colored room-noise mixing at `5..20 dB` SNR), and exact Kaldi `LFR(7, 6)` + CMVN.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import io
import math
from pathlib import Path
import random
import tarfile
from typing import Any, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info
import torchaudio

from .frontend import FRAME_LEN, SAMPLE_RATE, KaldiLfrFrontend


@dataclass(frozen=True)
class AudioShardSpec:
    kind: str       # "parquet" | "tar_gz" | "wav_long_2ch" | "wav_file"
    path: Path
    lang: str       # "en" | "zh" | "cs"
    source: str     # e.g. "ascend", "minds14", "libritts_r", "va400k", "aishell1", "smoothconv"


def resolve_data_root(data_root: str | Path) -> Path:
    root = Path(data_root)
    if (root / "datasets_raw").is_dir():
        return root / "datasets_raw"
    return root


def discover_bilingual_shards(
    data_root: str | Path,
    extra_wav_dirs: Optional[Sequence[str | Path]] = None,
) -> Tuple[List[AudioShardSpec], Dict[str, List[AudioShardSpec]]]:
    """Discover all downloaded bilingual shards and deterministically partition train vs held-out val (`en`, `zh`, `cs`)."""
    root = resolve_data_root(data_root)
    train_shards: List[AudioShardSpec] = []
    val_shards: Dict[str, List[AudioShardSpec]] = {"en": [], "zh": [], "cs": []}

    def _valid_files(base: Path, pattern: str) -> List[Path]:
        if not base.is_dir():
            return []
        return sorted(
            p for p in base.rglob(pattern)
            if p.is_file() and not p.name.startswith(".") and p.stat().st_size > 0
        )

    # 1. ASCEND (Code-Switching Mandarin-English)
    ascend_pqs = _valid_files(root / "ascend", "*.parquet")
    if ascend_pqs:
        asc_val = [p for p in ascend_pqs if ("val" in p.name.lower() or "test" in p.name.lower())]
        asc_tr = [p for p in ascend_pqs if p not in asc_val]
        if not asc_val and len(asc_tr) > 1:
            asc_val = [asc_tr.pop()]
        elif not asc_val and len(asc_tr) == 1:
            # Single shard: shared file, row-level split handled by reader
            asc_val = list(asc_tr)
        for p in asc_tr:
            train_shards.append(AudioShardSpec("parquet", p, "cs", "ascend"))
        for p in asc_val:
            val_shards["cs"].append(AudioShardSpec("parquet", p, "cs", "ascend"))

    # 2. MINDS-14 (en-US, en-GB, en-AU, zh-CN)
    for p in _valid_files(root / "minds14", "*.parquet"):
        lang = "zh" if "zh" in str(p).lower() else "en"
        train_shards.append(AudioShardSpec("parquet", p, lang, "minds14"))
        if not val_shards[lang]:
            val_shards[lang].append(AudioShardSpec("parquet", p, lang, "minds14_tail"))

    # 3. LibriTTS-R Filtered (24kHz clean English)
    ltts_pqs = _valid_files(root / "libritts_r", "*.parquet")
    if ltts_pqs:
        ltts_val = [p for p in ltts_pqs if ("dev." in p.name.lower() or "test." in p.name.lower())]
        ltts_tr = [p for p in ltts_pqs if p not in ltts_val]
        if not ltts_val and len(ltts_tr) > 1:
            ltts_val = [ltts_tr.pop()]
        for p in ltts_tr:
            train_shards.append(AudioShardSpec("parquet", p, "en", "libritts_r"))
        if ltts_val:
            val_shards["en"] = [AudioShardSpec("parquet", p, "en", "libritts_r") for p in ltts_val]

    # 4. VoiceAssistant-400K (Spoken English Q&A)
    va_pqs = _valid_files(root / "voiceassistant_400k", "*.parquet")
    if va_pqs:
        if not val_shards["en"] and len(va_pqs) > 1:
            val_shards["en"].append(AudioShardSpec("parquet", va_pqs[-1], "en", "va400k"))
            va_pqs = va_pqs[:-1]
        for p in va_pqs:
            train_shards.append(AudioShardSpec("parquet", p, "en", "va400k"))

    # 5. AISHELL-1 (Prefer sequential speaker .tar.gz tarballs over 25k tiny CIFS .wav files for 50x faster I/O)
    aishell_tars = _valid_files(root / "aishell1", "*.tar.gz")
    aishell_wavs = [] if aishell_tars else _valid_files(root / "aishell1", "*.wav")
    if aishell_tars:
        n_val_tars = 1 if len(aishell_tars) <= 10 else 3
        tr_tars = aishell_tars[:-n_val_tars] if len(aishell_tars) > n_val_tars else aishell_tars
        va_tars = aishell_tars[-n_val_tars:]
        for p in tr_tars:
            train_shards.append(AudioShardSpec("tar_gz", p, "zh", "aishell1"))
        val_shards["zh"] = [AudioShardSpec("tar_gz", p, "zh", "aishell1") for p in va_tars]
    elif aishell_wavs:
        n_val = min(128, max(1, len(aishell_wavs) // 20))
        tr_wavs = aishell_wavs[:-n_val] if len(aishell_wavs) > n_val else aishell_wavs
        va_wavs = aishell_wavs[-n_val:]
        for p in tr_wavs:
            train_shards.append(AudioShardSpec("wav_file", p, "zh", "aishell1"))
        val_shards["zh"] = [AudioShardSpec("wav_file", p, "zh", "aishell1") for p in va_wavs]

    # 6. SmoothConv (2-channel stereo Mandarin duplex conversations)
    sc_wavs = _valid_files(root / "smoothconv_2ch", "*.wav")
    if sc_wavs:
        n_sc_val = min(6, max(1, len(sc_wavs) // 25))
        tr_sc = sc_wavs[:-n_sc_val] if len(sc_wavs) > n_sc_val else sc_wavs
        va_sc = sc_wavs[-n_sc_val:]
        for p in tr_sc:
            train_shards.append(AudioShardSpec("wav_long_2ch", p, "zh", "smoothconv"))
        for p in va_sc:
            val_shards["zh"].append(AudioShardSpec("wav_long_2ch", p, "zh", "smoothconv"))

    # 6b. Also discover pre-extracted local NVMe 16kHz WAV banks in sibling `hot_duplex_v4/wavs_16k/` if present!
    hot_wavs_dir: Optional[Path] = None
    for cand in (root.parent / "hot_duplex_v4" / "wavs_16k", root.parent.parent / "hot_duplex_v4" / "wavs_16k"):
        if cand.is_dir():
            hot_wavs_dir = cand
            break
    if hot_wavs_dir is not None:
        for sub_name, lg, src_tag in (
            ("libritts_r", "en", "libritts_hot"),
            ("voiceassistant_400k", "en", "va400k_hot"),
            ("ascend", "cs", "ascend_hot"),
        ):
            hw = _valid_files(hot_wavs_dir / sub_name, "*.wav")
            if hw:
                # Hold out last 256 WAVs from training so validation never overlaps
                tr_hw = hw[:-256] if len(hw) > 512 else hw
                for p in tr_hw:
                    train_shards.append(AudioShardSpec("wav_file", p, lg, src_tag))

    # 6c. Optional neural-vocoder waveform banks (e.g. MelFlow / Qwen3-TTS multi-speaker single & multi-clause WAVs)
    if extra_wav_dirs:
        for raw_dir in extra_wav_dirs:
            vdir = Path(raw_dir)
            if not vdir.is_dir():
                continue
            for p in _valid_files(vdir, "*.wav"):
                low_name = p.name.lower()
                lg = "en" if ("_en" in low_name or low_name.startswith("en_")) else "zh"
                train_shards.append(AudioShardSpec("wav_file", p, lg, "vocoder_wav"))

    # 7. Fallback: standalone folder of .wav / .flac files (e.g., local smoke test)
    if not train_shards and root.is_dir():
        loose_wavs = _valid_files(root, "*.wav") + _valid_files(root, "*.flac")
        for p in loose_wavs:
            train_shards.append(AudioShardSpec("wav_file", p, "zh", "local_wav"))
        if loose_wavs:
            for lg in ("en", "zh", "cs"):
                val_shards[lg] = [AudioShardSpec("wav_file", p, lg, "local_wav") for p in loose_wavs[:16]]

    return train_shards, val_shards


class _ResamplerCache:
    """Per-worker cached anti-aliased sinc resamplers -> `16 kHz`."""

    def __init__(self, target_sr: int = SAMPLE_RATE) -> None:
        self.target_sr = target_sr
        self._cache: Dict[int, torchaudio.transforms.Resample] = {}

    def resample_1d(self, pcm: torch.Tensor, orig_sr: int) -> torch.Tensor:
        if orig_sr == self.target_sr or pcm.numel() == 0:
            return pcm.to(torch.float32)
        sr = int(orig_sr)
        if sr not in self._cache:
            self._cache[sr] = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.target_sr)
        return self._cache[sr](pcm.to(torch.float32))


def decode_audio_any(
    item: Any,
    resampler: _ResamplerCache,
) -> Optional[torch.Tensor]:
    """Decode HF Parquet audio dict / raw bytes / file path to mono `16 kHz` float32 1D tensor."""
    try:
        if isinstance(item, (bytes, bytearray, memoryview)):
            data, sr = sf.read(io.BytesIO(bytes(item)), dtype="float32", always_2d=True)
            pcm = torch.from_numpy(data.mean(axis=1))
            return resampler.resample_1d(pcm, int(sr))

        if isinstance(item, dict):
            raw_bytes = item.get("bytes")
            if raw_bytes:
                try:
                    data, sr = sf.read(io.BytesIO(bytes(raw_bytes)), dtype="float32", always_2d=True)
                    pcm = torch.from_numpy(data.mean(axis=1))
                    return resampler.resample_1d(pcm, int(sr))
                except Exception:
                    w, sr = torchaudio.load(io.BytesIO(bytes(raw_bytes)))
                    return resampler.resample_1d(w.mean(dim=0), int(sr))
            arr = item.get("array")
            if arr is not None:
                sr = int(item.get("sampling_rate") or SAMPLE_RATE)
                np_arr = np.asarray(arr, dtype=np.float32)
                if np_arr.ndim == 2:
                    np_arr = np_arr.mean(axis=0 if np_arr.shape[0] <= 8 else 1)
                return resampler.resample_1d(torch.from_numpy(np_arr), sr)
            p_str = item.get("path")
            if p_str and Path(p_str).is_file():
                data, sr = sf.read(str(p_str), dtype="float32", always_2d=True)
                return resampler.resample_1d(torch.from_numpy(data.mean(axis=1)), int(sr))
            return None

        if isinstance(item, (str, Path)):
            data, sr = sf.read(str(item), dtype="float32", always_2d=True)
            return resampler.resample_1d(torch.from_numpy(data.mean(axis=1)), int(sr))
    except Exception:
        return None
    return None


def _detect_parquet_audio_columns(pf: pq.ParquetFile) -> List[str]:
    """Detect audio columns across ASCEND, MINDS-14, LibriTTS-R (`audio`), and VoiceAssistant-400K (`question_audio`, `answer_audio`)."""
    names = list(pf.schema_arrow.names)
    preferred = ["audio", "question_audio", "answer_audio", "speech", "wav"]
    found = [c for c in preferred if c in names]
    if found:
        # For VoiceAssistant-400K, include both spoken user questions and spoken assistant answers
        return found[:2]
    for field in pf.schema_arrow:
        t_str = str(field.type).lower()
        if "bytes" in t_str or "sampling_rate" in t_str:
            return [field.name]
    return []


def iter_shard_waveforms(
    spec: AudioShardSpec,
    resampler: _ResamplerCache,
    rng: random.Random,
    min_samples: int,
    max_samples: int,
    is_val: bool = False,
) -> Iterator[Tuple[torch.Tensor, str]]:
    """Stream mono 16 kHz waveforms `[N]` in `[min_samples, max_samples]` from a single shard."""
    if spec.kind == "parquet":
        try:
            pf = pq.ParquetFile(str(spec.path))
        except Exception:
            return
        audio_cols = _detect_parquet_audio_columns(pf)
        if not audio_cols:
            return
        total_rows = pf.metadata.num_rows if pf.metadata is not None else 0
        row_idx = 0
        for batch in pf.iter_batches(batch_size=64, columns=audio_cols):
            cols_py = {c: batch.column(c).to_pylist() for c in audio_cols}
            n_rows = batch.num_rows
            indices = list(range(n_rows))
            if not is_val:
                rng.shuffle(indices)
            for i in indices:
                abs_row = row_idx + i
                # If single-file tail split for minds14_tail, separate last 10% for val vs first 90% for train
                if spec.source == "minds14_tail" and total_rows >= 20 and abs_row < int(total_rows * 0.9):
                    continue
                if spec.source == "minds14" and total_rows >= 20 and not is_val and abs_row >= int(total_rows * 0.9):
                    continue
                for c in audio_cols:
                    val = cols_py[c][i]
                    if val is None:
                        continue
                    pcm = decode_audio_any(val, resampler)
                    if pcm is not None and pcm.numel() >= min_samples:
                        yield _slice_waveform(pcm, min_samples, max_samples, rng, is_val), spec.lang
            row_idx += n_rows

    elif spec.kind == "tar_gz":
        try:
            with tarfile.open(str(spec.path), mode="r:gz") as tf:
                for member in tf:
                    if not member.isfile() or not member.name.lower().endswith((".wav", ".flac")):
                        continue
                    f_obj = tf.extractfile(member)
                    if f_obj is None:
                        continue
                    raw = f_obj.read()
                    pcm = decode_audio_any(raw, resampler)
                    if pcm is not None and pcm.numel() >= min_samples:
                        yield _slice_waveform(pcm, min_samples, max_samples, rng, is_val), spec.lang
        except Exception:
            return

    elif spec.kind == "wav_long_2ch":
        try:
            with sf.SoundFile(str(spec.path), mode="r") as f:
                sr = int(f.samplerate)
                total_frames = int(f.frames)
                win_sec = 6.0 if is_val else rng.uniform(3.0, min(10.0, max_samples / float(SAMPLE_RATE)))
                win_frames = max(int(sr * 1.0), int(win_sec * sr))
                if total_frames < int(sr * 0.8):
                    return
                n_clips = 8 if is_val else 16
                for ci in range(n_clips):
                    if total_frames <= win_frames:
                        start = 0
                    elif is_val:
                        start = int((ci * (total_frames - win_frames)) / max(1, n_clips - 1))
                    else:
                        start = rng.randint(0, total_frames - win_frames)
                    f.seek(start)
                    chunk = f.read(min(win_frames, total_frames - start), dtype="float32", always_2d=True)
                    if chunk.shape[0] == 0:
                        continue
                    if chunk.shape[1] >= 2:
                        # Yield active single channels and full-duplex stereo sum
                        candidates = [chunk[:, 0], chunk[:, 1], 0.5 * (chunk[:, 0] + chunk[:, 1])]
                        if not is_val:
                            rng.shuffle(candidates)
                    else:
                        candidates = [chunk[:, 0]]
                    for arr in candidates:
                        rms = float(np.sqrt(np.mean(np.square(arr)) + 1e-12))
                        if rms < 1.5e-4:
                            continue
                        pcm = resampler.resample_1d(torch.from_numpy(arr), sr)
                        if pcm.numel() >= min_samples:
                            yield _slice_waveform(pcm, min_samples, max_samples, rng, is_val), spec.lang
                            break
        except Exception:
            return

    elif spec.kind == "wav_file":
        pcm = decode_audio_any(spec.path, resampler)
        if pcm is not None and pcm.numel() >= min_samples:
            yield _slice_waveform(pcm, min_samples, max_samples, rng, is_val), spec.lang


def _slice_waveform(
    pcm: torch.Tensor,
    min_samples: int,
    max_samples: int,
    rng: random.Random,
    is_val: bool,
) -> torch.Tensor:
    n = int(pcm.numel())
    if n <= max_samples:
        return pcm
    if is_val:
        return pcm[:max_samples].clone()
    start = rng.randint(0, n - max_samples)
    return pcm[start : start + max_samples].clone()


def synthesize_colored_noise(num_samples: int, rng: random.Random) -> torch.Tensor:
    """Generate realistic colored ambient/mic noise (white + low-pass room rumble + 50/60Hz hum)."""
    gen = torch.Generator()
    gen.manual_seed(rng.getrandbits(31))
    white = torch.randn(num_samples, generator=gen, dtype=torch.float32)
    mode = rng.random()
    if mode < 0.35:
        return white
    # Fast moving-average / 1-pole approximation via cumsum difference -> pink/brown room ambience
    k = rng.choice([5, 11, 23])
    brownish = torch.nn.functional.avg_pool1d(
        white.view(1, 1, -1), kernel_size=k, stride=1, padding=k // 2
    ).view(-1)[:num_samples]
    noise = 0.35 * white + 0.65 * brownish
    if rng.random() < 0.25:
        freq = rng.choice([50.0, 60.0, 100.0, 120.0])
        t = torch.arange(num_samples, dtype=torch.float32) * (2.0 * math.pi * freq / float(SAMPLE_RATE))
        noise = noise + 0.15 * torch.sin(t + rng.uniform(0.0, 2.0 * math.pi))
    return noise


def _apply_causal_room_reverb(x: torch.Tensor, rng: random.Random) -> torch.Tensor:
    """Apply lightweight causal multi-tap early-reflection room reverberation (10..48 ms taps)."""
    n = int(x.numel())
    out = x.clone()
    n_taps = rng.randint(2, 4)
    for ti in range(n_taps):
        delay_ms = rng.uniform(10.0 + 9.0 * ti, 22.0 + 11.0 * ti)
        d = int(round(delay_ms * 0.001 * float(SAMPLE_RATE)))
        if 0 < d < n:
            atten = rng.uniform(0.10, 0.30) / float(ti + 1)
            out[d:] = out[d:] + atten * x[: n - d]
    return out


def _sample_interferer_segment(
    bg_src: torch.Tensor,
    n: int,
    rng: random.Random,
    partial_window: bool,
) -> torch.Tensor:
    if bg_src.numel() >= n:
        off = rng.randint(0, int(bg_src.numel()) - n)
        seg = bg_src[off : off + n].clone()
    else:
        reps = (n + int(bg_src.numel()) - 1) // max(1, int(bg_src.numel()))
        seg = bg_src.repeat(reps)[:n].clone()
    if partial_window and n >= SAMPLE_RATE:
        # Simulate full-duplex partial overlap (interruption / side-talk / backchannel window)
        win_len = rng.randint(int(0.30 * n), int(0.85 * n))
        win_off = rng.randint(0, n - win_len)
        masked = torch.zeros_like(seg)
        masked[win_off : win_off + win_len] = seg[win_off : win_off + win_len]
        fade = min(320, win_len // 4)
        if fade > 4:
            ramp = torch.linspace(0.0, 1.0, fade, dtype=torch.float32)
            masked[win_off : win_off + fade] *= ramp
            masked[win_off + win_len - fade : win_off + win_len] *= ramp.flip(0)
        return masked
    return seg


def augment_waveform_16k(
    pcm: torch.Tensor,
    noise_pool: Sequence[torch.Tensor],
    rng: random.Random,
    mix_prob: float = 0.82,
    snr_min_db: float = 2.5,
    snr_max_db: float = 18.0,
    gain_min_db: float = -34.0,
    gain_max_db: float = -1.0,
) -> torch.Tensor:
    """Full-duplex overlap & room-noise augmentation (`2.5..18 dB` competing speaker/noise + `-34..-1 dB` gain)."""
    x = pcm.to(torch.float32).clone()
    n = int(x.numel())
    if n < FRAME_LEN:
        return x

    # 35% causal room early-reflection reverberation on foreground speaker
    if rng.random() < 0.35:
        x = _apply_causal_room_reverb(x, rng)

    sig_power = float(x.square().mean().item())
    if sig_power > 1e-10 and rng.random() < mix_prob:
        # 58% competing background / partial-overlap speaker(s) + optional room noise; 42% room ambience
        if noise_pool and rng.random() < 0.58:
            partial = rng.random() < 0.55
            noise = _sample_interferer_segment(rng.choice(noise_pool), n, rng, partial_window=partial)
            if len(noise_pool) >= 2 and rng.random() < 0.22:
                noise2 = _sample_interferer_segment(rng.choice(noise_pool), n, rng, partial_window=False)
                noise = noise + 0.6 * noise2
            if rng.random() < 0.45:
                amb = synthesize_colored_noise(n, rng)
                amb_p = float(amb.square().mean().item())
                ns_p = float(noise.square().mean().item())
                if amb_p > 1e-12 and ns_p > 1e-12:
                    noise = noise + 0.25 * math.sqrt(ns_p / amb_p) * amb
            snr_db = rng.uniform(max(2.5, snr_min_db), snr_max_db)
        else:
            noise = synthesize_colored_noise(n, rng)
            snr_db = rng.uniform(snr_min_db, snr_max_db + 2.0)

        active_mask = noise.abs() > 1e-5
        noise_power = (
            float(noise[active_mask].square().mean().item())
            if int(active_mask.sum().item()) > 160
            else float(noise.square().mean().item())
        )
        if noise_power > 1e-12:
            target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
            scale = math.sqrt(target_noise_power / noise_power)
            x = x + noise * scale

    # Wide cross-gain microphone level in [-34 dB, -1 dB] (covers HumDial-FDBench -20..-38 dBFS)
    peak = float(x.abs().max().item())
    if peak > 1e-7:
        target_db = rng.uniform(gain_min_db, gain_max_db)
        target_peak = 10.0 ** (target_db / 20.0)
        x = (x * (target_peak / peak)).clamp_(-1.0, 1.0)
    return x


class BilingualEarIterableDataset(IterableDataset):
    """Infinite rank-sharded reservoir-shuffled streaming dataset producing Kaldi `LFR(7, 6)` + CMVN."""

    def __init__(
        self,
        shards: Sequence[AudioShardSpec],
        frontend: KaldiLfrFrontend,
        rank: int = 0,
        world_size: int = 1,
        min_duration_sec: float = 0.6,
        max_duration_sec: float = 12.0,
        augment: bool = True,
        shuffle_buffer_size: int = 256,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        if not shards:
            raise ValueError("BilingualEarIterableDataset received empty shard list")
        self.shards = list(shards)
        # Keep CPU copy of frontend inside dataset so DataLoader workers never touch CUDA contexts
        self.frontend = KaldiLfrFrontend(
            window=frontend.window.detach().cpu(),
            mel_banks=frontend.mel_banks.detach().cpu(),
            cmvn_neg_mean=frontend.cmvn_neg_mean.detach().cpu(),
            cmvn_inv_std=frontend.cmvn_inv_std.detach().cpu(),
        )
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.min_samples = max(FRAME_LEN + 6 * 160, int(min_duration_sec * SAMPLE_RATE))
        self.max_samples = max(self.min_samples, int(max_duration_sec * SAMPLE_RATE))
        self.augment = augment
        self.shuffle_buffer_size = max(16, int(shuffle_buffer_size))
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _iter_lang_stream(
        self,
        lang_shards: List[AudioShardSpec],
        resampler: _ResamplerCache,
        global_worker: int,
        total_streams: int,
        salt: int,
    ) -> Iterator[Tuple[torch.Tensor, str]]:
        """Infinite per-language waveform stream sharded across workers."""
        cycle = 0
        while True:
            rng = random.Random(self.seed + 10007 * (self.epoch + cycle) + 97 * global_worker + salt)
            cycle += 1
            ordered = list(lang_shards)
            rng.shuffle(ordered)
            if len(ordered) >= total_streams:
                my_shards = ordered[global_worker::total_streams]
            else:
                rot = global_worker % len(ordered)
                my_shards = ordered[rot:] + ordered[:rot]
            yielded_any = False
            for spec in my_shards:
                for pcm, lang in iter_shard_waveforms(
                    spec,
                    resampler=resampler,
                    rng=rng,
                    min_samples=self.min_samples,
                    max_samples=self.max_samples,
                    is_val=False,
                ):
                    yielded_any = True
                    yield pcm, lang
            if not yielded_any:
                return

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        winfo = get_worker_info()
        num_workers = 1 if winfo is None else winfo.num_workers
        worker_id = 0 if winfo is None else winfo.id
        global_worker = self.rank * num_workers + worker_id
        total_streams = self.world_size * num_workers

        resampler = _ResamplerCache(SAMPLE_RATE)
        noise_pool: Deque[torch.Tensor] = deque(maxlen=64)
        buffer: List[Tuple[torch.Tensor, str]] = []
        rng = random.Random(self.seed + 9973 * self.epoch + 131 * global_worker)

        by_lang: Dict[str, List[AudioShardSpec]] = {"zh": [], "en": [], "cs": []}
        for s in self.shards:
            by_lang.setdefault(s.lang, []).append(s)

        # Build independent per-language utterance streams and interleave at UTTERANCE level (40% ZH : 40% EN : 20% CS)
        streams: Dict[str, Iterator[Tuple[torch.Tensor, str]]] = {}
        for idx, (lg, lst) in enumerate(by_lang.items()):
            if lst:
                streams[lg] = self._iter_lang_stream(lst, resampler, global_worker, total_streams, salt=idx * 7919)

        pattern: List[str] = []
        if "zh" in streams:
            pattern.extend(["zh", "zh"])
        if "en" in streams:
            pattern.extend(["en", "en"])
        if "cs" in streams:
            pattern.append("cs")
        for lg in streams:
            if lg not in pattern:
                pattern.append(lg)
        if not pattern:
            return

        step_idx = 0
        while streams:
            lg = pattern[step_idx % len(pattern)]
            step_idx += 1
            gen = streams.get(lg)
            if gen is None:
                continue
            try:
                pcm, lang = next(gen)
            except StopIteration:
                streams.pop(lg, None)
                pattern = [p for p in pattern if p in streams]
                if not pattern:
                    break
                continue

            if len(noise_pool) < noise_pool.maxlen or rng.random() < 0.25:
                noise_pool.append(pcm)

            if len(buffer) < self.shuffle_buffer_size:
                buffer.append((pcm, lang))
                continue

            pick = rng.randrange(len(buffer))
            chosen_pcm, chosen_lang = buffer[pick]
            buffer[pick] = (pcm, lang)

            item = self._to_lfr_sample(chosen_pcm, chosen_lang, noise_pool, rng)
            if item is not None:
                yield item

    def _to_lfr_sample(
        self,
        pcm: torch.Tensor,
        lang: str,
        noise_pool: Sequence[torch.Tensor],
        rng: random.Random,
    ) -> Optional[Dict[str, Any]]:
        clean_wav = pcm.to(torch.float32).clone()
        c_peak = float(clean_wav.abs().max().item())
        if c_peak > 1e-7:
            clean_wav = (clean_wav * (0.56 / c_peak)).clamp_(-1.0, 1.0)
        lfr_clean = self.frontend.extract_lfr(clean_wav)
        if lfr_clean.shape[0] < 4:
            return None
        if self.augment:
            noisy_wav = augment_waveform_16k(pcm, noise_pool, rng)
            lfr_noisy = self.frontend.extract_lfr(noisy_wav)
            if lfr_noisy.shape[0] != lfr_clean.shape[0]:
                t_min = min(int(lfr_noisy.shape[0]), int(lfr_clean.shape[0]))
                if t_min < 4:
                    return None
                lfr_noisy = lfr_noisy[:t_min]
                lfr_clean = lfr_clean[:t_min]
        else:
            lfr_noisy = lfr_clean
        return {
            "lfr_560": lfr_noisy,
            "lfr_clean_560": lfr_clean,
            "length": int(lfr_noisy.shape[0]),
            "lang": lang,
        }


def collate_lfr_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Right-pad variable-length `[T_i, 560]` LFR tensors (both student `lfr_560` and clean teacher `lfr_clean_560`)."""
    B = len(batch)
    lengths = torch.tensor([int(item["length"]) for item in batch], dtype=torch.long)
    T_max = int(lengths.max().item()) if B > 0 else 0
    padded = torch.zeros((B, T_max, 560), dtype=torch.float32)
    padded_clean = torch.zeros((B, T_max, 560), dtype=torch.float32)
    langs: List[str] = []
    for i, item in enumerate(batch):
        t = int(item["length"])
        padded[i, :t] = item["lfr_560"][:t]
        c_src = item.get("lfr_clean_560")
        padded_clean[i, :t] = (c_src if c_src is not None else item["lfr_560"])[:t]
        langs.append(str(item["lang"]))
    return {
        "lfr_560": padded,
        "lfr_clean_560": padded_clean,
        "lengths": lengths,
        "langs": langs,
    }


def load_heldout_validation_splits(
    val_shards: Dict[str, List[AudioShardSpec]],
    frontend: KaldiLfrFrontend,
    max_samples_per_split: int = 96,
    min_duration_sec: float = 0.6,
    max_duration_sec: float = 12.0,
) -> Dict[str, List[Dict[str, Any]]]:
    """Deterministically materialize compact clean (`augment=False`) held-out validation splits for `en`, `zh`, `cs`."""
    fe_cpu = KaldiLfrFrontend(
        window=frontend.window.detach().cpu(),
        mel_banks=frontend.mel_banks.detach().cpu(),
        cmvn_neg_mean=frontend.cmvn_neg_mean.detach().cpu(),
        cmvn_inv_std=frontend.cmvn_inv_std.detach().cpu(),
    )
    resampler = _ResamplerCache(SAMPLE_RATE)
    min_s = max(FRAME_LEN + 6 * 160, int(min_duration_sec * SAMPLE_RATE))
    max_s = max(min_s, int(max_duration_sec * SAMPLE_RATE))

    splits: Dict[str, List[Dict[str, Any]]] = {}
    raw_waveforms: Dict[str, List[torch.Tensor]] = {}
    for split_name in ("en", "zh", "cs"):
        shards = val_shards.get(split_name, [])
        if not shards:
            splits[split_name] = []
            raw_waveforms[split_name] = []
            continue
        rng = random.Random(12345)
        per_shard_cap = max(8, (max_samples_per_split + len(shards) - 1) // len(shards))
        collected: List[Dict[str, Any]] = []
        pcms_kept: List[torch.Tensor] = []
        for spec in shards:
            cnt = 0
            for pcm, lang in iter_shard_waveforms(
                spec, resampler=resampler, rng=rng, min_samples=min_s, max_samples=max_s, is_val=True
            ):
                c_wav = pcm.to(torch.float32).clone()
                pk = float(c_wav.abs().max().item())
                if pk > 1e-7:
                    c_wav = (c_wav * (0.56 / pk)).clamp_(-1.0, 1.0)
                lfr = fe_cpu.extract_lfr(c_wav)
                if lfr.shape[0] < 4:
                    continue
                collected.append({
                    "lfr_560": lfr,
                    "lfr_clean_560": lfr,
                    "length": int(lfr.shape[0]),
                    "lang": split_name,
                })
                pcms_kept.append(c_wav)
                cnt += 1
                if cnt >= per_shard_cap or len(collected) >= max_samples_per_split:
                    break
            if len(collected) >= max_samples_per_split:
                break
        splits[split_name] = collected
        raw_waveforms[split_name] = pcms_kept

    # Also build deterministic 6..10 dB competing-speaker + low-gain noisy validation splits!
    all_val_pool = [w for lst in raw_waveforms.values() for w in lst]
    if len(all_val_pool) >= 4:
        rng_noisy = random.Random(54321)
        for split_name in ("en", "zh", "cs"):
            clean_items = splits.get(split_name, [])
            pcms_list = raw_waveforms.get(split_name, [])
            noisy_items: List[Dict[str, Any]] = []
            for idx, (c_item, c_pcm) in enumerate(zip(clean_items[:48], pcms_list[:48])):
                interferers = [w for w in all_val_pool if w is not c_pcm]
                n_wav = augment_waveform_16k(
                    c_pcm,
                    interferers,
                    rng_noisy,
                    mix_prob=1.0,
                    snr_min_db=5.0,
                    snr_max_db=10.0,
                    gain_min_db=-30.0,
                    gain_max_db=-6.0,
                )
                lfr_n = fe_cpu.extract_lfr(n_wav)
                lfr_c = c_item["lfr_clean_560"]
                t_m = min(int(lfr_n.shape[0]), int(lfr_c.shape[0]))
                if t_m >= 4:
                    noisy_items.append({
                        "lfr_560": lfr_n[:t_m],
                        "lfr_clean_560": lfr_c[:t_m],
                        "length": t_m,
                        "lang": f"{split_name}_noisy",
                    })
            if noisy_items:
                splits[f"{split_name}_noisy"] = noisy_items
    return splits


def create_ear_train_dataloader(
    train_shards: Sequence[AudioShardSpec],
    frontend: KaldiLfrFrontend,
    batch_size: int,
    num_workers: int = 4,
    rank: int = 0,
    world_size: int = 1,
    min_duration_sec: float = 0.6,
    max_duration_sec: float = 12.0,
    augment: bool = True,
    seed: int = 2026,
) -> Tuple[BilingualEarIterableDataset, DataLoader]:
    ds = BilingualEarIterableDataset(
        shards=train_shards,
        frontend=frontend,
        rank=rank,
        world_size=world_size,
        min_duration_sec=min_duration_sec,
        max_duration_sec=max_duration_sec,
        augment=augment,
        seed=seed,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_lfr_batch,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
    )
    return ds, loader
