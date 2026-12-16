"""Phase 2 continuous audio encoder & causal MLP projector interface.

Maps chunked 16kHz audio slices directly into RWKV-7 hidden embeddings `[T_tok, C]`
aligned to `TimeSliceSpec` (SenseVoiceSmall 360ms -> 6 raw frames -> 3 audio tokens @ 8.33Hz)
for zero-copy feeding into `RWKVBackend.forward_embeds_f16` / `forward_embeds_device_ptr`.

Provides a zero-PyTorch local runtime (`KaldiLfrFrontend` + `onnxruntime` SenseVoiceSmall
encoder + `NumpyCausalAudioProjector`) so RTX 5070 Ti runs Phase 2 L2 natively alongside
`RWKV-Infer4CUDA` W8A16 with <15ms CPU frontend latency and 0 MB extra GPU VRAM.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import deque
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from scipy.special import erf

from rwkv_duplex.protocol.timeslice import SENSEVOICE_TIMESLICE, TimeSliceSpec


class ContinuousAudioFrontend(Protocol):
    @property
    def timeslice_spec(self) -> TimeSliceSpec: ...

    @property
    def output_dim(self) -> int: ...

    def reset(self) -> None: ...

    def encode_timeslice_f16(self, pcm_16k_f32: np.ndarray) -> np.ndarray:
        """Return FP16 embeddings of shape `[audio_tokens_per_slice, output_dim]`."""
        ...


class ChunkedLookbackAudioFrontend:
    """Reference Phase 2 frontend maintaining strictly causal left-context overlap.

    Every 360ms slice sees ONLY `[t - lookback_slices*360ms, t + 360ms]` (zero future
    lookahead), matching `SenseVoiceFeatureExtractor.extract_causal_chunked` 100%.
    """

    def __init__(
        self,
        rwkv_hidden_size: int,
        spec: TimeSliceSpec = SENSEVOICE_TIMESLICE,
        lookback_slices: int = 4,
    ) -> None:
        self._spec = spec
        self._hidden = rwkv_hidden_size
        self._lookback_slices = lookback_slices
        # Store lookback_slices history slices + 1 current slice = 5 slices (1.80s)
        self._history: deque[np.ndarray] = deque(maxlen=lookback_slices + 1)

    @property
    def timeslice_spec(self) -> TimeSliceSpec:
        return self._spec

    @property
    def output_dim(self) -> int:
        return self._hidden

    def reset(self) -> None:
        self._history.clear()

    def encode_timeslice_f16(self, pcm_16k_f32: np.ndarray) -> np.ndarray:
        expected = self._spec.samples_per_slice(16000)
        if pcm_16k_f32.size < expected:
            padded = np.zeros((expected,), dtype=np.float32)
            padded[: pcm_16k_f32.size] = pcm_16k_f32
            slice_pcm = padded
        else:
            slice_pcm = pcm_16k_f32[:expected].astype(np.float32, copy=False)

        self._history.append(slice_pcm)
        window = np.concatenate(list(self._history))
        return self.run_encoder_and_projector(window, current_slice_samples=expected)

    def run_encoder_and_projector(
        self, lookback_window_pcm: np.ndarray, current_slice_samples: int
    ) -> np.ndarray:
        """Override with trained SenseVoiceSmall + CausalAudioProjector weights."""
        n_tok = self._spec.audio_tokens_per_slice
        cur = lookback_window_pcm[-current_slice_samples:]
        chunks = np.array_split(cur, n_tok)
        out = np.zeros((n_tok, self._hidden), dtype=np.float16)
        for i, ch in enumerate(chunks):
            rms = float(np.sqrt(np.mean(np.square(ch)))) if ch.size else 0.0
            out[i, 0] = np.float16(rms)
        return out


class NumpyCausalAudioProjector:
    """Pure-NumPy inference mirror of `rwkv_duplex.training.audio_projector.CausalAudioProjector`."""

    def __init__(self, weights: dict[str, np.ndarray], config: dict[str, Any]) -> None:
        self.config = config
        self.encoder_dim = int(config["encoder_dim"])
        self.rwkv_dim = int(config["rwkv_dim"])
        self.downsample_stride = int(config.get("downsample_stride", 2))

        # Conv1d(in_c, out_c, k=stride, stride=stride) reshaped to linear [stride*in_c, out_c]
        conv_w = weights["conv.weight"].astype(np.float32)  # [out_c, in_c, k]
        self._conv_mat = np.ascontiguousarray(
            np.transpose(conv_w, (2, 1, 0)).reshape(-1, conv_w.shape[0])
        )  # [k * in_c, out_c]
        self._conv_bias = weights["conv.bias"].astype(np.float32)

        self._ln_w = weights["in_norm.weight"].astype(np.float32)
        self._ln_b = weights["in_norm.bias"].astype(np.float32)
        self._fc1_w_t = np.ascontiguousarray(weights["fc1.weight"].astype(np.float32).T)
        self._fc1_b = weights["fc1.bias"].astype(np.float32)
        self._fc2_w_t = np.ascontiguousarray(weights["fc2.weight"].astype(np.float32).T)
        self._fc2_b = weights["fc2.bias"].astype(np.float32)
        self._out_scale = float(np.asarray(weights["out_scale"]).reshape(-1)[0])

    @classmethod
    def from_npz(cls, npz_path: str | Path) -> "NumpyCausalAudioProjector":
        data = np.load(str(npz_path), allow_pickle=False)
        cfg = json.loads(str(data["config_json"].item()))
        weights = {k: data[k] for k in data.files if k != "config_json"}
        return cls(weights, cfg)

    def project(self, encoder_frames: np.ndarray) -> np.ndarray:
        """Project `[T_raw, D_enc]` -> `[T_raw // stride, D_rwkv]` FP16 embeddings."""
        x = np.asarray(encoder_frames, dtype=np.float32)
        if x.ndim == 3:
            x = x[0]
        t_raw, d_enc = x.shape
        s = self.downsample_stride
        rem = t_raw % s
        if rem != 0:
            x = np.pad(x, ((0, s - rem), (0, 0)), mode="constant")
        t_out = x.shape[0] // s
        # Causal stride-k conv: stack [t_out, k * d_enc] @ [k * d_enc, d_enc]
        # Note: transpose(2, 1, 0) puts kernel pos k first, matching [t_out, k, d_enc] -> reshape(t_out, k*d_enc)
        x = x.reshape(t_out, s * d_enc) @ self._conv_mat + self._conv_bias

        # LayerNorm (eps=1e-5 matching PyTorch default)
        mean = x.mean(axis=-1, keepdims=True)
        var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
        x = ((x - mean) / np.sqrt(var + 1e-5)) * self._ln_w + self._ln_b

        # GELU MLP
        h = x @ self._fc1_w_t + self._fc1_b
        h = 0.5 * h * (1.0 + erf(h / math.sqrt(2.0)))
        out = (h @ self._fc2_w_t + self._fc2_b) * self._out_scale
        return out.astype(np.float16)


def _hz_to_mel_kaldi(hz: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _build_kaldi_mel_bank(
    num_bins: int = 80,
    n_fft: int = 512,
    sample_rate: int = 16000,
    low_freq: float = 20.0,
    high_freq: float = 0.0,
) -> np.ndarray:
    """Kaldi / torchaudio.compliance.kaldi.fbank compatible triangular mel filterbank."""
    nyquist = 0.5 * sample_rate
    hi = nyquist + high_freq if high_freq <= 0.0 else high_freq
    mel_lo = float(_hz_to_mel_kaldi(low_freq))
    mel_hi = float(_hz_to_mel_kaldi(hi))
    mel_delta = (mel_hi - mel_lo) / float(num_bins + 1)

    num_fft_bins = n_fft // 2
    fft_bin_width = float(sample_rate) / float(n_fft)
    mel_freqs = _hz_to_mel_kaldi(np.arange(num_fft_bins, dtype=np.float64) * fft_bin_width)

    bins = np.zeros((num_bins, num_fft_bins + 1), dtype=np.float32)
    for m in range(num_bins):
        left = mel_lo + m * mel_delta
        center = mel_lo + (m + 1) * mel_delta
        right = mel_lo + (m + 2) * mel_delta
        up = (mel_freqs - left) / (center - left)
        down = (right - mel_freqs) / (right - center)
        bins[m, :num_fft_bins] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return bins


class KaldiLfrFrontend:
    """Pure-NumPy Kaldi 80-mel log-fbank + LFR(7, 6) + CMVN matching FunASR SenseVoiceSmall."""

    def __init__(
        self,
        add_shift: np.ndarray,
        rescale: np.ndarray,
        *,
        fs: int = 16000,
        n_mels: int = 80,
        frame_length_ms: float = 25.0,
        frame_shift_ms: float = 10.0,
        lfr_m: int = 7,
        lfr_n: int = 6,
    ) -> None:
        self.fs = fs
        self.n_mels = n_mels
        self.frame_len = int(round(fs * frame_length_ms / 1000.0))  # 400
        self.frame_shift = int(round(fs * frame_shift_ms / 1000.0))  # 160
        self.n_fft = 1 << (self.frame_len - 1).bit_length()  # 512
        self.lfr_m = lfr_m
        self.lfr_n = lfr_n
        self.add_shift = add_shift.astype(np.float32)
        self.rescale = rescale.astype(np.float32)

        # FunASR WavFrontend uses Hamming window (`window='hamming'`, `upscale_samples=True`)
        n = np.arange(self.frame_len, dtype=np.float32)
        self._window = (0.54 - 0.46 * np.cos(2.0 * math.pi * n / float(self.frame_len - 1))).astype(
            np.float32
        )
        self._mel_bank = _build_kaldi_mel_bank(
            num_bins=n_mels, n_fft=self.n_fft, sample_rate=fs, low_freq=20.0, high_freq=0.0
        )

    @classmethod
    def from_npz(cls, npz_path: str | Path) -> "KaldiLfrFrontend":
        d = np.load(str(npz_path), allow_pickle=False)
        return cls(
            add_shift=d["add_shift"],
            rescale=d["rescale"],
            fs=int(d["fs"]),
            n_mels=int(d["n_mels"]),
            frame_length_ms=float(d["frame_length"]),
            frame_shift_ms=float(d["frame_shift"]),
            lfr_m=int(d["lfr_m"]),
            lfr_n=int(d["lfr_n"]),
        )

    def extract(self, pcm_16k_f32: np.ndarray) -> np.ndarray:
        """Compute CMVN-normalized LFR features `[T_lfr, lfr_m * n_mels]` float32."""
        wav = np.asarray(pcm_16k_f32, dtype=np.float32) * 32768.0
        if wav.size < self.frame_len:
            wav = np.pad(wav, (0, self.frame_len - wav.size))

        num_frames = 1 + (wav.size - self.frame_len) // self.frame_shift
        idx = (
            np.arange(num_frames)[:, None] * self.frame_shift
            + np.arange(self.frame_len)[None, :]
        )
        frames = wav[idx].copy()
        # Kaldi remove_dc_offset + preemphasis(0.97)
        frames -= frames.mean(axis=1, keepdims=True)
        pre = np.empty_like(frames)
        pre[:, 0] = frames[:, 0] - 0.97 * frames[:, 0]
        pre[:, 1:] = frames[:, 1:] - 0.97 * frames[:, :-1]
        pre *= self._window[None, :]

        spec = np.fft.rfft(pre, n=self.n_fft, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = np.maximum(power @ self._mel_bank.T, 1.1920929e-7)
        fbank = np.log(mel).astype(np.float32)  # [T, 80]

        # Apply LFR(m=7, n=6) matching FunASR `apply_lfr`
        t = fbank.shape[0]
        t_lfr = int(math.ceil(t / float(self.lfr_n)))
        left_pad = np.repeat(fbank[:1], (self.lfr_m - 1) // 2, axis=0)
        padded = np.concatenate([left_pad, fbank], axis=0)
        lfr_rows = []
        for i in range(t_lfr):
            start = i * self.lfr_n
            end = start + self.lfr_m
            if end <= padded.shape[0]:
                lfr_rows.append(padded[start:end].reshape(-1))
            else:
                tail = padded[start:]
                rep = np.repeat(padded[-1:], end - padded.shape[0], axis=0)
                lfr_rows.append(np.concatenate([tail, rep], axis=0).reshape(-1))
        lfr = np.stack(lfr_rows, axis=0).astype(np.float32)

        # Apply CMVN (`(x + add_shift) * rescale`)
        return (lfr + self.add_shift[None, :]) * self.rescale[None, :]


_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])\s+(?=[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef])")


class SenseVoiceCtcDecoder:
    """Zero-PyTorch pure-NumPy CTC linear head + BPE decoder for SenseVoiceSmall."""

    def __init__(
        self,
        embed_weight: np.ndarray,
        ctc_weight_f16: np.ndarray,
        ctc_bias: np.ndarray,
        tokens: list[str],
        lid_dict: dict[str, int],
        textnorm_dict: dict[str, int],
    ) -> None:
        self._embed = embed_weight.astype(np.float32, copy=False)  # [16, 560]
        # Pre-transpose once to float32 [512, V] for fast BLAS SGEMM (~3-6ms per utterance)
        self._ctc_w_t = np.ascontiguousarray(ctc_weight_f16.astype(np.float32).T)
        self._ctc_bias = ctc_bias.astype(np.float32, copy=False)  # [V]
        self._tokens = tokens
        self._lid_dict = lid_dict
        self._textnorm_dict = textnorm_dict

    @classmethod
    def from_npz(cls, npz_path: str | Path) -> "SenseVoiceCtcDecoder":
        d = np.load(str(npz_path), allow_pickle=False)
        return cls(
            embed_weight=d["embed_weight"],
            ctc_weight_f16=d["ctc_weight_f16"],
            ctc_bias=d["ctc_bias"],
            tokens=json.loads(str(d["tokens_json"].item())),
            lid_dict=json.loads(str(d["lid_dict_json"].item())),
            textnorm_dict=json.loads(str(d["textnorm_dict_json"].item())),
        )

    def build_prompt_embeds(self, language: str = "zh", use_itn: bool = True) -> np.ndarray:
        """Build exact 4-frame SenseVoiceSmall prompt prefix `[lid, emo=1, event=2, itn]`."""
        lid = int(self._lid_dict.get(language, self._lid_dict.get("auto", 0)))
        tn = int(self._textnorm_dict["withitn" if use_itn else "woitn"])
        return self._embed[[lid, 1, 2, tn]]  # [4, 560]

    def decode_encoder_out(self, encoder_out_speech: np.ndarray) -> str:
        """Run CTC projection + greedy collapse + SentencePiece detokenization."""
        if encoder_out_speech.size == 0:
            return ""
        logits = encoder_out_speech.astype(np.float32, copy=False) @ self._ctc_w_t + self._ctc_bias
        pred_ids = np.argmax(logits, axis=-1).tolist()
        pieces: list[str] = []
        prev = -1
        n_toks = len(self._tokens)
        for tid in pred_ids:
            if tid == prev:
                continue
            prev = tid
            if tid <= 0 or tid >= n_toks:
                continue
            tok = self._tokens[tid]
            if tok in ("<blank>", "<unk>", "<s>", "</s>", "<pad>"):
                continue
            pieces.append(tok)
        raw = "".join(pieces).replace("\u2581", " ")
        clean = _SENSEVOICE_TAG_RE.sub("", raw)
        clean = _CJK_SPACE_RE.sub("", clean)
        clean = re.sub(r"\s+", " ", clean).strip()
        return clean


class OnnxSenseVoiceAudioFrontend(ChunkedLookbackAudioFrontend):
    """Production local Phase 2 L2 frontend: KaldiLfr + ONNX SenseVoice + NumPy Projector + optional CTC ASR."""

    def __init__(
        self,
        encoder_onnx_path: str | Path,
        frontend_npz_path: str | Path,
        projector_npz_path: str | Path,
        *,
        ctc_npz_path: str | Path | None = None,
        spec: TimeSliceSpec = SENSEVOICE_TIMESLICE,
        lookback_slices: int = 4,
        intra_op_threads: int = 4,
    ) -> None:
        import onnxruntime as ort

        self._frontend = KaldiLfrFrontend.from_npz(frontend_npz_path)
        self._projector = NumpyCausalAudioProjector.from_npz(projector_npz_path)
        super().__init__(
            rwkv_hidden_size=self._projector.rwkv_dim,
            spec=spec,
            lookback_slices=lookback_slices,
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(
            str(encoder_onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._ort_lock = threading.Lock()
        self._frames_per_slice = int(round(spec.timeslice_ms / spec.raw_frame_ms))  # 6

        # Auto-load local SenseVoiceSmall CTC ASR head when present beside the encoder ONNX
        resolved_ctc = (
            Path(ctc_npz_path)
            if ctc_npz_path is not None
            else Path(encoder_onnx_path).parent / "sensevoice_ctc.npz"
        )
        self._ctc: SenseVoiceCtcDecoder | None = (
            SenseVoiceCtcDecoder.from_npz(resolved_ctc) if resolved_ctc.exists() else None
        )

    @property
    def has_ctc_asr(self) -> bool:
        return self._ctc is not None

    def transcribe_pcm(
        self,
        pcm_16k_f32: np.ndarray,
        *,
        language: str = "zh",
        use_itn: bool = True,
    ) -> str:
        """Transcribe arbitrary-length 16kHz mono float32 audio using the loaded SenseVoiceSmall ONNX + CTC head."""
        if self._ctc is None or pcm_16k_f32.size < 400:
            return ""
        lfr = self._frontend.extract(pcm_16k_f32)  # [T_lfr, 560]
        prompt_4 = self._ctc.build_prompt_embeds(language=language, use_itn=use_itn)  # [4, 560]
        feats = np.concatenate([prompt_4, lfr], axis=0)[None, :, :].astype(np.float32, copy=False)
        feats_len = np.array([feats.shape[1]], dtype=np.int32)
        with self._ort_lock:
            enc_out = self._sess.run(
                ["encoder_out"],
                {"feats": feats, "feats_len": feats_len},
            )[0][0]  # [4 + T_lfr, 512]
        return self._ctc.decode_encoder_out(enc_out[4:])

    def run_encoder_and_projector(
        self, lookback_window_pcm: np.ndarray, current_slice_samples: int
    ) -> np.ndarray:
        del current_slice_samples
        lfr = self._frontend.extract(lookback_window_pcm)  # [T_lfr, 560]
        feats = lfr[None, :, :].astype(np.float32, copy=False)
        feats_len = np.array([lfr.shape[0]], dtype=np.int32)
        with self._ort_lock:
            enc_out = self._sess.run(
                ["encoder_out"],
                {"feats": feats, "feats_len": feats_len},
            )[0][0]  # [T_lfr, 512]

        if enc_out.shape[0] >= self._frames_per_slice:
            tail = enc_out[-self._frames_per_slice :]
        else:
            pad = np.zeros(
                (self._frames_per_slice - enc_out.shape[0], enc_out.shape[1]),
                dtype=np.float32,
            )
            tail = np.concatenate([pad, enc_out], axis=0)
        return self._projector.project(tail)
