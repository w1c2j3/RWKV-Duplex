"""Python streaming adapters. The caller supplies the trained Ear and matching codec."""
from __future__ import annotations

import numpy as np
import torch

from pure_rwkv_v2.models.dual_delay_talker import DualDelayTalkerConfig, RWKV7DepthHead
from train_py.models.rwkv7_fla import TOKEN_DUPLEX_SIL


class LightningTalker:
    """RWKV backbone in Lightning, acoustic conditioning and depth sampling in Python."""

    def __init__(self, model, cfg: DualDelayTalkerConfig, projection, acoustic_emb, depth: RWKV7DepthHead):
        self.model, self.cfg = model, cfg
        self.proj = projection.eval()
        self.emb = acoustic_emb
        self.depth = depth.eval()
        if self.emb.shape != (cfg.num_codebooks, cfg.codebook_size, model.width):
            raise ValueError("Invalid acoustic embedding dimensions")
        self.rows = torch.arange(cfg.num_codebooks, device=self.emb.device)
        self.reset()

    def reset(self):
        self.state = self.model.create_state()
        self.prev = torch.zeros_like(self.rows)

    @torch.inference_mode()
    def step(self, token, hidden):
        fused = self.cfg.text_scale * self.model.embedding(token).float()
        fused += self.cfg.acoustic_scale * self.emb[self.rows, self.prev].float().sum(0)
        fused += self.proj(hidden.to(self.proj.weight.dtype)).float()
        _, h = self.model.step(self.state, fused.half())
        codes = self.depth.sample_frame(h[None].to(self.depth.in_proj.weight.dtype))
        self.prev = codes[0]
        return codes


class AudioEngine:
    """Implements the same step_frame_80ms interface as the v3 WebSocket server."""

    def __init__(self, session, encoder, decoder, decode_token):
        self.session = session
        self.encoder, self.decoder = encoder, decoder
        self.decode_token = decode_token

    def reset(self):
        self.session.reset()
        self.encoder.reset()
        self.decoder.reset()

    @torch.inference_mode()
    def step_frame_80ms(self, pcm):
        if pcm.shape != (1280,):
            raise ValueError("Expected 80 ms of mono 16 kHz audio")
        frame = self.session.tick(self.encoder.step(pcm))
        if frame.interrupted:
            self.decoder.reset()
        out = np.zeros(1920, dtype=np.float32)
        if frame.codes is not None:
            out = np.asarray(self.decoder.step(frame.codes), dtype=np.float32)
            if out.shape != (1920,):
                raise ValueError("Expected 80 ms of mono 24 kHz audio")
        text = self.decode_token(frame.token) if 0 < frame.token < TOKEN_DUPLEX_SIL else ""
        return {"text": text, "action": frame.action.name, "fade_out": frame.interrupted,
                "is_silent": frame.codes is None}, out

    def close(self):
        for component in (self.encoder, self.decoder):
            if hasattr(component, "close"):
                component.close()


class StreamingEar:
    """Causal 16 kHz PCM to Ear features. Supply the log-mel transform used for training."""

    def __init__(self, ear, log_mel, window_samples=400):
        self.ear = ear.eval()
        self.log_mel = log_mel
        self.device = next(ear.parameters()).device
        if window_samples < 160:
            raise ValueError("The analysis window must cover a 10 ms hop")
        self.overlap = window_samples - 160
        self.reset()

    def reset(self):
        self.history = torch.zeros(self.overlap, device=self.device)
        self.state = None

    @torch.inference_mode()
    def step(self, pcm):
        audio = torch.cat((self.history, torch.tensor(pcm, device=self.device, dtype=torch.float32)))
        mel = self.log_mel(audio)
        if mel.shape != (8, self.ear.cfg.n_mels):
            raise ValueError("Expected eight causal mel frames per 80 ms input")
        self.history = audio[1280:].clone()
        features, self.state, _ = self.ear(mel[None], state=self.state, force_recurrent_ref=True)
        return features[0, 0]
