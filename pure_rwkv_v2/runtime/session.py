"""One session per conversation. Only the RWKV backbone step crosses into C++."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from pure_rwkv_v2.models.dual_delay_talker import DualDelayCodebookAligner
from train_py.models.rwkv7_fla import (
    CONTROL_TOKEN_START, TOKEN_AGENT_BOS, TOKEN_AGENT_EOS, TOKEN_DUPLEX_SIL, TOKEN_TOOL_PAD,
)


class Action(IntEnum):
    LISTEN = 0
    PREPARE = 1
    BACKCHANNEL = 2
    SPEAK = 3
    YIELD = 4
    TOOL = 5


@dataclass
class Frame:
    token: int
    action: Action
    hidden: torch.Tensor
    interrupted: bool
    codes: torch.Tensor | None = None


class LightningThinker:
    """The model holds weights. Each Python session owns its own opaque WKV state."""

    def __init__(self, directory: Path):
        from _rwkv_inference import Model

        self.model = Model(str(directory / "thinker.pth"))
        heads = torch.load(directory / "heads.pth", map_location="cuda", weights_only=True)
        self.alpha, self.beta, self.gamma = heads["duplex.fusion_scalars"].tolist()
        self.audio = {k.split(".")[-1]: v for k, v in heads.items() if k.startswith("duplex.audio_adapter.")}
        self.action = heads["action.weight"], heads["action.bias"]
        if self.action[0].shape != (len(Action), self.model.width):
            raise ValueError("Action head does not match the Lightning backbone")

    def forward(self, state, features: torch.Tensor, previous: int, tool: int):
        a = self.audio
        x = features.reshape(-1).float()
        y = F.linear(F.silu(F.linear(x, a["w1"], a["b1"])), a["w2"], a["b2"])
        fused = self.beta * self.model.embedding(previous).float()
        fused += self.alpha * torch.where(x.abs().amax() < 1e-6, 0.0, y)
        if tool != TOKEN_TOOL_PAD:
            fused += self.gamma * self.model.embedding(tool).float()
        logits, hidden = self.model.step(state, fused.half())
        action = Action(F.linear(hidden.float(), *self.action).argmax().item())
        return int(logits.argmax()), hidden, action


class DuplexSession:
    """Serial Python scheduler. Feed one feature frame every 80 ms, including during speech."""

    def __init__(self, thinker, talker=None):
        self.thinker = thinker
        self.talker = talker
        self.reset()

    def reset(self):
        self.state = self.thinker.model.create_state()
        self.previous = TOKEN_DUPLEX_SIL
        self.speaking = False
        self._stop_audio()

    def _stop_audio(self):
        self.tail = 0
        if self.talker is not None:
            self.talker.reset()
            self.aligner = DualDelayCodebookAligner(
                self.talker.cfg.acoustic_delay_frames, self.talker.cfg.semantic_lead_frames
            )

    @torch.inference_mode()
    def tick(self, features: torch.Tensor, *, tool=TOKEN_TOOL_PAD, interrupt=False) -> Frame:
        # Clock A always sees the microphone, even on the frame that cancels playback.
        token, hidden, action = self.thinker.forward(self.state, features, self.previous, tool)
        interrupted = interrupt or action == Action.YIELD
        if interrupted:
            token = TOKEN_AGENT_EOS if self.speaking else TOKEN_DUPLEX_SIL
            self.speaking = False
            self._stop_audio()
        elif token == TOKEN_AGENT_EOS:
            if self.speaking and self.talker is not None:
                self.tail = self.aligner.num_tail_flush_steps
            self.speaking = False
        elif token == TOKEN_AGENT_BOS or action in (Action.SPEAK, Action.BACKCHANNEL):
            self.speaking = True
            self.tail = 0
        elif not self.speaking:
            token = TOKEN_DUPLEX_SIL

        self.previous = token
        frame = Frame(token, action, hidden, interrupted)
        if self.talker is not None and (self.speaking or self.tail):
            frame.codes = self.aligner.push(self.talker.step(token, hidden))
            if self.tail:
                self.tail -= 1
                if not self.tail:
                    self._stop_audio()
        return frame

    @torch.inference_mode()
    def burst(self, seeds: list[int], limit: int, abort: Callable[[], bool]) -> list[int]:
        """Clock B operates on a private state. Abort at the next audio deadline."""
        if not seeds or limit < 1:
            raise ValueError("Clock B needs seed tokens and a positive token budget")
        model = self.thinker.model
        draft = model.clone_state(self.state)
        tokens = []
        # The last sampled token is the next input, not yet in the recurrent state.
        inputs = [self.previous, *seeds]
        for i in range(len(inputs) + limit - 1):
            if abort():
                return []
            current = inputs[i] if i < len(inputs) else tokens[-1]
            logits, _ = model.step(draft, model.embedding(current))
            if i < len(inputs) - 1:
                continue
            logits[CONTROL_TOKEN_START:] = -torch.inf
            token = int(logits.argmax())
            tokens.append(token)
            if token == 0:
                break
        if abort():
            return []
        self.state, self.previous = draft, tokens[-1]
        return tokens
