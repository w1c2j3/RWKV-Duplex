#!/usr/bin/env python3
"""Phase 1 Regression & Usability Verification Suite.

Covers every P0/P1 fix from Phase 1:
  1. Pure WebSocket ASGI handshake + RDX1 binary protocol + subprocess cleanup
  2. Pure self_check missing-asset failure (no false-positive PASSED)
  3. v3 remote backend dispatch, reset session header sync, receive queue, error surfacing, top-p boundary
  4. Stage 2 always-silence counterexample (morphed & unmorphed), 1-to-1 ±2-frame matching, promotion gate
"""
from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "pure_rwkv_v2")):
    if p not in sys.path:
        sys.path.insert(0, p)


RDX1_STUB_SCRIPT = r"""
import struct, sys

def read_exact(n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sys.stdin.buffer.read(n - len(buf))
        if not chunk:
            raise EOFError()
        buf.extend(chunk)
    return bytes(buf)

# 20-byte RDX1 handshake: magic, in_sr=16000, out_sr=24000, in_f=1280, out_f=1920
sys.stdout.buffer.write(struct.pack("<4siiii", b"RDX1", 16000, 24000, 1280, 1920))
sys.stdout.buffer.flush()
sys.stderr.write("[stub] RDX1 ready\n")
sys.stderr.flush()

step_idx = 0
while True:
    try:
        cmd_b = read_exact(1)
    except EOFError:
        break
    cmd = cmd_b[0]
    if cmd == 0:
        break
    elif cmd == 2:
        step_idx = 0
        sys.stdout.buffer.write(b"\x02")
        sys.stdout.buffer.flush()
    elif cmd == 1:
        _pcm = read_exact(1280 * 4)
        if step_idx == 0:
            is_sil, fade, tok, text = 1, 0, 65530, ""
            pcm_val = 0.0
        elif step_idx == 1:
            is_sil, fade, tok, text = 0, 0, 1234, "你好世界"
            pcm_val = 0.25
        else:
            is_sil, fade, tok, text = 0, 1, 65532, ""
            pcm_val = 0.05
        tb = text.encode("utf-8")
        hdr = struct.pack("<BBBBiifI", 1, is_sil, fade, 0, tok, 65533, 1.5, len(tb))
        out_pcm = struct.pack("<1920f", *([pcm_val] * 1920))
        sys.stdout.buffer.write(hdr + tb + out_pcm)
        sys.stdout.buffer.flush()
        step_idx += 1
    else:
        break
"""


def test_pure_websocket_and_rdx1_protocol() -> None:
    from fastapi.testclient import TestClient
    from pure_rwkv_v2.runtime.web_app import create_live_web_app

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(RDX1_STUB_SCRIPT)
        stub_path = Path(tf.name)

    try:
        app = create_live_web_app(
            lambda: [sys.executable, "-u", str(stub_path)],
            backend_label="Stub RDX1",
            startup_timeout=10.0,
            step_timeout=5.0,
        )
        client = TestClient(app)
        with client.websocket_connect("/ws/pure_duplex") as ws:
            ready = json.loads(ws.receive_text())
            assert ready["type"] == "ready", f"Expected ready, got {ready}"
            assert ready["protocol"] == "RDX1"
            assert ready["in_frame_samples"] == 1280
            assert ready["out_frame_samples"] == 1920

            zero_frame = np.zeros(1280, dtype=np.float32).tobytes()

            # Step 0: silent frame (with control token <|duplex_sil|>)
            ws.send_bytes(zero_frame)
            m0 = json.loads(ws.receive_text())
            p0 = ws.receive_bytes()
            assert m0["type"] == "meta" and m0["is_silent"] is True and m0["text"] == ""
            assert len(p0) == 1920 * 4

            # Step 1: non-silent Chinese UTF-8 frame
            ws.send_bytes(zero_frame)
            m1 = json.loads(ws.receive_text())
            p1 = ws.receive_bytes()
            assert m1["is_silent"] is False and m1["text"] == "你好世界", f"Bad m1: {m1}"
            arr1 = np.frombuffer(p1, dtype=np.float32)
            assert arr1.shape == (1920,) and abs(float(arr1[0]) - 0.25) < 1e-5

            # Step 2: fade-out frame
            ws.send_bytes(zero_frame)
            m2 = json.loads(ws.receive_text())
            p2 = ws.receive_bytes()
            assert m2["fade_out"] is True and len(p2) == 1920 * 4

            # Reset command
            ws.send_text(json.dumps({"cmd": "reset"}))
            ack = json.loads(ws.receive_text())
            assert ack["type"] == "reset_ok"

            # After reset, step 0 is silent again
            ws.send_bytes(zero_frame)
            m_after = json.loads(ws.receive_text())
            p_after = ws.receive_bytes()
            assert m_after["is_silent"] is True and len(p_after) == 1920 * 4
    finally:
        stub_path.unlink(missing_ok=True)
    print("[PASS] test_pure_websocket_and_rdx1_protocol")


def test_self_check_fails_on_missing_assets() -> None:
    cmd = [
        sys.executable,
        "-B",
        str(REPO_ROOT / "pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py"),
        "--mode",
        "self_check",
        "--cpp-cli",
        "./missing-cli-for-audit",
        "--talker",
        "./missing-talker-for-audit",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res.returncode != 0, f"Expected non-zero returncode, got {res.returncode}\n{res.stdout}"
    assert "PURE_RWKV_V2_SELF_CHECK_FAILED" in res.stdout, res.stdout
    assert "PURE_RWKV_V2_SELF_CHECK_PASSED" not in res.stdout, res.stdout

    # With --modules-only it should explicitly pass
    res_mod = subprocess.run(cmd + ["--modules-only"], capture_output=True, text=True, cwd=str(REPO_ROOT))
    assert res_mod.returncode == 0, f"Expected 0 with --modules-only, got {res_mod.returncode}\n{res_mod.stderr}"
    assert "PURE_RWKV_V2_SELF_CHECK_PASSED" in res_mod.stdout
    print("[PASS] test_self_check_fails_on_missing_assets")


def test_v3_remote_dispatch_reset_and_error_surfacing() -> None:
    from py_duplex.lightning_duplex_engine import PyTorchLightningDuplexEngine

    class _FakeResp:
        def __init__(self, lines: list[str], fail: bool = False) -> None:
            self._lines = lines
            self._fail = fail

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *a: Any) -> None:
            return None

        def raise_for_status(self) -> None:
            if self._fail:
                raise RuntimeError("HTTP 503 simulated outage")

        def iter_lines(self, decode_unicode: bool = True):
            for ln in self._lines:
                yield ln

    class _FakeSession:
        def __init__(self) -> None:
            self.headers: dict[str, str] = {"x-rwkv-session-id": "init-sess"}
            self.post_calls: list[dict[str, Any]] = []
            self.fail_next = False

        def post(self, url: str, json: dict[str, Any], stream: bool = True, timeout: float = 60.0):
            self.post_calls.append({"url": url, "json": json, "session": self.headers.get("x-rwkv-session-id")})
            if self.fail_next:
                return _FakeResp([], fail=True)
            payload = (
                "<think>ok</think>[自然]成都明天多云，气温十八度。"
            )
            ev = {"choices": [{"delta": {"content": payload}, "finish_reason": "stop"}]}
            return _FakeResp([f"data: {__import__('json').dumps(ev, ensure_ascii=False)}", "data: [DONE]"])

        def close(self) -> None:
            pass

    class _FakePerception:
        def __init__(self) -> None:
            self.last_emotion = "NEUTRAL"
            self.calls = 0

        def step(self, arr, in_rms, emb_table):
            self.calls += 1
            if self.calls <= 3:
                return [torch.zeros(1)], "成都天气", "NEUTRAL"
            return [], "", "NEUTRAL"

        def decode_utterance_text(self, clear: bool = True) -> str:
            return "查一下成都明天的天气"

        def reset(self) -> None:
            self.calls = 0

    class _FakeTTS:
        def __init__(self) -> None:
            self.enqueued: list[tuple[str, str]] = []
            self.completed: list[dict[str, Any]] = []

        def completed_segments(self):
            result, self.completed = self.completed, []
            return result

        def enqueue_sentence(self, text: str, emotion: str = "neutral", *, segment=None) -> None:
            if segment is not None:
                self.completed.append(segment)
            self.enqueued.append((text, emotion))

        def pull_frame_24k(self):
            return np.zeros(1920, dtype=np.float32), True, False

        def is_active(self) -> bool:
            return False

        def request_barge_in(self) -> None:
            pass

        def reset(self) -> None:
            self.enqueued.clear()

        def close(self) -> None:
            pass

    class _FakeTools:
        def close(self) -> None:
            pass

    eng = object.__new__(PyTorchLightningDuplexEngine)
    eng.temperature = 0.7
    eng.top_p = 0.90
    eng.presence_penalty = 0.0
    eng.frequency_penalty = 0.0
    eng.barge_in_frames = 4
    eng.barge_in_rms = 0.03
    eng.end_of_turn_frames = 2
    eng.enable_search = True
    eng.rwkv_base_url = "http://127.0.0.1:18430/v1"
    eng.native_dsh_tools = True
    eng._remote_http = _FakeSession()
    eng._remote_session_id = "init-sess"
    eng._remote_model_name = "test-model"
    eng._remote_sys_entry = {"role": "system", "text": "sys"}
    eng._remote_history = []
    eng._pending_error = ""
    eng._pending_turns = {}
    eng.model = None
    eng.emb_table = None
    eng._primer_state = []
    eng._state_lock = threading.Lock()
    eng._gpu_lock = threading.Lock()
    eng._gen_thread = None
    eng._turn_epoch = 0
    eng._agent_generating = False
    eng._agent_turn_open_in_rwkv = False
    eng._pending_soft_embeds = deque()
    eng._out_text_queue = deque()
    eng._turn_sem_spikes = 0
    eng._turn_heard_parts = []
    eng._user_speech_frames = 0
    eng._post_user_sil_frames = 0
    eng._user_voice_streak = 0
    eng._last_emotion = "neutral"
    eng._prev_turn_head_ids = []
    eng.last_turn_tool_calls = []
    eng.last_turn_metrics = {}
    eng._slow_filler_delay_s = 0.0
    eng._slow_fillers = []
    eng._slow_filler_idx = 0
    eng.perception = _FakePerception()
    eng.tts = _FakeTTS()
    eng.dsh_tools = _FakeTools()
    eng.search = _FakeTools()

    loud = np.full(1280, 0.05, dtype=np.float32)
    sil = np.zeros(1280, dtype=np.float32)

    # Feed 3 loud frames + 2 silence frames -> should trigger remote worker (NOT local model=None!)
    for _ in range(3):
        eng.step_frame_80ms(loud)
    assert len(eng._pending_soft_embeds) == 0, "Remote/native mode must not accumulate unused soft embeds"
    for _ in range(2):
        eng.step_frame_80ms(sil)

    assert eng._gen_thread is not None
    eng._gen_thread.join(timeout=5.0)
    assert len(eng._remote_http.post_calls) == 1, f"Expected 1 remote POST, got {len(eng._remote_http.post_calls)}"
    assert len(eng.tts.enqueued) >= 1, f"Expected TTS enqueue from remote reply, got {eng.tts.enqueued}"
    assert "成都明天多云" in eng.tts.enqueued[0][0]

    # Reset must synchronize _remote_http session header!
    old_sid = eng._remote_session_id
    eng.reset()
    assert eng._remote_session_id != old_sid
    assert eng._remote_http.headers["x-rwkv-session-id"] == eng._remote_session_id

    # Remote failure must surface via meta["error"]
    eng._remote_http.fail_next = True
    seen_errors: list[str] = []
    for _ in range(3):
        m, _ = eng.step_frame_80ms(loud)
        if m.get("error"):
            seen_errors.append(m["error"])
    for _ in range(2):
        m, _ = eng.step_frame_80ms(sil)
        if m.get("error"):
            seen_errors.append(m["error"])
    assert eng._gen_thread is not None
    eng._gen_thread.join(timeout=5.0)
    meta, _ = eng.step_frame_80ms(sil)
    if meta.get("error"):
        seen_errors.append(meta["error"])
    assert any("远端生成失败" in e for e in seen_errors), f"Expected error surfaced in meta, got {seen_errors}"

    # Verify top-p boundary fix: [0.60, 0.35, 0.05] with top_p=0.90 must keep token 1 as well as token 0
    eng.temperature = 1.0
    eng.top_p = 0.90
    logits = torch.full((65536,), -1e9)
    logits[10] = math.log(0.60)
    logits[20] = math.log(0.35)
    logits[30] = math.log(0.05)
    torch.manual_seed(0)
    picks = {eng._sample_next_token(logits, {}, -1, allow_end=False) for _ in range(50)}
    assert 10 in picks and 20 in picks, f"Top-p boundary collapsed to greedy: picks={picks}"
    assert 30 not in picks, f"Token beyond top_p should be filtered: picks={picks}"

    print("[PASS] test_v3_remote_dispatch_reset_and_error_surfacing")


def test_v3_real_constructor_init() -> None:
    from unittest.mock import patch
    import py_duplex.lightning_duplex_engine as lde

    class _Noop:
        def __init__(self, *a: Any, **kw: Any) -> None:
            pass

        def reset(self) -> None:
            pass

        def close(self) -> None:
            pass

    with (
        patch.object(lde, "StreamingSenseVoiceBridge", _Noop),
        patch.object(lde, "AsyncSearchManager", _Noop),
        patch.object(lde, "DshLiveToolExecutor", _Noop),
        patch.object(lde, "ExpressiveZipVoiceTTS", _Noop),
        patch.object(lde, "ExpressiveQwen3TTS", _Noop),
        patch.object(lde, "ExpressiveQwen3VoiceCloneTTS", _Noop),
    ):
        eng = lde.PyTorchLightningDuplexEngine(
            model_path="",
            vocab_path=str(REPO_ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"),
            sensevoice_st="",
            tts_backend="zipvoice",
            rwkv_base_url="http://127.0.0.1:1/v1",
            device="cpu",
        )
        assert eng._is_remote_backend() is True
        assert eng.model is None
        eng.reset()
        eng.close()
    print("[PASS] test_v3_real_constructor_init")


def test_stage2_always_silence_counterexample_and_promotion_gate() -> None:
    from train_py.models.rwkv7_fla import TOKEN_AGENT_BOS, TOKEN_AGENT_EOS, TOKEN_DUPLEX_SIL
    from train_py.models.thinker_duplex import RWKV7DuplexThinker
    from train_py.run_4stage_curriculum_vault import require_promoted_checkpoint
    from train_py.train_thinker import check_stage_gate

    class _DummyBackbone:
        def __init__(self, morphed: bool) -> None:
            self.is_zero_trust_morphed = morphed

    class _AlwaysSilenceThinker(RWKV7DuplexThinker):
        def __init__(self, morphed: bool, vocab_size: int = 16) -> None:
            torch.nn.Module.__init__(self)
            self.backbone = _DummyBackbone(morphed)  # type: ignore[assignment]
            self.vocab_size = vocab_size
            self.sil_id = 0 if morphed else TOKEN_DUPLEX_SIL
            self.bos_id = 1 if morphed else TOKEN_AGENT_BOS
            self.eos_id = 2 if morphed else TOKEN_AGENT_EOS

        def forward(self, audio_feat, prev_text_tokens, state=None, apply_text_dropout=False):
            B, T = prev_text_tokens.shape
            logits = torch.zeros(B, T, self.vocab_size, dtype=torch.float32)
            is_zero = float(audio_feat.abs().max().item()) == 0.0
            logits[..., self.sil_id] = 14.0 if is_zero else 10.0
            return logits, None, state, {}

        def compute_weighted_loss(self, logits, target_text_tokens, sample_loss_weights=None):
            B, T, V = logits.shape
            ce = torch.nn.functional.cross_entropy(
                logits.reshape(-1, V), target_text_tokens.reshape(-1), ignore_index=-100, reduction="none"
            ).reshape(B, T)
            valid = target_text_tokens != -100
            if sample_loss_weights is not None:
                w = sample_loss_weights * valid.float()
            else:
                w = valid.float()
            loss = (ce * w).sum() / w.sum().clamp(min=1.0)
            return loss, {"speech_token_loss": loss, "per_frame_semantic_ce": ce}

    # 1. Morphed always-silence counterexample (exact audit scenario)
    m_morphed = _AlwaysSilenceThinker(morphed=True, vocab_size=16)
    targets = torch.tensor([[0, 1, 0, 0, 2, 0]], dtype=torch.long)  # SIL, BOS, SIL, SIL, EOS, SIL
    weights = torch.tensor([[0.15, 3.0, 0.15, 0.15, 3.0, 0.15]], dtype=torch.float32)
    audio = torch.ones(1, 6, 8)
    prev = torch.zeros(1, 6, dtype=torch.long)
    res_m = m_morphed.evaluate_audio_ablation(audio, prev, targets, sample_loss_weights=weights)
    ok_m, _ = check_stage_gate("s2", res_m)
    assert res_m["bos_recall_pm160ms"] == 0.0, f"Always-silence morphed BOS recall must be 0: {res_m}"
    assert res_m["eos_recall_pm160ms"] == 0.0, f"Always-silence morphed EOS recall must be 0: {res_m}"
    assert ok_m is False, f"Always-silence morphed model must FAIL Stage 2: {res_m}"

    # 2. Unmorphed always-silence counterexample
    m_plain = _AlwaysSilenceThinker(morphed=False, vocab_size=65536)
    targets_p = torch.tensor(
        [[TOKEN_DUPLEX_SIL, TOKEN_AGENT_BOS, TOKEN_DUPLEX_SIL, TOKEN_DUPLEX_SIL, TOKEN_AGENT_EOS, TOKEN_DUPLEX_SIL]],
        dtype=torch.long,
    )
    res_p = m_plain.evaluate_audio_ablation(audio, prev, targets_p)
    ok_p, _ = check_stage_gate("s2", res_p)
    assert res_p["bos_recall_pm160ms"] == 0.0 and res_p["eos_recall_pm160ms"] == 0.0
    assert ok_p is False, f"Always-silence unmorphed model must FAIL Stage 2: {res_p}"

    # 3. Empty boundary labels must produce NaN and FAIL Stage 2 (not 1.0!)
    targets_sil_only = torch.full((1, 6), TOKEN_DUPLEX_SIL, dtype=torch.long)
    res_empty = m_plain.evaluate_audio_ablation(audio, prev, targets_sil_only)
    assert math.isnan(res_empty["bos_recall_pm160ms"]) and math.isnan(res_empty["eos_recall_pm160ms"])
    ok_empty, _ = check_stage_gate("s2", res_empty)
    assert ok_empty is False

    # 4. Promotion gate refuses HOLD checkpoint
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "thinker_s2_best.pth.enc").write_bytes(b"fake")
        (d / "thinker_s2_gate.json").write_text(
            json.dumps({"any_gate_passed": False, "last_gate_msg": "HOLD"}), encoding="utf-8"
        )
        failed_as_expected = False
        try:
            require_promoted_checkpoint(d, "s2")
        except RuntimeError:
            failed_as_expected = True
        assert failed_as_expected, "require_promoted_checkpoint must reject gate_passed=False"

        (d / "thinker_s2_gate.json").write_text(
            json.dumps({"any_gate_passed": True, "last_gate_msg": "PASS"}), encoding="utf-8"
        )
        promoted = require_promoted_checkpoint(d, "s2")
        assert promoted == d / "thinker_s2_best.pth.enc"

    print("[PASS] test_stage2_always_silence_counterexample_and_promotion_gate")


if __name__ == "__main__":
    test_pure_websocket_and_rdx1_protocol()
    test_self_check_fails_on_missing_assets()
    test_v3_remote_dispatch_reset_and_error_surfacing()
    test_v3_real_constructor_init()
    test_stage2_always_silence_counterexample_and_promotion_gate()
    print("\nALL_PHASE1_USABILITY_TESTS_PASSED")
