"""Unit tests for Phase 2 L2 zero-PyTorch local runtime (`audio_encoder.py` + `l2_runtime.py`)."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import numpy as np

from rwkv_duplex.config import AppConfig
from rwkv_duplex.core.l2_runtime import L2TimeSliceEngine
from rwkv_duplex.core.orchestrator import DuplexOrchestrator, NullAudioOutputSink
from rwkv_duplex.core.rwkv_backend import MockRWKVBackend
from rwkv_duplex.perception.asr import NullOrInjectedASR
from rwkv_duplex.perception.audio_encoder import (
    ChunkedLookbackAudioFrontend,
    KaldiLfrFrontend,
    NumpyCausalAudioProjector,
    SenseVoiceCtcDecoder,
)
from rwkv_duplex.perception.vad import RMSVad
from rwkv_duplex.protocol.events import TelemetryEvent, TranscriptEvent
from rwkv_duplex.protocol.timeslice import ControlToken, ControlTokenId
from rwkv_duplex.speech.tts import ToneTestTTS


def test_numpy_causal_audio_projector_shapes_and_causality(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    d_enc, d_rwkv, k = 32, 64, 2
    cfg = {
        "encoder_dim": d_enc,
        "rwkv_dim": d_rwkv,
        "downsample_stride": k,
        "mlp_hidden_dim": d_rwkv,
        "dropout": 0.0,
    }
    npz_path = tmp_path / "proj.npz"
    np.savez(
        str(npz_path),
        config_json=np.array(json.dumps(cfg)),
        **{
            "conv.weight": rng.normal(0, 0.1, (d_enc, d_enc, k)).astype(np.float32),
            "conv.bias": np.zeros((d_enc,), dtype=np.float32),
            "in_norm.weight": np.ones((d_enc,), dtype=np.float32),
            "in_norm.bias": np.zeros((d_enc,), dtype=np.float32),
            "fc1.weight": rng.normal(0, 0.1, (d_rwkv, d_enc)).astype(np.float32),
            "fc1.bias": np.zeros((d_rwkv,), dtype=np.float32),
            "fc2.weight": rng.normal(0, 0.1, (d_rwkv, d_rwkv)).astype(np.float32),
            "fc2.bias": np.zeros((d_rwkv,), dtype=np.float32),
            "out_scale": np.array(0.15, dtype=np.float32),
        },
    )
    proj = NumpyCausalAudioProjector.from_npz(npz_path)

    x1 = rng.normal(0, 1.0, (6, d_enc)).astype(np.float32)
    y1 = proj.project(x1)
    assert y1.shape == (3, d_rwkv)
    assert y1.dtype == np.float16
    assert np.all(np.isfinite(y1))

    # Strict causality: changing frames 4..5 must NOT alter output tokens 0..1
    x2 = x1.copy()
    x2[4:] += 5.0
    y2 = proj.project(x2)
    np.testing.assert_allclose(y1[:2], y2[:2], atol=0.0, rtol=0.0)
    assert not np.allclose(y1[2], y2[2])


def test_kaldi_lfr_frontend_output_shape_and_finiteness() -> None:
    fe = KaldiLfrFrontend(
        add_shift=np.zeros((560,), dtype=np.float32),
        rescale=np.ones((560,), dtype=np.float32),
    )
    # 1.80s @ 16kHz (5 x 360ms slices) -> ~178 fbank frames -> ceil(178/6)=30 LFR frames
    t = np.linspace(0.0, 1.80, int(16000 * 1.80), dtype=np.float32)
    pcm = 0.2 * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
    lfr = fe.extract(pcm)
    assert lfr.ndim == 2
    assert lfr.shape[1] == 560
    assert 28 <= lfr.shape[0] <= 31
    assert np.all(np.isfinite(lfr))


def test_l2_timeslice_engine_end_to_end_on_mock_backend() -> None:
    backend = MockRWKVBackend(vocab_size=65536, hidden_size=128)
    frontend = ChunkedLookbackAudioFrontend(rwkv_hidden_size=backend.info.hidden_size)
    engine = L2TimeSliceEngine(backend, frontend, max_tokens_per_slice=4)

    state = backend.create_state()
    pcm_360ms = np.zeros((5760,), dtype=np.float32)

    # 1. Forced INCOMPLETE -> no text emitted, elapsed advances by 5 embeds + 1 ctrl = 6
    d1 = engine.step_timeslice(state, pcm_360ms, force_control_id=int(ControlTokenId.INCOMPLETE))
    assert d1.control_token == ControlToken.INCOMPLETE
    assert d1.emitted_text == ""
    assert not engine.assistant_speaking
    assert backend.get_elapsed(state) == 6

    # 2. Forced RESPONSE -> assistant speaks tokens
    d2 = engine.step_timeslice(state, pcm_360ms, force_control_id=int(ControlTokenId.RESPONSE))
    assert d2.control_token == ControlToken.RESPONSE
    assert len(d2.emitted_token_ids) > 0 or d2.turn_ended
    assert set(d2.control_probs.keys()) == {"incomplete", "ignore", "response"}
    assert abs(sum(d2.control_probs.values()) - 1.0) < 1e-2

    # 3. Forced INCOMPLETE while speaking -> detects interruption
    if engine.assistant_speaking:
        d3 = engine.step_timeslice(state, pcm_360ms, force_control_id=int(ControlTokenId.INCOMPLETE))
        assert d3.interrupted
        assert not engine.assistant_speaking

    backend.destroy_state(state)
    backend.close()


def test_l2_timeslice_silence_guarded_interrupted_token() -> None:
    """When user-speech prob is low, sampled <|interrupted|> acts as slice-end, not barge-in."""
    backend = MockRWKVBackend(vocab_size=65536, hidden_size=128)
    frontend = ChunkedLookbackAudioFrontend(rwkv_hidden_size=backend.info.hidden_size)
    engine = L2TimeSliceEngine(backend, frontend, max_tokens_per_slice=4, interrupt_prob_threshold=0.35)
    state = backend.create_state()
    pcm_360ms = np.zeros((5760,), dtype=np.float32)

    orig_logits = backend.get_token_logits_f32
    orig_sample = backend.sample

    # Simulate low user-speech prob (P(inc) << 0.35, P(res) ~ 0.99) + sampled 65535 after 1 token
    backend.get_token_logits_f32 = lambda _s, _ids: np.array([-3.0, -1.0, 4.0], dtype=np.float32)  # type: ignore[method-assign]
    seq = iter([100, int(ControlTokenId.INTERRUPTED)])
    backend.sample = lambda _s, _p: next(seq)  # type: ignore[method-assign]

    dec = engine.step_timeslice(state, pcm_360ms)
    assert dec.control_token == ControlToken.RESPONSE
    assert dec.emitted_token_ids == [100]
    assert not dec.interrupted
    assert not dec.turn_ended
    assert engine.assistant_speaking

    backend.get_token_logits_f32 = orig_logits  # type: ignore[method-assign]
    backend.sample = orig_sample  # type: ignore[method-assign]
    backend.destroy_state(state)
    backend.close()


def test_l2_timeslice_blocks_unsolicited_idle_response() -> None:
    """When allow_new_response=False and not speaking, RESPONSE must be clamped to IGNORE."""
    backend = MockRWKVBackend(vocab_size=65536, hidden_size=128)
    frontend = ChunkedLookbackAudioFrontend(rwkv_hidden_size=backend.info.hidden_size)
    engine = L2TimeSliceEngine(backend, frontend, max_tokens_per_slice=4)
    state = backend.create_state()
    pcm_360ms = np.zeros((5760,), dtype=np.float32)

    orig_logits = backend.get_token_logits_f32
    backend.get_token_logits_f32 = lambda _s, _ids: np.array([-3.0, -1.0, 5.0], dtype=np.float32)  # type: ignore[method-assign]

    dec = engine.step_timeslice(state, pcm_360ms, allow_new_response=False)
    assert dec.control_token == ControlToken.IGNORE
    assert dec.emitted_text == ""
    assert not engine.assistant_speaking

    backend.get_token_logits_f32 = orig_logits  # type: ignore[method-assign]
    backend.destroy_state(state)
    backend.close()


def test_sensevoice_ctc_decoder_collapse_and_cleanup() -> None:
    vocab = ["<blank>", "<|zh|>", "<|NEUTRAL|>", "▁你", "好", "▁世", "界", "！", "▁OK"]
    embed = np.arange(16 * 8, dtype=np.float32).reshape(16, 8)
    w = np.zeros((len(vocab), 4), dtype=np.float16)
    b = np.zeros((len(vocab),), dtype=np.float32)
    # Construct unit basis rows for tokens 1..8 (cols 0..3 reused via sign)
    dec = SenseVoiceCtcDecoder(
        embed_weight=embed,
        ctc_weight_f16=w,
        ctc_bias=b,
        tokens=vocab,
        lid_dict={"auto": 0, "zh": 3},
        textnorm_dict={"withitn": 14, "woitn": 15},
    )
    p4 = dec.build_prompt_embeds(language="zh", use_itn=True)
    assert p4.shape == (4, 8)
    np.testing.assert_allclose(p4[0], embed[3])
    np.testing.assert_allclose(p4[3], embed[14])

    # Override ctc projection to force exact token sequence: [<|zh|>, 你, 你, <blank>, 好, 世, 界, ！, OK]
    seq = [1, 3, 3, 0, 4, 5, 6, 7, 8]
    enc = np.eye(len(seq), dtype=np.float32)
    w_t = np.full((len(seq), len(vocab)), -10.0, dtype=np.float32)
    for t, tid in enumerate(seq):
        w_t[t, tid] = 10.0
    dec._ctc_w_t = w_t
    dec._ctc_bias = np.zeros((len(vocab),), dtype=np.float32)
    assert dec.decode_encoder_out(enc) == "你好世界！ OK"


def test_hybrid_l2_orchestrator_no_idle_spam_and_full_turn() -> None:
    """Verify Hybrid L2 ignores idle silence (even with PID gate off) and responds via 2.9B + CTC."""

    class _StubHybridFrontend(ChunkedLookbackAudioFrontend):
        has_ctc_asr = True

        def transcribe_pcm(self, pcm_16k_f32: np.ndarray, *, language: str = "zh", use_itn: bool = True) -> str:
            del pcm_16k_f32, language, use_itn
            return "你好，请问今天天气怎么样？"

    async def _run() -> None:
        cfg = AppConfig()
        cfg.rwkv.backend = "mock"
        cfg.duplex.phase = 2
        cfg.duplex.phase2_mode = "hybrid"
        cfg.duplex.pid_gate.enabled = False  # Simulate user unchecking PID gate!
        cfg.duplex.turn_taking.rms_speech_threshold = 0.02
        cfg.duplex.turn_taking.nearfield_rms_threshold = 0.02
        cfg.duplex.turn_taking.end_of_turn_silence_ms = 360

        backend = MockRWKVBackend(vocab_size=65536, hidden_size=128)
        fe = _StubHybridFrontend(rwkv_hidden_size=128)
        events: list[TelemetryEvent] = []
        sink = NullAudioOutputSink()
        orch = DuplexOrchestrator(
            config=cfg,
            backend=backend,
            vad=RMSVad(rms_threshold=0.02),
            asr=NullOrInjectedASR(),
            tts=ToneTestTTS(),
            audio_sink=sink,
            emit_event=events.append,
            audio_frontend=fe,
        )
        await orch.initialize()

        # 1. Feed 2.0s of pure silence with PID gate OFF -> ZERO turns triggered!
        silence_20ms = np.zeros((320,), dtype=np.float32)
        for _ in range(100):
            await orch.process_audio_frame(silence_20ms, sample_rate=16000)
        assert not any(isinstance(e, TranscriptEvent) for e in events)

        # 2. Feed 0.72s of loud user speech + 0.90s of trailing silence -> triggers 1 user + 1 assistant turn!
        t = np.arange(320, dtype=np.float32) / 16000.0
        voiced_20ms = (0.15 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
        for _ in range(36):
            await orch.process_audio_frame(voiced_20ms, sample_rate=16000)
        # Force L2 control logits to favor RESPONSE after speech
        backend.get_token_logits_f32 = lambda _s, _ids: np.array([-2.0, -1.0, 5.0], dtype=np.float32)  # type: ignore[method-assign]
        for _ in range(45):
            await orch.process_audio_frame(silence_20ms, sample_rate=16000)

        # Wait briefly for assistant async generation to finish
        for _ in range(40):
            if any(isinstance(e, TranscriptEvent) and e.role == "assistant" and e.is_final for e in events):
                break
            await asyncio.sleep(0.05)

        user_finals = [e for e in events if isinstance(e, TranscriptEvent) and e.role == "user" and e.is_final]
        asst_finals = [e for e in events if isinstance(e, TranscriptEvent) and e.role == "assistant" and e.is_final]
        assert len(user_finals) == 1
        assert user_finals[0].committed_text == "你好，请问今天天气怎么样？"
        assert len(asst_finals) == 1
        assert len(asst_finals[0].committed_text) > 0

        await orch.close()
        backend.close()

    asyncio.run(_run())


def test_portable_config_env_expansion_and_local_override(tmp_path: Path, monkeypatch) -> None:
    """Verify `${VAR:-default}`, direct env overrides, and sibling `.local.yaml` precedence."""
    from rwkv_duplex.config import expand_env_vars, resolve_bridge_lib_path, resolve_vocab_path

    monkeypatch.delenv("TEST_RWKV_MISSING", raising=False)
    monkeypatch.setenv("TEST_RWKV_SET", "/opt/models/custom.rwkvq")
    assert expand_env_vars("${TEST_RWKV_MISSING:-models/fallback.rwkvq}") == "models/fallback.rwkvq"
    assert expand_env_vars("${TEST_RWKV_SET:-models/fallback.rwkvq}") == "/opt/models/custom.rwkvq"

    base_cfg = tmp_path / "profile.yaml"
    local_cfg = tmp_path / "profile.local.yaml"
    base_cfg.write_text(
        'rwkv:\n  model_path: "${TEST_RWKV_MISSING:-models/base.rwkvq}"\n  tune_cache_dir: "cache/tune"\n',
        encoding="utf-8",
    )
    local_cfg.write_text(
        'rwkv:\n  model_path: "models/local_override.rwkvq"\n',
        encoding="utf-8",
    )

    monkeypatch.delenv("RWKV_MODEL_PATH", raising=False)
    loaded = AppConfig.load(base_cfg, load_local_overrides=True)
    assert loaded.rwkv.model_path == "models/local_override.rwkvq"

    monkeypatch.setenv("RWKV_MODEL_PATH", "/env/override.rwkvq")
    loaded_env = AppConfig.load(base_cfg, load_local_overrides=True)
    assert loaded_env.rwkv.model_path == "/env/override.rwkvq"

    # Bundled assets/rwkv_vocab_v20230424.txt must resolve out of the box
    assert resolve_vocab_path().exists()
    # Bridge lib auto-resolver must return a valid platform filename
    assert resolve_bridge_lib_path("auto").name in (
        "rwkv_duplex_bridge.dll",
        "librwkv_duplex_bridge.so",
        "librwkv_duplex_bridge.dylib",
    )


def test_lightning_vocab_fallback(tmp_path: Path, monkeypatch) -> None:
    import rwkv_duplex.config as cfg_mod

    monkeypatch.setattr(cfg_mod, "repo_root", lambda: tmp_path)
    monkeypatch.delenv("RWKV_VOCAB_PATH", raising=False)
    monkeypatch.delenv("RWKV_LIGHTNING_ROOT", raising=False)
    vocab = Path("assets/rwkv_vocab_v20230424.txt")
    submodule = tmp_path / "rwkv-lightning" / vocab
    external = tmp_path / "external" / vocab
    for path in (submodule, external):
        path.parent.mkdir(parents=True)
        path.touch()
    assert cfg_mod.resolve_vocab_path() == submodule
    monkeypatch.setenv("RWKV_LIGHTNING_ROOT", str(tmp_path / "external"))
    assert cfg_mod.resolve_vocab_path() == external


def test_resolve_model_path_auto_discovery_and_explicit_typo(tmp_path: Path, monkeypatch) -> None:
    """Auto-discovers dropped `.rwkvq` in models/ for defaults, but fails loudly on explicit typos."""
    import rwkv_duplex.config as cfg_mod

    monkeypatch.delenv("RWKV_MODEL_PATH", raising=False)
    monkeypatch.setattr(cfg_mod, "repo_root", lambda: tmp_path)

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    # Create a >100MB sparse placeholder file cleanly
    dropped = models_dir / "custom_rwkv7_2.9b.rwkvq"
    with dropped.open("wb") as f:
        f.seek(105 * 1024 * 1024)
        f.write(b"\x00")

    # Default placeholder auto-discovers the dropped file!
    found = cfg_mod.resolve_model_path("models/rwkv7-2.9b-w8a16.rwkvq", phase=1)
    assert found == dropped

    # Explicit non-default typo does NOT silently fall back to a different file
    typo = cfg_mod.resolve_model_path(str(tmp_path / "wrong_dir" / "missing.rwkvq"), phase=1)
    assert typo == tmp_path / "wrong_dir" / "missing.rwkvq"
    assert not typo.exists()
