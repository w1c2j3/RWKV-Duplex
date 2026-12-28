#!/usr/bin/env python3
"""Baseline verification tests for V4.2 + Stage B Pure Zero-ASR RWKV-Duplex."""
from __future__ import annotations

import json
import py_compile
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_stage_b_zero_asr_timeline_audit() -> None:
    tl_path = ROOT / "demos/v4_stage_b_zero_asr_demo_timeline.json"
    assert tl_path.exists(), f"Missing Stage B timeline: {tl_path}"
    data = json.loads(tl_path.read_text(encoding="utf-8"))
    events = data["timeline"]
    counts = Counter(e["event"] for e in events)

    # Hard Zero-ASR guarantee: CTC ASR never invoked; all 5 turns use Stage B audio embeddings.
    assert counts.get("SENSEVOICE_HIP_ASR", 0) == 0, "Stage B demo must never call CTC ASR"
    assert counts.get("STAGE_B_ZERO_ASR_CONTENT_GEN", 0) == 5, counts
    assert counts.get("LIVE_DSH_TOOL_EXEC", 0) >= 1, "Expected live tool call from audio embeddings"
    assert counts.get("SOFT_VOLUME_DUCK_START", 0) >= 1, "Expected Soft Volume Ducking on backchannel"
    assert counts.get("S_CTRL_BARGE_IN", 0) == 1, "Expected substantive barge-in detection"

    # Exact bit-zero audio-memory rollback parity across every turn.
    parity_events = [e for e in events if "parity_diff" in e]
    assert len(parity_events) == 5, f"Expected 5 turn parity checks, got {len(parity_events)}"
    for ev in parity_events:
        assert ev["parity_diff"] == 0.0, f"Non-zero rollback parity: {ev}"
    print("[PASS] test_stage_b_zero_asr_timeline_audit")


def test_zero_asr_tool_cache_key_isolation() -> None:
    from py_duplex.dsh_live_tools import DshLiveToolExecutor

    # Zero-ASR mode passes ori_question="" and relies solely on RWKV tool-call queries.
    k_cd = DshLiveToolExecutor._build_search_cache_key(["成都 明天 天气"], "成都", "")
    k_bj = DshLiveToolExecutor._build_search_cache_key(["北京 明天 天气"], "北京", "")
    k_cd_today = DshLiveToolExecutor._build_search_cache_key(["成都 今天 天气"], "成都", "")
    assert k_cd != k_bj, "Cities must not collide in weather cache"
    assert k_cd != k_cd_today, "Today vs tomorrow must not collide in weather cache"
    assert "明天" in k_cd and "今天" in k_cd_today
    print("[PASS] test_zero_asr_tool_cache_key_isolation")


def test_tts_emotion_parser_and_playback_fifo() -> None:
    from py_duplex.tts_expressive import PlaybackFIFO, parse_emotion_and_clean

    emo, clean = parse_emotion_and_clean("[关切] 今晚早点休息，别太累啦！")
    assert emo == "warm", f"Expected warm, got {emo}"
    assert "今晚早点休息" in clean and "[" not in clean

    fifo = PlaybackFIFO()
    fifo.extend([0.0] * 100, segment=(1, 0, "第一句。"))
    fifo.extend([0.0] * 100, segment=(1, 1, "第二句。"))
    for _ in range(100):
        fifo.popleft()
    done = fifo.completed()
    assert done == [(1, 0, "第一句。")], f"Unexpected completed segments: {done}"
    print("[PASS] test_tts_emotion_parser_and_playback_fifo")


def test_vocal_demo_local_engine() -> None:
    from tempfile import TemporaryDirectory
    from scripts.run_v4_vocal_demo import engine_command, parse_args

    with TemporaryDirectory(prefix="v4 demo ") as root:
        models = Path(root)
        for name in (
            "duplex_v4_cli",
            "rwkv7-g1m-2.9b-dsh-zh-v3-merged.pth",
            "sensevoice_enc_12p5hz/sensevoice_encoder_512.safetensors",
            "v42_ctrl_360ms_miss8/ctrl_adapter_best.pth",
            "v42_ctrl_360ms_miss8/ctrl_miss_best.pth",
            "v4_stage_b_content_frozen/content_proj_best.pth",
        ):
            path = models / name
            path.parent.mkdir(exist_ok=True)
            path.touch()
        cli = str(models / "duplex_v4_cli")
        args = parse_args(["--models-dir", root, "--cli-bin", cli])
        cmd = engine_command(args)
        assert cmd[:3] == [cli, "--mode", "serve-stdio"]
        for flag in ("--model", "--vocab", "--sensevoice", "--ctrl-adapter", "--ctrl-miss", "--content-proj"):
            assert Path(cmd[cmd.index(flag) + 1]).is_file()
        assert "--arbiter-v2" in cmd and "--sv-tokens" not in cmd
        assert args.out_prefix != "v4_stage_b_zero_asr_demo"
    print("[PASS] test_vocal_demo_local_engine")


def test_cmake_targets_and_python_syntax() -> None:
    cmake_txt = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    for target in (
        "duplex_extract_ctrl",
        "duplex_train_ctrl",
        "duplex_extract_content",
        "duplex_train_content",
        "duplex_v4_cli",
    ):
        assert f"add_executable({target}" in cmake_txt, f"Missing CMake target: {target}"

    for py_file in (
        sorted((ROOT / "py_duplex").rglob("*.py"))
        + sorted((ROOT / "scripts").rglob("*.py"))
        + sorted((ROOT / "tests").rglob("*.py"))
    ):
        py_compile.compile(str(py_file), doraise=True, cfile=f"/tmp/rwkv_pyc_chk_{py_file.name}c")
        Path(f"/tmp/rwkv_pyc_chk_{py_file.name}c").unlink(missing_ok=True)

    # Ensure open-source packaging & license files exist
    for required_file in ("LICENSE", "pyproject.toml", "requirements.txt"):
        assert (ROOT / required_file).is_file(), f"Missing open-source baseline file: {required_file}"

    # Ensure vocal demo script is strictly 0-ASR (no CTC ASR branch or token file)
    demo_src = (ROOT / "scripts/run_v4_vocal_demo.py").read_text(encoding="utf-8")
    assert '"cmd": "asr"' not in demo_src, "Legacy CTC ASR branch found in run_v4_vocal_demo.py"
    assert "--sv-tokens" not in demo_src, "Legacy --sv-tokens flag found in run_v4_vocal_demo.py"

    # Ensure markdown docs have zero broken relative links (stripping #anchors)
    import re

    md_files = [
        ROOT / "README.md",
        ROOT / "mobile_app/README.md",
        ROOT / "reports/official_full_duplex_leaderboard_report.md",
        ROOT / "reports/v4_zero_asr_report.md",
        ROOT / "reports/v4_1p5b_puff_v2_training_report.md",
    ]
    if (ROOT / "scripts/rwkv7_talker/README.md").is_file():
        md_files.append(ROOT / "scripts/rwkv7_talker/README.md")
    if (ROOT / "all_rwkv/README.md").is_file():
        md_files.append(ROOT / "all_rwkv/README.md")
    for md in md_files:
        assert md.exists(), f"Missing doc: {md}"
        txt = md.read_text(encoding="utf-8")
        for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", txt):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "#", "mailto:")):
                continue
            rel_part = href.split("#", 1)[0].strip()
            if not rel_part:
                continue
            target = (md.parent / rel_part).resolve()
            assert target.exists(), f"Broken link in {md}: {href} -> {target}"
    print("[PASS] test_cmake_targets_and_python_syntax")


def test_cli_entrypoints_and_mobile_bundle_export() -> None:
    from tempfile import TemporaryDirectory
    from py_duplex.__main__ import main as cli_main
    from scripts.export_mobile_bundle import main as export_main

    assert cli_main(["voices"]) == 0
    try:
        cli_main(["export-mobile", "--help"])
    except SystemExit as exc:
        assert exc.code == 0

    with TemporaryDirectory(prefix="rwkv_bundle_test_") as tmp:
        from scripts.export_mobile_bundle import ANIME_META

        tmp_root = Path(tmp)
        fake_models = tmp_root / "models"
        fake_bundle = tmp_root / "bundle_out"
        (fake_models / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17").mkdir(parents=True)
        (fake_models / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/model.int8.onnx").write_bytes(b"sv")
        (fake_models / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tokens.txt").write_text("a 0\n", encoding="utf-8")
        zv = fake_models / "sherpa-onnx-zipvoice-distill-int8-zh-en-emilia"
        (zv / "espeak-ng-data/voices").mkdir(parents=True)
        for fn in ("encoder.int8.onnx", "decoder.int8.onnx", "vocos_24khz.onnx", "tokens.txt", "lexicon.txt"):
            (zv / fn).write_bytes(b"zv")
        (zv / "espeak-ng-data/phontab").write_bytes(b"ph")
        (zv / "espeak-ng-data/voices/en").write_bytes(b"en")

        fake_bundle.mkdir(parents=True)
        # Missing voices_anime8 must return 1 under --strict
        assert export_main(["--models-dir", str(fake_models), "--bundle-dir", str(fake_bundle), "--strict"]) == 1

        # Plant a stale .pth file that must be purged and excluded from manifest.json
        (fake_bundle / "stale_checkpoint.pth").write_bytes(b"dead_pth")
        (fake_bundle / "voices_anime8").mkdir(exist_ok=True)
        (fake_bundle / "voices_anime8/voices.json").write_text(
            json.dumps({"voices": [{"id": vid, "name": zh, "tag": tag} for vid, zh, tag in ANIME_META]}),
            encoding="utf-8",
        )
        for vid, _, _ in ANIME_META:
            (fake_bundle / f"voices_anime8/{vid}.wav").write_bytes(b"RIFF")

        rc = export_main(["--models-dir", str(fake_models), "--bundle-dir", str(fake_bundle), "--strict"])
        assert rc == 0
        assert not (fake_bundle / "stale_checkpoint.pth").exists(), "Stale .pth should be purged"
        assert (fake_bundle / "zipvoice_int8/espeak-ng-data/phontab").is_file(), "espeak-ng-data must be bundled"
        manifest = json.loads((fake_bundle / "manifest.json").read_text(encoding="utf-8"))
        rel_paths = {f["path"] for f in manifest["files"]}
        assert "zipvoice_int8/espeak-ng-data/phontab" in rel_paths
        assert all(not p.endswith(".pth") for p in rel_paths)
    print("[PASS] test_cli_entrypoints_and_mobile_bundle_export")


def test_rwkv7_talker_g2p_and_tokenizer() -> None:
    if not (ROOT / "scripts/rwkv7_talker/g2p_zh.py").is_file():
        return
    from scripts.rwkv7_talker.g2p_zh import ID2TOK, VOCAB_SIZE, text_to_phoneme_ids
    from scripts.rwkv7_talker.tokenizer import RWKVWorldTokenizer

    assert VOCAB_SIZE == 106, f"Expected checkpoint-compatible VOCAB_SIZE=106, got {VOCAB_SIZE}"
    toks = [ID2TOK[i] for i in text_to_phoneme_ids("三月七绝对确是9点05分气温-3度2026年Wi-Fi可以打断我")]
    assert "F_other" not in toks, f"228 ue chars must map to F_ve instead of F_other: {toks}"
    assert toks.count("F_ve") >= 3
    assert ["L_w", "L_i", "L_f", "L_i"] == [t for t in toks if t.startswith("L_")]

    tok = RWKVWorldTokenizer(str(ROOT / "src/rwkv/rwkv_vocab_v20230424.txt"))
    sample = "你好，三月七！"
    assert tok.decode(tok.encode(sample)) == sample
    print("[PASS] test_rwkv7_talker_g2p_and_tokenizer")


if __name__ == "__main__":
    test_stage_b_zero_asr_timeline_audit()
    test_zero_asr_tool_cache_key_isolation()
    test_tts_emotion_parser_and_playback_fifo()
    test_vocal_demo_local_engine()
    test_cmake_targets_and_python_syntax()
    test_cli_entrypoints_and_mobile_bundle_export()
    test_rwkv7_talker_g2p_and_tokenizer()
    print("\nALL_V4_STAGE_B_BASELINE_TESTS_PASSED")
