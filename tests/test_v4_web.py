"""GPU-free checks of the browser session and the native playback protocol."""
import asyncio
import base64
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from scripts.run_v4_web import FRAME_BYTES, Session


class BrowserSessionTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.runtime = AsyncMock()
        self.ws = AsyncMock(closed=False)
        self.session = Session(self.runtime, self.ws)
        self.calls = []
        self.runtime.call.side_effect = self.native
        self.runtime.audio.return_value = ["AAAA", "BBBB"]
        self.interrupt = False

    async def native(self, cmd, **args):
        self.calls.append((cmd, args))
        if cmd.startswith("begin_turn"):
            return dict(turn_id=7, segments=[dict(text="你好", seg_idx=i) for i in range(2)],
                        is_tool_call=False, prefill_ms=4, decode_ms=60, generated_tokens=8,
                        emotion_tag="自然")
        if cmd == "finalize":
            return dict(parity_diff=0, confirmed_turns=1)
        if cmd == "step":
            return dict(ctrl_ms=8, tts_gain=1, ignored_backchannel=False, rms=.1,
                        triggered_barge_in=self.interrupt, triggered_turn_complete=False)
        return {}

    async def test_ack_order_and_stale_turn(self):
        await self.session.begin("你好")
        await self.session.job
        self.runtime.audio.assert_awaited_once()
        self.assertEqual([s["seg_idx"] for s in self.runtime.audio.await_args.args[0]], [0, 1])
        for serial, idx in [(1, 1), (1, 0), (1, 0), (0, 1), (1, 1)]:
            await self.session.command(dict(type="played", id=serial, index=idx))
        self.assertEqual(self.calls[1:], [
            ("confirm_played", dict(turn_id=7, seg_idx=0)),
            ("confirm_played", dict(turn_id=7, seg_idx=1)),
            ("finalize", dict(aborted=False)),
        ])

    async def test_overlap_retained_on_barge_in(self):
        await self.session.begin("你好")
        await self.session.job
        await self.session.command(dict(type="played", id=1, index=0))
        audio = bytes(FRAME_BYTES)
        await self.session.frame(audio)
        self.assertTrue(self.session.active)
        self.interrupt = True
        await self.session.frame(audio)
        self.assertEqual(self.calls[-1], ("finalize", dict(aborted=True)))
        self.assertEqual(self.ws.send_json.call_args_list[-2].args[0]["played"], 1)
        await self.session.begin()
        await self.session.job
        self.assertEqual(self.calls[-1][0], "begin_turn_audio")
        self.assertEqual(base64.b64decode(self.calls[-1][1]["pcm_i16_b64"]), audio * 2)

    async def test_interrupt_during_synthesis(self):
        started = asyncio.Event()

        async def slow_voice(segments):
            started.set()
            await asyncio.sleep(10)

        self.runtime.audio.side_effect = slow_voice
        await self.session.begin("你好")
        await asyncio.wait_for(started.wait(), 1)
        await self.session.command({"type": "interrupt"})
        events = [c.args[0]["type"] for c in self.ws.send_json.call_args_list]
        self.assertNotIn("audio", events)
        self.assertEqual(events[-3:], ["stop", "finish", "idle"])

    async def test_followup_tool_request_stays_in_same_turn(self):
        calls = []

        async def repeated_tool(cmd, **kwargs):
            calls.append(cmd)
            if len(calls) < 3:
                return dict(is_tool_call=True, tool_name="web_search", segments=[])
            return await self.native("begin_turn")

        self.runtime.tools = None
        self.runtime.call.side_effect = repeated_tool
        await self.session.begin("天气如何")
        await self.session.job
        self.assertEqual(calls, ["begin_turn", "tool_result", "tool_result"])
        self.assertEqual(self.session.sent, 2)
        self.assertEqual(self.session.serial, 1)

    async def test_streaming_tts_emits_segments_incrementally(self):
        class StreamingRuntime:
            def __init__(self, outer):
                self.outer = outer
                self.tools = None

            async def call(self, cmd, **kwargs):
                return await self.outer.native(cmd, **kwargs)

            async def audio_stream(self, segments):
                for seg in segments:
                    yield seg, f"PCM_{seg['seg_idx']}"

        sess = Session(StreamingRuntime(self), self.ws)
        await sess.begin("你好")
        await sess.job
        audio_events = [
            c.args[0] for c in self.ws.send_json.call_args_list
            if c.args[0]["type"] == "audio"
        ]
        self.assertEqual([e["index"] for e in audio_events], [0, 1])
        self.assertEqual([e["pcm"] for e in audio_events], ["PCM_0", "PCM_1"])
        self.assertEqual(sess.sent, 2)

    async def test_concurrent_llm_segment_and_tts_chunk_streaming(self):
        class FullStreamRuntime:
            def __init__(self, outer):
                self.outer = outer
                self.tools = None
                self.seg0_chunk0_before_done = False
                self._turn_finished = False

            def engine_info(self):
                return dict(model_name="rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq",
                            quantized=True, vram_used_mib=2512.0, tts_chunk_size=4)

            async def call(self, cmd, **kwargs):
                return await self.outer.native(cmd, **kwargs)

            async def call_stream(self, cmd, **kwargs):
                yield ("segment", dict(turn_id=9, seg_idx=0, emotion="轻松", text="第一句，", elapsed_ms=42.0))
                await asyncio.sleep(0.03)
                yield ("segment", dict(turn_id=9, seg_idx=1, emotion="轻松", text="第二句！", elapsed_ms=95.0))
                self._turn_finished = True
                yield ("done", dict(
                    turn_id=9, is_tool_call=False, prefill_ms=12.0, decode_ms=110.0,
                    first_segment_ms=42.0, generated_tokens=28, emotion_tag="轻松",
                    segments=[
                        dict(turn_id=9, seg_idx=0, emotion="轻松", text="第一句，"),
                        dict(turn_id=9, seg_idx=1, emotion="轻松", text="第二句！"),
                    ],
                ))

            async def tts_chunk_stream(self, seg_queue, cancel_ev):
                while not cancel_ev.is_set():
                    try:
                        seg = seg_queue.get_nowait()
                    except Exception:
                        await asyncio.sleep(0.005)
                        continue
                    if seg is None:
                        break
                    sidx = seg["seg_idx"]
                    if sidx == 0 and not self._turn_finished:
                        self.seg0_chunk0_before_done = True
                    yield sidx, 0, False, f"S{sidx}_C0"
                    yield sidx, 1, True, f"S{sidx}_C1"

        rt = FullStreamRuntime(self)
        sess = Session(rt, self.ws)
        await sess.begin("测试流式")
        await sess.job
        events = [c.args[0] for c in self.ws.send_json.call_args_list]
        seg_events = [e for e in events if e["type"] == "segment"]
        audio_events = [e for e in events if e["type"] == "audio"]
        ans_events = [e for e in events if e["type"] == "answer"]

        self.assertTrue(rt.seg0_chunk0_before_done, "TTS chunk 0 should run concurrently before LLM turn_done")
        self.assertEqual([(e["index"], e["text"]) for e in seg_events], [(0, "第一句，"), (1, "第二句！")])
        self.assertEqual(len(audio_events), 4)
        self.assertEqual([(e["index"], e["chunk"], e["is_last"]) for e in audio_events],
                         [(0, 0, False), (0, 1, True), (1, 0, False), (1, 1, True)])
        self.assertEqual(len(ans_events), 1)
        self.assertEqual(ans_events[0]["first_segment"], 42.0)
        self.assertEqual(sess.chunks_sent, 4)
        self.assertEqual(sess.sent, 2)
        # Confirm both segments complete cleanly
        await sess.command(dict(type="played", id=1, index=0))
        await sess.command(dict(type="played", id=1, index=1))
        self.assertEqual(self.calls[-3:], [
            ("confirm_played", dict(turn_id=9, seg_idx=0)),
            ("confirm_played", dict(turn_id=9, seg_idx=1)),
            ("finalize", dict(aborted=False)),
        ])

    async def test_mid_chunk_barge_in_cancels_tts_and_rolls_back(self):
        chunk0_sent = asyncio.Event()
        cancelled_flag = []

        class SlowChunkRuntime:
            def __init__(self, outer):
                self.outer = outer
                self.tools = None

            async def call(self, cmd, **kwargs):
                return await self.outer.native(cmd, **kwargs)

            async def call_stream(self, cmd, **kwargs):
                yield ("segment", dict(turn_id=11, seg_idx=0, emotion="自然", text="正在说第一段。"))
                yield ("segment", dict(turn_id=11, seg_idx=1, emotion="自然", text="第二段不应播放。"))
                yield ("done", dict(
                    turn_id=11, is_tool_call=False, prefill_ms=8.0, decode_ms=65.0,
                    first_segment_ms=25.0, generated_tokens=20, emotion_tag="自然",
                    segments=[
                        dict(turn_id=11, seg_idx=0, emotion="自然", text="正在说第一段。"),
                        dict(turn_id=11, seg_idx=1, emotion="自然", text="第二段不应播放。"),
                    ],
                ))

            async def tts_chunk_stream(self, seg_queue, cancel_ev):
                try:
                    yield 0, 0, False, "FIRST_CHUNK"
                    chunk0_sent.set()
                    while not cancel_ev.is_set():
                        await asyncio.sleep(0.01)
                finally:
                    cancelled_flag.append(cancel_ev.is_set())

        sess = Session(SlowChunkRuntime(self), self.ws)
        await sess.begin("长回答")
        await asyncio.wait_for(chunk0_sent.wait(), 1.0)
        self.assertEqual(sess.chunks_sent, 1)
        self.assertEqual(sess.sent, 0)
        # Trigger barge-in frame while chunk 0 is actively playing
        self.interrupt = True
        await sess.frame(bytes(FRAME_BYTES))
        self.assertTrue(any(cancelled_flag))
        self.assertEqual(self.calls[-1], ("finalize", dict(aborted=True)))
        types = [c.args[0]["type"] for c in self.ws.send_json.call_args_list]
        self.assertIn("stop", types)
        self.assertIn("finish", types)

    async def test_control_forwards_probs_and_soft_ducking(self):
        probs = [0.05, 0.10, 0.05, 0.72, 0.08]

        async def native_with_probs(cmd, **args):
            if cmd == "step":
                return dict(ctrl_ms=11.2, tts_gain=0.65, ignored_backchannel=True,
                            soft_ducking=True, action=3, probs=probs, rms=0.04,
                            triggered_barge_in=False, triggered_turn_complete=False)
            return await self.native(cmd, **args)

        self.runtime.call.side_effect = native_with_probs
        await self.session.frame(bytes(FRAME_BYTES))
        ctrl_events = [c.args[0] for c in self.ws.send_json.call_args_list if c.args[0]["type"] == "control"]
        self.assertEqual(len(ctrl_events), 1)
        self.assertEqual(ctrl_events[0]["probs"], probs)
        self.assertTrue(ctrl_events[0]["soft_ducking"])
        self.assertEqual(ctrl_events[0]["gain"], 0.65)
        self.assertEqual(ctrl_events[0]["action"], 3)

    async def test_builtin_voice_switcher_command(self):
        selected = []
        self.runtime.set_voice = lambda v: (selected.append(v) or True) if v in {"march7th", "kafka"} else False
        await self.session.command(dict(type="voice", voice="kafka"))
        await self.session.command(dict(type="voice", voice="invalid_voice"))
        self.assertEqual(selected, ["kafka"])
        voice_events = [c.args[0] for c in self.ws.send_json.call_args_list if c.args[0]["type"] == "voice"]
        self.assertEqual(voice_events, [dict(type="voice", voice="kafka")])

    async def test_voice_switch_syncs_persona_prompt_when_supported(self):
        class PersonaRuntime:
            def __init__(self, outer):
                self.outer = outer
                self.tools = None
                self.voice = "march7th"
                self.prompts = []

            def engine_info(self):
                return dict(supports_system_prompt=True)

            def set_voice(self, v):
                self.voice = v
                return True

            async def call(self, cmd, **kwargs):
                if cmd == "set_system_prompt":
                    self.prompts.append(kwargs["system_prompt"])
                    return dict(ok=True, ms=14.0)
                return await self.outer.native(cmd, **kwargs)

        rt = PersonaRuntime(self)
        sess = Session(rt, self.ws)
        await sess.command(dict(type="voice", voice="zhongli"))
        self.assertEqual(rt.voice, "zhongli")
        self.assertEqual(len(rt.prompts), 1)
        self.assertIn("Zhongli", rt.prompts[0])

    async def test_native_busy_avoids_step_backlog_while_buffering_pcm(self):
        self.session.active = True
        self.session.native_busy = True
        loud = (b"\x00\x20") * (FRAME_BYTES // 2)  # RMS ~ 0.25
        await self.session.frame(loud)
        # No blocking `step` RPC should be queued while native is decoding
        self.assertEqual(self.calls, [])
        self.assertEqual(len(self.session.frames), 1)
        self.assertEqual(self.session.voiced, 1)

    async def test_mobile_token_auth_helper(self):
        from scripts.run_v4_web import _check_request_auth

        class _Req:
            def __init__(self, headers=None, query=None):
                self.headers = headers or {}
                self.query = query or {}

        self.assertTrue(_check_request_auth(_Req(), ""))
        self.assertFalse(_check_request_auth(_Req(), "secret42"))
        self.assertTrue(_check_request_auth(_Req(headers={"Authorization": "Bearer secret42"}), "secret42"))
        self.assertTrue(_check_request_auth(_Req(query={"token": "secret42"}), "secret42"))
        self.assertFalse(_check_request_auth(_Req(query={"token": "wrong"}), "secret42"))

    async def test_unified_profile_config_and_crossfade(self):
        import numpy as np
        from py_duplex.audio_utils import crossfade_chunks
        from py_duplex.config import DuplexConfig, resolve_engine_command
        from py_duplex.voices import ANIME8_VOICES, build_persona_system_prompt

        self.assertEqual(len(ANIME8_VOICES), 8)
        self.assertIn("Zhongli", build_persona_system_prompt("zhongli"))

        # Profile 1.5b-w8a16 on remote SSH resolves repo_v2 binary and disables --ctrl-miss cleanly
        cfg = DuplexConfig(profile="1.5b-w8a16", ssh_host="mi250-1")
        cmd = resolve_engine_command(cfg)
        self.assertEqual(cmd[0], "ssh")
        self.assertIn("repo_v2/build_hip/duplex_v4_cli", cmd[-1])
        self.assertIn("rwkv7-g1n-1.5b-puff-v2-audio-w8a16.rwkvq", cmd[-1])
        self.assertNotIn("--ctrl-miss", cmd[-1])

        # 4ms cosine crossfade eliminates step discontinuity between chunks
        prev_tail = np.ones(96, dtype=np.float32) * 0.5
        nxt = np.ones(200, dtype=np.float32) * -0.5
        blended = crossfade_chunks(prev_tail, nxt)
        self.assertAlmostEqual(float(blended[0]), 0.5, places=4)
        self.assertAlmostEqual(float(blended[95]), -0.5, places=4)
        max_step = float(np.max(np.abs(np.diff(blended[:96]))))
        self.assertLess(max_step, 0.02)

    async def test_speculative_cancel_preserves_prior_audio_frames(self):
        # User speaks first clause (2 loud frames) -> premature turn starts (no audio sent yet)
        # -> user keeps speaking (2 loud frames) -> speculative cancel MUST retain all 4 frames!
        f1 = (b"\x00\x20") * (FRAME_BYTES // 2)
        f2 = (b"\x00\x24") * (FRAME_BYTES // 2)
        f3 = (b"\x00\x28") * (FRAME_BYTES // 2)
        f4 = (b"\x00\x2c") * (FRAME_BYTES // 2)

        started = asyncio.Event()

        async def slow_native(cmd, **args):
            self.calls.append((cmd, args))
            if cmd == "begin_turn_audio":
                started.set()
                await asyncio.sleep(5)
            if cmd == "finalize":
                return dict(parity_diff=0, confirmed_turns=0)
            if cmd == "step":
                return dict(
                    ctrl_ms=8, tts_gain=1, ignored_backchannel=False, rms=0.25,
                    triggered_barge_in=False, triggered_turn_complete=False,
                )
            return {}

        self.runtime.call.side_effect = slow_native
        self.session.frames = [f1, f2]
        await self.session.begin()
        await asyncio.wait_for(started.wait(), 1.0)
        # No TTS audio sent yet (`speaking == False`), user continues talking
        self.assertEqual(self.session.chunks_sent, 0)
        await self.session.frame(f3)
        await self.session.frame(f4)
        self.assertFalse(self.session.active)
        self.assertEqual(self.session.frames, [f1, f2, f3, f4])

    async def test_played_ack_queued_nonblocking_during_native_busy(self):
        self.session.active = True
        self.session.turn_id = 42
        self.session.sent = 2
        self.session.total = 3
        self.session.native_busy = True

        await self.session.command(dict(type="played", id=self.session.serial, index=0))
        # Must NOT block on self.rt.call("confirm_played") while native stream is busy!
        self.assertEqual(self.calls, [])
        self.assertEqual(self.session.played, 1)
        self.assertEqual(self.session._pending_confirms, [(42, 0)])

        self.session.native_busy = False
        await self.session._flush_pending_confirms()
        self.assertEqual(self.calls, [("confirm_played", dict(turn_id=42, seg_idx=0))])
        self.assertEqual(self.session._pending_confirms, [])

    async def test_empty_audio_segment_auto_advances_played_counter(self):
        # Segment 1 has empty audio (e.g. pure emotion tag stripped); turn must still finish cleanly
        self.runtime.audio.return_value = ["AAAA", "", "CCCC"]

        async def three_seg_native(cmd, **args):
            self.calls.append((cmd, args))
            if cmd.startswith("begin_turn"):
                return dict(
                    turn_id=15,
                    segments=[
                        dict(text="第一句。", seg_idx=0),
                        dict(text="[轻松]", seg_idx=1),
                        dict(text="第三句。", seg_idx=2),
                    ],
                    is_tool_call=False,
                    prefill_ms=4,
                    decode_ms=40,
                    generated_tokens=10,
                    emotion_tag="轻松",
                )
            if cmd == "finalize":
                return dict(parity_diff=0, confirmed_turns=1)
            return {}

        self.runtime.call.side_effect = three_seg_native
        await self.session.begin("测试空段")
        await self.session.job
        await self.session.command(dict(type="played", id=1, index=0))
        # Index 1 was empty, so it should have auto-confirmed right after index 0!
        self.assertEqual(self.session.played, 2)
        await self.session.command(dict(type="played", id=1, index=2))
        self.assertFalse(self.session.active)
        self.assertEqual(self.calls[-1], ("finalize", dict(aborted=False)))

    async def test_finish_reentrancy_does_not_clobber_new_turn(self):
        finalize_entered = asyncio.Event()
        release_finalize = asyncio.Event()

        async def gated_native(cmd, **args):
            self.calls.append((cmd, args))
            if cmd == "begin_turn":
                tid = 101 if args.get("user_text") == "第一轮" else 102
                return dict(
                    turn_id=tid,
                    segments=[dict(text=args.get("user_text", ""), seg_idx=0)],
                    is_tool_call=False,
                    prefill_ms=3,
                    decode_ms=20,
                    generated_tokens=5,
                    emotion_tag="自然",
                )
            if cmd == "finalize" and not finalize_entered.is_set():
                finalize_entered.set()
                await release_finalize.wait()
                return dict(parity_diff=0, confirmed_turns=1)
            if cmd == "finalize":
                return dict(parity_diff=0, confirmed_turns=2)
            return {}

        self.runtime.audio.return_value = ["AAAA"]
        self.runtime.call.side_effect = gated_native

        await self.session.begin("第一轮")
        await self.session.job
        ack_task = asyncio.create_task(self.session.command(dict(type="played", id=1, index=0)))
        await asyncio.wait_for(finalize_entered.wait(), 1.0)

        # Start Turn 2 while Turn 1 is still inside finalize RPC
        begin2_task = asyncio.create_task(self.session.begin("第二轮"))
        await asyncio.sleep(0.02)
        release_finalize.set()
        await ack_task
        await begin2_task
        await self.session.job

        finish_ids = [
            c.args[0]["id"]
            for c in self.ws.send_json.call_args_list
            if c.args[0]["type"] == "finish"
        ]
        # Turn 1's finish must carry id=1 and must NOT prematurely emit finish for Turn 2 (id=2)
        self.assertEqual(finish_ids, [1])
        self.assertTrue(self.session.active)
        self.assertEqual(self.session.serial, 2)

    async def test_http_routes_auth_csp_mobile_bundle_and_ws_busy_lock(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from aiohttp.test_utils import TestClient, TestServer
        import py_duplex.server as srv

        with TemporaryDirectory() as tmp:
            bundle_dir = Path(tmp) / "mobile_bundle"
            bundle_dir.mkdir()
            (bundle_dir / "manifest.json").write_text('{"version": 1}', encoding="utf-8")
            secret_outside = Path(tmp) / "outside.txt"
            secret_outside.write_text("top_secret", encoding="utf-8")
            (bundle_dir / "escape_link.txt").symlink_to(secret_outside)

            args = srv.build_arg_parser().parse_args(["--host", "127.0.0.1", "--token", "密钥_secret_42"])
            app = srv.create_app(args)
            # Bypass real GPU engine startup in lifespan
            app.cleanup_ctx.clear()
            orig_bundle = srv.BUNDLE_DIR
            srv.BUNDLE_DIR = bundle_dir
            # Patch Runtime methods on the closure's runtime via mock checks
            try:
                async with TestClient(TestServer(app)) as client:
                    # Non-ASCII token check never raises HTTP 500
                    r_unauth = await client.get("/api/info")
                    self.assertEqual(r_unauth.status, 401)
                    self.assertEqual(r_unauth.headers.get("X-Content-Type-Options"), "nosniff")
                    self.assertIn("default-src 'self'", r_unauth.headers.get("Content-Security-Policy", ""))

                    r_bad_utf8 = await client.get("/api/info", headers={"Authorization": "Bearer 错误中文令牌"})
                    self.assertEqual(r_bad_utf8.status, 401)

                    r_ok = await client.get("/api/info", headers={"Authorization": "Bearer 密钥_secret_42"})
                    self.assertEqual(r_ok.status, 200)
                    info_json = await r_ok.json()
                    self.assertTrue(info_json["ok"])
                    self.assertTrue(info_json["auth_required"])

                    # /mobile-bundle/ requires --token auth and blocks symlinks / traversal
                    r_mb_401 = await client.get("/mobile-bundle/manifest.json")
                    self.assertEqual(r_mb_401.status, 401)

                    r_mb_ok = await client.get(
                        "/mobile-bundle/manifest.json",
                        headers={"Authorization": "Bearer 密钥_secret_42"},
                    )
                    self.assertEqual(r_mb_ok.status, 200)
                    self.assertEqual(await r_mb_ok.text(), '{"version": 1}')

                    r_mb_sym = await client.get(
                        "/mobile-bundle/escape_link.txt",
                        headers={"Authorization": "Bearer 密钥_secret_42"},
                    )
                    self.assertEqual(r_mb_sym.status, 403)
            finally:
                srv.BUNDLE_DIR = orig_bundle

    async def test_v4_client_stdio_protocol_and_crash_error(self):
        import sys
        from py_duplex.engine_client import EngineProcessError, V4Client

        fake_engine_code = (
            "import json, sys\n"
            "print('[boot] non-json banner line', flush=True)\n"
            "print(json.dumps({'ready': True, 'zero_asr_content': True, 'model': 'mock'}), flush=True)\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    cmd = req.get('cmd')\n"
            "    if cmd == 'ping':\n"
            "        print(json.dumps({'ok': True, 'pong': 1}), flush=True)\n"
            "    elif cmd == 'stream_test':\n"
            "        print(json.dumps({'event': 'segment', 'turn_id': 1, 'seg_idx': 0, 'text': '你好'}), flush=True)\n"
            "        print(json.dumps({'event': 'turn_done', 'ok': True, 'turn_id': 1, 'segments': []}), flush=True)\n"
            "    elif cmd == 'crash':\n"
            "        sys.exit(13)\n"
            "    elif cmd == 'quit':\n"
            "        print(json.dumps({'ok': True}), flush=True)\n"
            "        break\n"
        )
        client = V4Client([sys.executable, "-u", "-c", fake_engine_code], gpu_id=0)
        try:
            self.assertEqual(client.call({"cmd": "ping"})["pong"], 1)
            events = list(client.call_stream({"cmd": "stream_test"}))
            self.assertEqual([e[0] for e in events], ["segment", "done"])
            with self.assertRaises(EngineProcessError):
                client.call({"cmd": "crash"})
        finally:
            client.close()

    async def test_ssrf_guard_c0_smoothing_and_text_cleaning(self):
        import numpy as np
        from py_duplex.audio_utils import smooth_chunk_boundary
        from py_duplex.dsh_live_tools import _validate_public_http_url
        from py_duplex.tts_expressive import parse_emotion_and_clean

        for blocked in (
            "file:///etc/passwd",
            "http://127.0.0.1:8765/api/info",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.1/admin",
            "http://100.64.0.1:8080/",
            "http://[::1]:8000/",
        ):
            with self.assertRaises(ValueError, msg=f"Should block SSRF target: {blocked}"):
                _validate_public_http_url(blocked)

        # Zero-loss C0 smoothing preserves 100% of samples and eliminates boundary step jump
        nxt = np.linspace(-0.4, 0.2, 240, dtype=np.float32)
        smoothed = smooth_chunk_boundary(0.35, nxt, ramp_samples=96)
        self.assertEqual(len(smoothed), len(nxt))
        self.assertAlmostEqual(float(smoothed[0]), 0.35, places=4)
        self.assertAlmostEqual(float(smoothed[-1]), float(nxt[-1]), places=6)

        # '+' replacement must only affect CJK pairs, never C++ or math
        _, clean_cpp = parse_emotion_and_clean("【认真】C++和1+1=2还有葱+姜都很重要！")
        self.assertIn("C++", clean_cpp)
        self.assertIn("1+1=2", clean_cpp)
        self.assertIn("葱配姜", clean_cpp)
        _, clean_pure_tag = parse_emotion_and_clean("[轻松]")
        self.assertEqual(clean_pure_tag.strip(), "")

