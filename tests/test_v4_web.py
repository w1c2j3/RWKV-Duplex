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
