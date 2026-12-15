#!/usr/bin/env python3
"""Single-session WebSocket microphone server for the V3 deployment."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_duplex.lightning_duplex_engine import PyTorchLightningDuplexEngine

WEB_DIR = Path(__file__).with_name("web")


def build_app(engine: PyTorchLightningDuplexEngine) -> FastAPI:
    app = FastAPI()
    busy = asyncio.Lock()
    app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")

    @app.get("/")
    async def index():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/audio")
    async def ws_audio(ws: WebSocket):
        if busy.locked():
            await ws.accept()
            await ws.close(code=1013, reason="Session busy")
            return
        await busy.acquire()
        try:
            await ws.accept()
            engine.reset_tuning()
            await asyncio.to_thread(engine.reset)
            ui = ws.query_params.get("ui") == "1"
            if ui:
                await ws.send_json({"ready": True})
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if "text" in msg and msg["text"]:
                    data = json.loads(msg["text"])
                    if ui and data.get("cmd") == "tune":
                        tuning = engine.configure(data.get("settings"))
                        await ws.send_json({"tuning": tuning, "search": engine.enable_search})
                    elif data.get("cmd") == "reset":
                        await asyncio.to_thread(engine.reset)
                        if ui:
                            await ws.send_json({"reset": True})
                    elif data.get("cmd") == "interrupt":
                        engine.interrupt()
                        await ws.send_json({"interrupted": True})
                elif "bytes" in msg and msg["bytes"]:
                    raw = msg["bytes"]
                    if len(raw) != 1280 * 4:
                        continue
                    pcm_in = np.frombuffer(raw, dtype=np.float32)
                    meta, pcm_out = await asyncio.to_thread(engine.step_frame_80ms, pcm_in)
                    if ui or meta["text"] or meta["fade_out"] or meta.get("asr") is not None:
                        await ws.send_text(json.dumps(meta, ensure_ascii=False))
                    await ws.send_bytes(pcm_out.astype(np.float32, copy=False).tobytes())
        except WebSocketDisconnect:
            pass
        finally:
            try:
                engine.interrupt()
            finally:
                busy.release()

    return app


async def serve_voice(app, host, port, tls_port, cert, key):
    # Share one event loop, model and session lock across both listeners.
    class LocalServer(uvicorn.Server):
        def capture_signals(self):
            return nullcontext()  # The HTTPS listener handles process signals.

    local = LocalServer(uvicorn.Config(app, host="127.0.0.1", port=port))
    remote = uvicorn.Server(uvicorn.Config(
        app, host=host, port=tls_port, ssl_certfile=cert, ssl_keyfile=key,
    ))
    task = asyncio.create_task(local.serve())
    try:
        await remote.serve()
    finally:
        local.should_exit = True
        await task


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18765)
    ap.add_argument("--rwkv-base-url", default="http://127.0.0.1:18430/v1")
    ap.add_argument("--no-search", action="store_true", default=os.environ.get("NO_SEARCH") == "1")
    args = ap.parse_args()
    tls_port = int(os.getenv("WEB_TLS_PORT", "0"))
    cert, key = os.getenv("WEB_TLS_CERT"), os.getenv("WEB_TLS_KEY")
    if tls_port and not (cert and key):
        ap.error("WEB_TLS_PORT requires WEB_TLS_CERT and WEB_TLS_KEY")
    eng = PyTorchLightningDuplexEngine(
        enable_search=not args.no_search, rwkv_base_url=args.rwkv_base_url,
    )
    try:
        app = build_app(eng)
        if tls_port:
            asyncio.run(serve_voice(app, args.host, args.port, tls_port, cert, key))
        else:
            uvicorn.run(app, host=args.host, port=args.port)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
