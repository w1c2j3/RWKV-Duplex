"""FastAPI WebRTC signaling server and browser UI host."""

from __future__ import annotations

import argparse
import logging
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rwkv_duplex.config import AppConfig, repo_root
from rwkv_duplex.core.rwkv_backend import RWKVBackend, create_rwkv_backend
from rwkv_duplex.server.webrtc_session import WebRTCSession

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rwkv_duplex.server")


class OfferRequest(BaseModel):
    sdp: str
    type: str = "offer"


def create_app(config: AppConfig | None = None) -> FastAPI:
    cfg = config or AppConfig.load()
    sessions: dict[str, WebRTCSession] = {}
    state_holder: dict[str, RWKVBackend] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info("Loading RWKV backend (%s)...", cfg.rwkv.backend)
        backend = create_rwkv_backend(cfg.rwkv)
        state_holder["backend"] = backend
        info = backend.info
        logger.info(
            "Loaded %s | L=%d C=%d V=%d state=%.2f MB/slot",
            backend.name,
            info.num_layers,
            info.hidden_size,
            info.vocab_size,
            info.total_state_bytes / (1024 * 1024),
        )
        try:
            yield
        finally:
            for sid, sess in list(sessions.items()):
                await sess.close()
                sessions.pop(sid, None)
            backend.close()

    app = FastAPI(title="RWKV-Full-Duplex", version="0.1.0", lifespan=lifespan)

    web_dir = repo_root() / "web"
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        index_html = web_dir / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="web/index.html not found")
        return FileResponse(str(index_html))

    @app.get("/api/health")
    async def health() -> dict[str, object]:
        backend = state_holder.get("backend")
        if backend is None:
            return {"status": "initializing"}
        info = backend.info
        vram = backend.vram_info_mb()
        return {
            "status": "ok",
            "backend": backend.name,
            "num_layers": info.num_layers,
            "hidden_size": info.hidden_size,
            "vocab_size": info.vocab_size,
            "state_bytes": info.total_state_bytes,
            "active_sessions": len(sessions),
            "vram_used_mb": round(vram[0], 1) if vram else None,
            "vram_total_mb": round(vram[1], 1) if vram else None,
        }

    @app.post("/api/offer")
    async def webrtc_offer(req: OfferRequest) -> dict[str, str]:
        backend = state_holder.get("backend")
        if backend is None:
            raise HTTPException(status_code=503, detail="RWKV backend not ready")
        sid = uuid.uuid4().hex[:12]
        session = WebRTCSession(sid, cfg, backend)
        sessions[sid] = session
        try:
            return await session.accept_offer(req.sdp, req.type)
        except Exception as exc:
            sessions.pop(sid, None)
            await session.close()
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.delete("/api/sessions/{session_id}")
    async def close_session(session_id: str) -> dict[str, bool]:
        sess = sessions.pop(session_id, None)
        if sess is not None:
            await sess.close()
            return {"closed": True}
        return {"closed": False}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="RWKV-Full-Duplex WebRTC Server")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--model", type=str, default=None, help="Override RWKV model path (.rwkvq / .pth)")
    parser.add_argument("--vocab", type=str, default=None, help="Override RWKV vocabulary path")
    parser.add_argument("--bridge-lib", type=str, default=None, help="Override native bridge .dll/.so path")
    parser.add_argument("--bundle-dir", type=str, default=None, help="Override Phase 2 local_bundle directory")
    parser.add_argument("--host", type=str, default=None, help="Override bind host")
    parser.add_argument("--port", type=int, default=None, help="Override bind port")
    parser.add_argument("--ssl-certfile", help="HTTPS certificate chain (PEM)")
    parser.add_argument("--ssl-keyfile", help="HTTPS private key (PEM)")
    parser.add_argument(
        "--mock", action="store_true", help="Run with MockRWKVBackend (no GPU required)"
    )
    args = parser.parse_args()
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("--ssl-certfile and --ssl-keyfile must be provided together")

    cfg = AppConfig.load(args.config)
    if args.mock:
        cfg.rwkv.backend = "mock"
    if args.model:
        cfg.rwkv.model_path = args.model
    if args.vocab:
        cfg.rwkv.vocab_path = args.vocab
    if args.bridge_lib:
        cfg.rwkv.dll_path = args.bridge_lib
    if args.bundle_dir:
        cfg.duplex.phase2_bundle_dir = args.bundle_dir
    if args.host:
        cfg.server.host = args.host
    if args.port:
        cfg.server.port = args.port

    app = create_app(cfg)
    uvicorn.run(
        app,
        host=cfg.server.host,
        port=cfg.server.port,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
    )


if __name__ == "__main__":
    main()
