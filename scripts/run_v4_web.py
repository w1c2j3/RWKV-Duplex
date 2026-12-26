#!/usr/bin/env python3
"""Compatibility entrypoint for the unified RWKV-Duplex Full-Duplex server (`py_duplex.server`)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from py_duplex.audio_utils import FRAME_BYTES  # noqa: E402,F401
from py_duplex.engine_client import EngineProcessError  # noqa: E402,F401
from py_duplex.server import (  # noqa: E402,F401
    MAX_FRAMES,
    Runtime,
    Session,
    _check_request_auth,
    build_arg_parser,
    create_app,
    run_server,
)
from py_duplex.voices import VOICE_PERSONAS, build_persona_system_prompt  # noqa: E402,F401

if __name__ == "__main__":
    raise SystemExit(run_server())
