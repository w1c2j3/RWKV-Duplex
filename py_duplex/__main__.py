"""Unified CLI entrypoint: `python -m py_duplex [serve | voices | export-mobile]`."""
from __future__ import annotations

import sys


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args and not args[0].startswith("-") else "serve"
    rest = args[1:] if args and not args[0].startswith("-") else args

    if cmd in {"serve", "web", "run"}:
        from py_duplex.server import run_server

        return run_server(rest)

    if cmd == "voices":
        from py_duplex.voices import ANIME8_VOICES

        print(f"RWKV-Duplex Built-in Anime Voices ({len(ANIME8_VOICES)}):")
        for v in ANIME8_VOICES:
            print(f"  - {v.id:12s} | {v.name_zh} ({v.gender}) · {v.tag}")
        return 0

    if cmd == "export-mobile":
        from scripts.export_mobile_bundle import main as export_main

        return export_main(rest)

    print(
        "Usage: python -m py_duplex [serve|voices|export-mobile] [options]\n"
        "  serve          Start Full-Duplex Web & Mobile server (default)\n"
        "  voices         List built-in 8 anime voices\n"
        "  export-mobile  Export models/mobile_bundle/ ONNX + 8-voice pack",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
