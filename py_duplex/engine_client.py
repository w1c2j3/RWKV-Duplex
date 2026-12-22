"""Persistent JSON-stdio client for the native C++/HIP/CUDA `duplex_v4_cli` engine."""
from __future__ import annotations

import json
import os
import subprocess
from typing import Any, Dict, Iterator, List, Tuple


class V4Client:
    """Thread-affine persistent RPC & streaming client to `duplex_v4_cli --mode serve-stdio`."""

    def __init__(self, cmd: List[str], gpu_id: int) -> None:
        print(f"[v4] Starting {cmd[0]} on GPU {gpu_id}", flush=True)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu_id),
            HIP_VISIBLE_DEVICES=str(gpu_id),
            RWKV_HIP_ADAPTER_OPT="1",
        )
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        self.ready_info: Dict[str, Any] = {}
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"V4 engine exited before ready (exit {self.proc.wait()})")
            line = line.strip()
            if line.startswith("{"):
                obj = json.loads(line)
                if obj.get("ready"):
                    if not obj.get("zero_asr_content"):
                        self.close()
                        raise RuntimeError("Engine started without the Stage B projector")
                    self.ready_info = obj
                    print(f"[v4] READY: {obj}", flush=True)
                    break

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.lstrip().startswith("{"):
                response = json.loads(line)
                if "error" in response:
                    raise RuntimeError(response["error"])
                return response
        raise RuntimeError(f"V4 engine closed unexpectedly (exit {self.proc.wait()})")

    def call_stream(self, payload: Dict[str, Any]) -> Iterator[Tuple[str, Dict[str, Any]]]:
        """Streams `('segment', ev)` live during C++ decode, ending with `('done', resp)`."""
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req = dict(payload, stream=True)
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            if not line.lstrip().startswith("{"):
                continue
            obj = json.loads(line)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            if obj.get("event") == "segment":
                yield ("segment", obj)
                continue
            yield ("done", obj)
            return
        raise RuntimeError(f"V4 engine closed unexpectedly (exit {self.proc.wait()})")

    def close(self) -> None:
        try:
            self.call({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
