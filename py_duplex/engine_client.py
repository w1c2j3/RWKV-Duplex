"""Persistent JSON-stdio client for the native C++/HIP/CUDA `duplex_v4_cli` engine."""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
from typing import Any, Dict, Iterator, List, Tuple


class EngineProcessError(RuntimeError):
    """Raised when the native `duplex_v4_cli` subprocess exits unexpectedly or breaks its stdio pipe."""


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
        try:
            while True:
                try:
                    line = self.proc.stdout.readline()
                except OSError as exc:
                    raise EngineProcessError(
                        f"V4 engine stdout read failed during startup (returncode={self.proc.poll()}): {exc}"
                    ) from exc
                if not line:
                    rc = self._wait_returncode()
                    raise EngineProcessError(f"V4 engine exited before ready (returncode={rc})")
                line = line.strip()
                if line.startswith("{"):
                    obj = json.loads(line)
                    if obj.get("ready"):
                        if not obj.get("zero_asr_content"):
                            raise RuntimeError("Engine started without the Stage B projector")
                        self.ready_info = obj
                        print(f"[v4] READY: {obj}", flush=True)
                        break
        except BaseException:
            self._force_terminate()
            raise

    def _wait_returncode(self, timeout: float = 1.0) -> Any:
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return self.proc.poll()

    def _force_terminate(self) -> None:
        if getattr(self, "proc", None) is None:
            return
        with contextlib.suppress(Exception):
            if self.proc.stdin:
                self.proc.stdin.close()
        if self.proc.poll() is None:
            with contextlib.suppress(Exception):
                self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(Exception):
                    self.proc.kill()
                with contextlib.suppress(Exception):
                    self.proc.wait(timeout=2)
        with contextlib.suppress(Exception):
            if self.proc.stdout:
                self.proc.stdout.close()

    def call(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if self.proc.poll() is not None:
            raise EngineProcessError(
                f"V4 engine is not running (returncode={self.proc.returncode})"
            )
        try:
            self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            for line in self.proc.stdout:
                if line.lstrip().startswith("{"):
                    response = json.loads(line)
                    if "error" in response:
                        raise RuntimeError(response["error"])
                    return response
        except (BrokenPipeError, OSError) as exc:
            rc = self._wait_returncode(0.5)
            raise EngineProcessError(
                f"V4 engine pipe failed during '{payload.get('cmd', '')}' (returncode={rc}): {exc}"
            ) from exc
        rc = self._wait_returncode(1.0)
        raise EngineProcessError(
            f"V4 engine closed unexpectedly during '{payload.get('cmd', '')}' (returncode={rc})"
        )

    def call_stream(self, payload: Dict[str, Any]) -> Iterator[Tuple[str, Dict[str, Any]]]:
        """Streams `('segment', ev)` live during C++ decode, ending with `('done', resp)`."""
        assert self.proc.stdin is not None and self.proc.stdout is not None
        if self.proc.poll() is not None:
            raise EngineProcessError(
                f"V4 engine is not running (returncode={self.proc.returncode})"
            )
        req = dict(payload, stream=True)
        try:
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
        except (BrokenPipeError, OSError) as exc:
            rc = self._wait_returncode(0.5)
            raise EngineProcessError(
                f"V4 engine pipe failed during streaming '{payload.get('cmd', '')}' (returncode={rc}): {exc}"
            ) from exc
        rc = self._wait_returncode(1.0)
        raise EngineProcessError(
            f"V4 engine closed unexpectedly during streaming '{payload.get('cmd', '')}' (returncode={rc})"
        )

    def close(self) -> None:
        if getattr(self, "proc", None) is None:
            return
        if self.proc.poll() is None:
            with contextlib.suppress(Exception):
                if self.proc.stdin:
                    self.proc.stdin.write('{"cmd":"quit"}\n')
                    self.proc.stdin.flush()
                    self.proc.stdin.close()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._force_terminate()
                return
        with contextlib.suppress(Exception):
            if self.proc.stdin:
                self.proc.stdin.close()
        with contextlib.suppress(Exception):
            if self.proc.stdout:
                self.proc.stdout.close()
