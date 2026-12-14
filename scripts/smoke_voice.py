"""Feed a local speech recording to the running WebSocket and check the response."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from websockets.sync.client import connect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:18765/ws/audio")
    parser.add_argument("--wav", type=Path, default=Path(__file__).resolve().parents[1] /
                        "models/datasets/cn_ref_candidates/march7th/m7_09_442.wav")
    args = parser.parse_args()
    wav, sr = sf.read(args.wav, dtype="float32", always_2d=True)
    pcm = resample_poly(wav.mean(axis=1), 16000, sr).astype("<f4")
    pcm = np.pad(pcm, (0, 40 * 16000 + (-len(pcm)) % 1280))
    voiced = chars = 0
    with connect(args.url, proxy=None) as ws:
        for frame in pcm.reshape(-1, 1280):
            start = time.monotonic()
            ws.send(frame.tobytes())
            reply = ws.recv(timeout=30)
            while isinstance(reply, str):
                chars += len(json.loads(reply).get("text", ""))
                reply = ws.recv(timeout=30)
            out = np.frombuffer(reply, dtype="<f4")
            if len(out) != 1920 or not np.isfinite(out).all():
                raise RuntimeError("Invalid 24 kHz response frame")
            if np.abs(out).max() > 0.001:
                voiced += 1
            if chars and voiced >= 4:
                print(f"PASS: {chars} characters, {voiced} non-silent frames")
                return
            time.sleep(max(0, 0.08 - (time.monotonic() - start)))
    raise SystemExit(f"No complete response: {chars} characters, {voiced} non-silent frames")


if __name__ == "__main__":
    main()
