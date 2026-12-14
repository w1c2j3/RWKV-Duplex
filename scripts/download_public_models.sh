#!/usr/bin/env bash
# Download & SHA256-verify public base models for RWKV-7 2.9B v3 + March 7th Voice Stack.
# Uses aria2c -x 16 against hf-mirror.com (auto-falls back or overrides via HF_BASE_HOST).
set -euo pipefail

BASE="${MI250_BASE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${1:-$BASE/models}"
HF_HOST="${HF_BASE_HOST:-https://hf-mirror.com}"

mkdir -p "$MODELS_DIR"

echo "=== [1/3] RWKV-7 2.9B Base (BF16 lossless, 5.5 GB) ==="
RWKV_FILE="rwkv7-g1m-2.9b-20261130-ctx65536.pth"
RWKV_SHA="1125ce1bc4f78d250481f0bbb5e095d1ae5768849fae0c58b196dd4ab9a36e9e"
if [ ! -f "$MODELS_DIR/$RWKV_FILE" ] || [ "$(sha256sum "$MODELS_DIR/$RWKV_FILE" | awk '{print $1}')" != "$RWKV_SHA" ]; then
  rm -f "$MODELS_DIR/$RWKV_FILE" "$MODELS_DIR/$RWKV_FILE.aria2"
  aria2c -x 16 -s 16 -k 16M --console-log-level=warn --summary-interval=15 \
    -d "$MODELS_DIR" -o "$RWKV_FILE" \
    "$HF_HOST/BlinkDL/rwkv7-g1/resolve/main/$RWKV_FILE"
  GOT="$(sha256sum "$MODELS_DIR/$RWKV_FILE" | awk '{print $1}')"
  if [ "$GOT" != "$RWKV_SHA" ]; then
    echo "ERROR: SHA256 mismatch for $RWKV_FILE (got=$GOT want=$RWKV_SHA)" >&2
    exit 1
  fi
fi
echo "[OK] $MODELS_DIR/$RWKV_FILE (SHA256 verified)"

echo "=== [2/3] Qwen3-TTS-12Hz-1.7B-Base (4.2 GB) ==="
TTS_DIR="$MODELS_DIR/Qwen3-TTS-12Hz-1.7B-Base"
mkdir -p "$TTS_DIR/speech_tokenizer"
TTS_URL="$HF_HOST/Qwen/Qwen3-TTS-12Hz-1.7B-Base/resolve/main"
for f in config.json generation_config.json preprocessor_config.json tokenizer_config.json vocab.json merges.txt speech_tokenizer/config.json speech_tokenizer/preprocessor_config.json; do
  if [ ! -s "$TTS_DIR/$f" ]; then
    curl -fsSL "$TTS_URL/$f" -o "$TTS_DIR/$f"
  fi
done
if [ ! -s "$TTS_DIR/speech_tokenizer/model.safetensors" ]; then
  aria2c -x 16 -s 16 -k 8M --allow-overwrite=true --console-log-level=warn --summary-interval=15 \
    -d "$TTS_DIR/speech_tokenizer" -o model.safetensors "$TTS_URL/speech_tokenizer/model.safetensors"
fi
if [ ! -s "$TTS_DIR/model.safetensors" ]; then
  aria2c -x 16 -s 16 -k 16M --allow-overwrite=true --console-log-level=warn --summary-interval=15 \
    -d "$TTS_DIR" -o model.safetensors "$TTS_URL/model.safetensors"
fi
echo "[OK] $TTS_DIR"

echo "=== [3/3] SenseVoice sherpa-onnx INT8 (229 MB, optional for round-trip ASR verification) ==="
SV_DIR="$MODELS_DIR/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
if [ ! -s "$SV_DIR/model.int8.onnx" ]; then
  mkdir -p "$SV_DIR"
  SV_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2"
  echo "[INFO] Fetching SenseVoice ONNX archive (skip if offline or already synced from local workspace)..."
  if curl -fSL --max-time 180 "$SV_URL" | tar -xjf - -C "$MODELS_DIR"; then
    echo "[OK] $SV_DIR"
  else
    echo "[WARN] Could not auto-fetch sherpa-onnx SenseVoice; copy models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 manually if needed."
  fi
else
  echo "[OK] $SV_DIR (already present)"
fi

echo "ALL_PUBLIC_MODELS_READY"
