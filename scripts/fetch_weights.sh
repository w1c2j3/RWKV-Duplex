#!/usr/bin/env bash
# Copy only the assets listed in the V3 manifest.
set -euo pipefail
cd "$(dirname "$0")/.."
server="${1:-rwkv@100.64.0.34}"
base="${2:-/tmp/rwkv-speechchat-mi250}"
transfer="${TRANSFER:-rsync}"
dry="${DRY_RUN:-0}"
tts=Qwen3-TTS-12Hz-1.7B-Base

fetch() {
    local src="$server:$base/$1" dst="model_weights/$2" path file
    local -a sources=() opts=(-rt --partial --info=progress2)
    while read -r hash path; do
        [[ ${path%/*} == "$dst" ]] || continue
        file=${path##*/}
        [[ $# == 2 || $file == "$3" ]] || continue
        sources+=("$src/$file")
    done < weights.sha256
    if (( ! ${#sources[@]} )); then echo "No manifest entries for $dst" >&2; exit 1; fi
    if [[ $dry != 1 ]]; then mkdir -p "$dst"; fi
    case "$transfer" in
        rsync)
            if [[ $dry == 1 ]]; then opts+=(-n --stats --mkpath); fi
            rsync "${opts[@]}" "${sources[@]}" "$dst/"
            ;;
        scp)
            if [[ $dry == 1 ]]; then
                printf 'mkdir -p %q\n' "$dst"
                printf '%q ' scp "${sources[@]}" "$dst/"
                printf '\n'
            else
                scp "${sources[@]}" "$dst/"
            fi
            ;;
        *) echo "Use TRANSFER=scp or TRANSFER=rsync" >&2; exit 2 ;;
    esac
}

fetch models llm
fetch "models/$tts" "tts/$tts"
fetch "models/$tts/speech_tokenizer" "tts/$tts/speech_tokenizer"
fetch app/models/sensevoice_enc_12p5hz asr/sensevoice sensevoice_encoder_512.safetensors
fetch app/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 asr/sensevoice tokens.txt
fetch app/models/datasets/cn_ref_candidates/march7th voices/march7th
if [[ $dry != 1 ]]; then sha256sum -c weights.sha256; fi
