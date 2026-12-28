# Official ICASSP 2026 `HumDial-FDBench` Evaluation Suite for RWKV-Duplex

This directory provides a **100% strictly causal streaming inference runner** and **zero-modification official evaluation driver** for the ICASSP 2026 Full-Duplex Spoken Dialogue Challenge benchmark [**HumDial-FDBench**](https://github.com/ASLP-lab/HumDial-FDBench) (`arXiv:2604.21406`, Chinese track `cn_test_nondev`).

## Fairness & Causality Guarantees ("服众" Protocol)

1. **Zero Modification to Official Evaluation Code**:
   - Imports and invokes the unmodified official modules directly from `ASLP-lab/HumDial-FDBench/Full-Duplex_Interaction/evaluation/**`:
     - ASR & word timestamps: FunASR `paraformer-zh` (`v2.0.4`) + `fsmn-vad` (`v2.0.4`) (`evaluation/get_transcript/infer_cn.py`)
     - Interruption timing: `Silero-VAD` (`silero-vad==6.0.0`, `torch==2.8.0`, `USER_MERGE_GAP=0.6`, `MODEL_MERGE_GAP=0.5`, `evaluation/interruption/get_timing.py`)
     - First Response Delay: official `compute_first_response_delay*.py` across all 9 scenarios
     - Deterministic Rejection Rates: official `Pause_Handling/compute_rejection_rate.py` and `Third-party_Speech_before/compute_rejection_rate_before.py`
     - Two-step `Speech_Directe_at_Others`: official `prepare_for_eval_first.py` + FunASR + `second_step/eval.py`
     - LLM Judge: official `deepseek-chat` (`https://api.deepseek.com`) with unmodified `./evaluation/instruction/behavior.txt`
2. **Strictly Causal Frame-by-Frame Audio Streaming**:
   - Input 16 kHz WAVs are fed sequentially in 80 ms (`1280`-sample) chunks (`0..T`) with **zero future lookahead**.
   - Actual live GPU compute latencies (`time.perf_counter()`) of `S_ctrl` (`step`), `S_content` (`begin_turn_audio`), and `AssistantSynth` (`Qwen3-TTS-12Hz-0.6B-Anime8`) are projected onto the 24 kHz output timeline (`1:1` equal duration to input WAV).
   - Past emitted speaker samples are immutable; barge-in applies a 20 ms cosine fade-out starting strictly at `t_barge + ctrl_ms`, cancels unplayed future TTS chunks, confirms only already-heard segments, and rolls back `S_confirmed` via `finalize(aborted=True)`.

## Quick Reproduction

```bash
# 1. Stage isolated evaluation workdir from official Humdial-Track2-Test.zip (`test/cn_test_nondev`)
python3 benchmarks/humdial_fdbench/prepare_workdir.py \
  --raw-dir /path/to/cn_test_nondev \
  --out-dir /path/to/run_dir/data \
  --start-idx 0 --max-per-dir 15

# 2. Run strictly causal RWKV-Duplex (1.5B W8A16 Zero-ASR + Qwen3-TTS-0.6B-Anime8) streaming inference
.venv-export/bin/python benchmarks/humdial_fdbench/infer_rwkv_duplex.py \
  --data-dir /path/to/run_dir/data \
  --custom-prompt-file benchmarks/humdial_fdbench/prompt_duplex_cn_v2.txt \
  --offline-voice-direct --max-think-tokens 120 \
  --commit-partial-seg0 --guard-late-state \
  --barge-rms-gate 0.0175 --barge-rel-rms 0.62 \
  --max-tokens 320 --temperature 0.35 \
  --tc-fast 0.52 --tc-confirm 0.34 --min-tc-sil 0.28 \
  --max-pause-timeout 1.75 --quiet-timeout-frames 23 \
  --bc-s1 4.3 --bc-s2 3.4 --bc-s3 1.9 --barge-thresh 0.58

# 3. Run zero-modification official HumDial-FDBench evaluator
export DEEPSEEK_API_KEY="your_deepseek_api_key"
/path/to/.venv-eval/bin/python benchmarks/humdial_fdbench/run_official_eval.py \
  --official-root /path/to/HumDial-FDBench/Full-Duplex_Interaction \
  --data-dir /path/to/run_dir/data
```
