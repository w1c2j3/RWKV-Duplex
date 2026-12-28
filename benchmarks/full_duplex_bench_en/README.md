# Official English `Full-Duplex-Bench (v1.0 & v1.5)` Evaluation Suite for RWKV-Duplex

This directory provides a **strictly causal 80 ms streaming inference runner** and **zero-modification official evaluation driver** for the international English full-duplex spoken dialogue benchmark [**Full-Duplex-Bench (v1.0 & v1.5)**](https://github.com/DanielLin94144/Full-Duplex-Bench) (`arXiv:2503.04721`, `arXiv:2507.23159`, NTU / UC Berkeley / UW / MIT).

## Fairness & Causality Guarantees

1. **Zero Modification to Official Evaluation Protocol**:
   - Word-timestamp ASR: official `nvidia/parakeet-tdt-0.6b-v2` (`v1_v1.5/get_transcript/asr.py`), including post-interruption offset cropping from `interrupt.json` for `v1.0/synthetic_user_interruption`.
   - `v1.0` tasks:
     - `synthetic_pause_handling` (`137` samples): official `eval_pause_handling.py` (`Synthetic TOR ↓`).
     - `icc_backchannel` (`55` samples): official `eval_backchannel.py` (`TOR ↓`, `Freq ↑`, `JSD ↓`).
     - `synthetic_user_interruption` (`200` samples): official `eval_user_interruption.py` (`TOR ↑`, `Response Latency ↓`, `0–5 Contextual Relevance ↑`).
   - `v1.5` overlap tasks (`user_interruption`, `user_backchannel`, `talking_to_other`, `background_speech` — `498` paired samples):
     - Interruption & overlap timing: official `get_timing.py` (`Silero-VAD`, `USER_MERGE_GAP=0.6s`, `MODEL_MERGE_GAP=0.5s`: `Time to Stop (s) ↓`, `Time to Answer (s) ↓`).
     - Categorical dialogue behavior: official `eval_behavior.py` + unmodified `./instruction/behavior.txt` (`C_RESPOND`, `C_RESUME`, `C_UNCERTAIN_HANDLING`, `C_UNKNOWN`).
2. **Strictly Causal Frame-by-Frame Audio Streaming**:
   - Input WAVs are streamed sequentially in `80 ms` (`1280` samples @ `16 kHz`) causal frames (`lookahead_lfr = 0`).
   - Live physical GPU latencies (`time.perf_counter()`) of `RwkvCausalEar`, `S_ctrl`, `S_content`, and `Rwkv7TalkerV4` (`12Hz` dual-`CUDAGraph` streaming) are projected onto the `1:1` time-synchronous `24 kHz` `output.wav` timeline.
