# RWKV-SpeechChat Lightning Architecture (12.5 Hz Native Full-Duplex)

This document defines the C++20 / CUDA architecture for the **All-RWKV7 + `rwkv_lightning_cuda`** 12.5 Hz frame-locked full-duplex speech-to-speech runtime, modeled after *NemotronLabs VoiceChat* (arXiv:2609.21967v2) and adapted to exploit RWKV-7's strict $O(1)$ recurrent state.

---

## 1. Why RWKV-7 G1l + `rwkv_lightning_cuda` Fits 12.5 Hz Native Full-Duplex

At a fixed 12.5 Hz frame rate (one step every **80 ms**), a 10-minute conversation spans **7,500 frames**.
- Attention-based backbones must grow or slide a KV-cache across thousands of frames, causing memory growth and latency jitter.
- **RWKV-7 G1l** compresses all acoustic, conversational, and tool history into a **fixed-size recurrent state** (`O(1)` memory and compute per 80 ms step).
- Linking **`rwkv_lightning_cuda` in-process** (rather than HTTP/SSE) enables zero-copy GPU tensor handoff across Perception, Thinker, and Talker on a single `cudaStream_t`, with W8A16 linear quantization and native MiSS/LoRA adapters.

---

## 2. End-to-End 12.5 Hz Dataflow

Every **80 ms** tick consumes `1280` input samples (`16 kHz`) and emits `1920` output samples (`24 kHz`):

```text
Mic (16 kHz, 10 ms chunks)
  │
  ▼
[WebRTC AEC3] ◀─────────────────────────────── Speaker Render Reference (24 kHz -> 16 kHz)
  │ (1280 echo-cancelled samples / 80 ms)
  ▼
[Cache-Aware Streaming Fast Conformer (TRT / ORT C++)] ──▶ Optional Aux RNN-T user transcript
  │ audio_embed[t] in FP16 on GPU ([D_thinker] after Audio Adapter)
  ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ CUDA Kernel: launch_modality_fusion_ln0 (Single-Block Fused FP32 LN0)   │
│ x_in = LN0( alpha * audio_embed[t]                                       │
│           + beta  * emb_raw[prev_text_token]                             │
│           + gamma * emb_raw[prev_tool_token] )                           │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ RWKV-7 G1l Thinker (rwkv_lightning_cuda in-process, W8A16 + MiSS PEFT)  │
│ state_{t-1} ──────────────────────────────────────────────────▶ state_t  │
│ Outputs on GPU: d_hidden_out (after ln_out), text_logits, tool_logits   │
└──────────────────────────┬───────────────────────────────┬───────────────┘
                           │                               │
                           ▼                               ▼
                 Text Token y_t                  Tool Token f_t
         (<duplex_sil>/<agent_bos>/             (<tool_pad>/<tool_bos>/
            text / <agent_eos>)                   JSON / <tool_eos>)
                           │                               │
                           │                               ▼
                           │                     [Thread 3: ToolRuntime]
                           │                     (Async execution; pushes
                           │                      result tokens back to
                           │                      prev_tool_token queue)
                           ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ CUDA Kernel: launch_talker_cond_fusion                                   │
│ c_in = LN0_t( proj(d_hidden_out) + talker_emb[y_t] + sum_q code_emb[q] ) │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ RWKV-7 Native Talker (12L, D=1024) + Depth Head (4L, D=512)              │
│   ──▶ 8 Mimi RVQ codes / 80 ms ──▶ Mimi Causal Decoder (TRT C++)        │
└──────────────────────────────────┬───────────────────────────────────────┘
                                   │ 1920 samples @ 24 kHz
                                   ▼
                      [20 ms Cosine Fade-Out on <agent_eos>]
                                   │
                                   ▼
                         Speaker Out (24 kHz PCM)
```

---

## 3. Critical Architectural Invariants

### 3.1 Unfolded `blocks.0.ln0` & `emb.weight_raw`
Standard text-only `rwkv_lightning_cuda` loaders often **pre-fold** `blocks.0.ln0` into `emb.weight` at startup for speed.
**This MUST be disabled in duplex mode (`keep_ln0_unfolded: true`).**
Because modality fusion sums continuous audio embeddings with token embeddings *before* `blocks.0.ln0`:
$$x_0 = \text{LayerNorm}_{\text{ln0}}\big(\alpha \cdot e_{\text{audio}, t} + \beta \cdot E_{\text{raw}}[y_{t-1}] + \gamma \cdot E_{\text{raw}}[f_{t-1}]\big)$$
If $E_{\text{raw}}$ were pre-normalized by `ln0`, adding `e_audio` afterward and either skipping or re-applying `ln0` would break training-inference parity. The `launch_modality_fusion_ln0` CUDA kernel fuses the weighted lookup-and-sum with FP32 `ln0` in a single block with zero intermediate global memory writes.

### 3.2 Zero-Resize Vocabulary Control Tokens (`65530..65535`)
RWKV World vocabulary (`rwkv_vocab_v20230424.txt`) defines IDs `1..65529` while model embedding/head matrices are padded to `65536` for CUDA GEMM alignment. We map all 6 duplex control tokens into `65530..65535` (see `config/duplex_12_5hz.yaml`), preserving 65536 alignment and W8A16 quantization tiling.

### 3.3 Unified All-RWKV7 Talker + Mimi Codec
Instead of bridging different tokenizers to an external TTS model (e.g. Nemotron tokenizer vs RWKV World tokenizer), the Talker is a lightweight **RWKV-7 (12 layers, `D=1024`) + Depth Head (4 layers, `D=512`)** sharing the exact same RWKV World 65536 tokenizer and `rwkv_lightning_cuda` runtime. It directly consumes the Thinker's `d_hidden_out` + sampled `y_t` and predicts **8 Mimi RVQ codes** (`codebook_size = 2048`) per 80 ms frame, decoded to `24 kHz` PCM (`1920` samples/frame).

---

## 4. Three-Thread Runtime Model & Latency Budget

| Thread | Responsibility | Synchronization |
| :--- | :--- | :--- |
| **Thread 1 (Audio I/O)** | Captures 10 ms mic frames (`160` samples @ 16 kHz), runs WebRTC AEC3 against speaker render reference, pushes `1280`-sample frames into `capture_ring_`; pulls `1920`-sample frames from `playback_ring_` for speaker output. | Lock-free `SpscRingBuffer<float>` |
| **Thread 2 (12.5 Hz GPU Engine)** | Pops `1280` samples, executes `Perception -> ModalityFusion -> Thinker -> Talker -> Mimi` on a single `cudaStream_t`, feeds `tool_token` to `ToolRuntime`, drains 1 injected tool result token (if available) for the next tick, pushes `1920` samples to `playback_ring_`. | Single `cudaStream_t` + `SpscRingBuffer` + `ToolRuntime` lock-free/mutex queue |
| **Thread 3 (Async Tool Worker)** | Accumulates `f_t` between `<tool_bos>` and `<tool_eos>`, executes the registered tool out-of-band while the Thinker continues speaking on-hold text on Channel 1, and enqueues tokenized tool results back to Thread 2. | `std::mutex` + `std::condition_variable` + bounded SPSC/atomic queue |

### Per-Frame Compute Budget (< 80 ms hard ceiling)
- Fast Conformer streaming frame (TRT FP16): `~2–4 ms`
- `launch_modality_fusion_ln0` CUDA kernel: `< 0.05 ms`
- RWKV-7 G1l Thinker single step (`rwkv_lightning_cuda` W8A16): `~2–4 ms` (2.9B) / `~5–8 ms` (7.2B)
- RWKV-7 Talker + Depth Head + Mimi Decoder: `~8–14 ms`
- **Target total compute**: `~13–26 ms` per `80 ms` frame (`RTF < 0.35`).

### Barge-In & Smooth Audio Cutoff
When the user interrupts and the Thinker emits `<agent_eos>` (or `<duplex_sil>` during active speech), the Talker does **not** hard-truncate the waveform. Instead, `apply_cosine_fade_out` smoothly ramps the first **20 ms** (`480` samples @ 24 kHz) of the transition frame with $\frac{1}{2}(1 + \cos(\pi i / N))$ and zeroes the remaining `1440` samples to prevent audible clicks.
