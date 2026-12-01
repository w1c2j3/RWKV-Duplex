# Training & Weight Contract (12.5 Hz All-RWKV7 Native Full-Duplex)

This contract guarantees **exact numerical and semantic parity** between the Python training stack (PyTorch / FLA / RWKV-PEFT) and the C++20 / CUDA inference runtime (`rwkv_lightning_cuda`).

---

## 1. Special Control Token Table (Zero Vocab Resize)

All control tokens MUST reside in the unused padding slots `65530..65535` of the `65536` RWKV World vocabulary:

| ID | Symbol | Channel | Meaning |
| :--- | :--- | :--- | :--- |
| `65530` | `<\|duplex_sil\|>` | Text (`y_t`) | Remain silent in this 80 ms frame (listening / idle) |
| `65531` | `<\|agent_bos\|>` | Text (`y_t`) | Agent starts a turn / takes the conversational floor |
| `65532` | `<\|agent_eos\|>` | Text (`y_t`) | Agent completes a turn or yields due to user barge-in |
| `65533` | `<\|tool_pad\|>` | Tool (`f_t`) | Tool channel idle |
| `65534` | `<\|tool_bos\|>` | Tool (`f_t`) | Begin structured tool call payload |
| `65535` | `<\|tool_eos\|>` | Tool (`f_t`) | End structured tool call payload |

---

## 2. Three-Stage Training Curriculum

### Stage 1: Streaming Audio Pre-Alignment
- **Trainable**: `Cache-Aware Fast Conformer` (optional LoRA/unfreeze) + `Audio Adapter` (`encoder_dim=512 -> d_thinker`) + optional `Aux RNN-T` branch.
- **Frozen**: `RWKV7-G1l` Thinker.
- **Data**: Streaming ASR and single-turn SpeechQA aligned at 12.5 Hz (80 ms/frame, `att_context_size=[70, 0]`).
- **Goal**: Map 12.5 Hz causal acoustic frames directly into `emb.weight_raw` space of G1l.

### Stage 2: 12.5 Hz Native Full-Duplex SFT (Core Stage)
- **Trainable**: `Audio Adapter` + `RWKV7-G1l` (via **MiSS** adapters or full FT) + `fusion_weights` (`alpha_audio`, `beta_text`, `gamma_tool`) + control token rows (`65530..65535`) of `emb.weight_raw` & `head.weight`.
- **Data**: Frame-aligned 80 ms stereo conversations covering:
  1. Clean turn-taking & variable pause resilience (do not barge in on brief hesitations);
  2. Backchannel resilience (user says "uh-huh / 嗯 / 对" while agent continues speaking);
  3. True user barge-in (agent immediately emits `<|agent_eos|>` within 1–3 frames, clears speech, listens, and responds).
- **Loss Weighting (Critical)**: Because >70% of frames in duplex audio are `<|duplex_sil|>`, apply up-weighted cross-entropy loss (e.g. `5x–10x`) on transition tokens (`<|agent_bos|>`, `<|agent_eos|>`) and non-silent text tokens to prevent silent-collapse.

### Stage 3: Parallel Tool Calling + Unified RWKV-7 Talker
- **Thinker Tool Channel**:
  - Attach `tool_head.weight` (`[65536, D_thinker]` or shared tied head + lightweight projection) parallel to `head.weight`.
  - Train on synthetic/real duplex tool conversations: when a tool is invoked on `f_t` (`<|tool_bos|> ... <|tool_eos|>`), `y_t` simultaneously generates natural "on-hold" speech (*"Sure, let me check that for you..."*). Once tool execution completes, result tokens are fed back frame-by-frame via `prev_tool_token` (`gamma_tool = 0.5`).
- **Unified RWKV-7 Talker (`D=1024, L=12` + `Depth L=4, D=512`)**:
  - Conditioned at each 80 ms frame via:
    $$c_t = \text{LN0}_{\text{talker}}\big(W_{\text{proj}} h^{\text{thinker}}_t + E_{\text{talker}}[y_t] + \sum_{q=0}^{7} E_{\text{mimi}, q}[a_{t-1, q}]\big)$$
  - Trained with cross-entropy over the 8 Mimi RVQ codebooks (`codebook_size = 2048`) extracted from target `24 kHz` agent audio.

---

## 3. Precision & Weight Export Contract (`rwkv_lightning_cuda`)

| Module / Tensor | Training Precision | C++ Runtime Precision | Notes |
| :--- | :--- | :--- | :--- |
| `RWKV7-G1l` frozen linear weights | BF16 | **W8A16** | Quantized offline/on-load by `rwkv_lightning_cuda` |
| `MiSS` / `LoRA` PEFT weights | BF16 / FP16 | **FP16** | Dynamically mounted in `rwkv_lightning_cuda` |
| `emb.weight_raw`, `blocks.0.ln0.{weight,bias}` | FP32 / BF16 | **FP16** (`ln0` computed in FP32) | **MUST remain unfolded** (`keep_ln0_unfolded: true`) |
| `Audio Adapter`, `alpha/beta/gamma` | FP32 / BF16 | **FP16 / FP32** | Never quantize to INT8/W4 |
| `Talker` + `Depth Head` | BF16 | **FP16** (or W8A16 for linear layers) | `ln0` & `code_emb` stay FP16 |
| `Fast Conformer` & `Mimi Decoder` | FP32 / FP16 | **TensorRT FP16** | Static/cache-aware ONNX -> `.engine` |

---

## 4. Numerical Parity Check
Before deploying a trained checkpoint to C++, export a golden 10-frame test vector (`audio_embed`, `prev_text_token`, `prev_tool_token`, `fused_ln0_ref`, `hidden_ref`) from Python and assert:
- `launch_modality_fusion_ln0` vs FP64/FP32 Python reference: `max_abs_err < 2e-3` (FP16 output quantization floor).
- Thinker `d_hidden_out` single-step cosine similarity vs Python reference: `> 0.999` (FP16) / `> 0.995` (W8A16).
