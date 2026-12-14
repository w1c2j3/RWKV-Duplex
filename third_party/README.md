# Third-Party Dependencies Layout

Place external C++ / CUDA / TensorRT dependencies under `third_party/` (git-ignored weights/engines stay out of version control):

1. **`third_party/rwkv_lightning_cuda/`**
   - Pure C++ / CUDA RWKV-7 runtime (`Alic-Li/rwkv_lightning_cuda`).
   - Required extension: implement `duplex::ILightningThinkerEngine` (see `cpp/include/duplex/lightning_bridge.hpp`) with:
     - `keep_ln0_unfolded = true` (retain `emb.weight_raw` and `blocks.0.ln0`)
     - `forward_duplex_step(...)` invoking `launch_modality_fusion_ln0` on the shared `cudaStream_t`
     - Exposing post-`ln_out` `d_hidden_out` + parallel `text_logits` and `tool_logits`
   - Enable CMake linkage with `-DWITH_RWKV_LIGHTNING_CUDA=ON`.

2. **`third_party/fast_conformer_trt/`**
   - TensorRT C++ or ONNX Runtime CUDA wrapper implementing `duplex::IPerceptionEncoder` (`cpp/include/duplex/perception_encoder.hpp`) for NVIDIA NeMo Cache-Aware Streaming Fast Conformer (`12.5 Hz`, `att_context_size=[70, 0]`).

3. **`third_party/mimi_trt/`**
   - TensorRT C++ wrapper for Kyutai Mimi Causal Decoder (`12.5 Hz`, `8` RVQ codebooks -> `1920` PCM samples @ `24 kHz`), integrated into `duplex::IRwkvTalkerEngine`.

4. **`third_party/webrtc_aec3/`**
   - WebRTC AudioProcessing AEC3 module implementing `duplex::IAecProcessor` (`cpp/include/duplex/audio_frontend.hpp`) for `10 ms` echo-cancellation frames.
