"""PyTorch RWKV-Lightning Hybrid Full-Duplex SpeechChat Package.

Architecture:
  - Perception : Streaming 12.5Hz GPU SenseVoice-Small (240ms sliding lookahead + Emotion + Soft-Semantic Bridge)
  - Core Brain : RWKV-Vibe/rwkv_lightning (`RWKV_x070` FP16 / GemLite A16W8_INT8 / A16W8_FP8 / A16W4_HQQ_INT)
                 Plug-and-play across 2.9B (local 16GB) and 7.2B (4x4090 / quantized)!
  - Retrieval  : Non-blocking Async Full-Duplex Web Search & Live Weather (`Open-Meteo` + `Wikipedia zh` + `DDG`)
  - TTS        : Expressive Multi-Emotion ZipVoice-Distill 24kHz (5 studio Nahida emotion references + full-sentence arcs)
"""
