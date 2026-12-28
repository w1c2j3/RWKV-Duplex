# RWKV-7 全双工语音 App (Android / iOS 双模客户端)

支持 **云端 / 局域网 GPU 零转写全双工模式 (`Zero-ASR S_ctrl`)** 与 **手机端侧完全离线级联模式 (`SenseVoice INT8 + RWKV-7 + ZipVoice INT8`)** 一键切换，专为一加 15 (Snapdragon 8 Elite Gen 5 / SM8850 / Hexagon HTP v81) 及现代 Android / iOS 旗舰手机优化。

## 双模架构对比与核心特性

1. **云端 / 局域网零转写全双工模式 (`CloudDuplexEngine`)**
   - **原生硬件 AEC 回声消除 + 降噪 + AGC**：Android `VOICE_COMMUNICATION` + 共享 `audioSessionId` `AcousticEchoCanceler` + 蓝牙/USB/有线耳机 `setCommunicationDevice` 热插拔；iOS `AVAudioSession(.voiceChat)` + `VoiceProcessingIO`。
   - **80 ms (2560-byte) 严格分帧流式上行 + 24 kHz 低延迟播放**：静音时保持零填充静音帧上行以立即触发服务端句末判定；支持 25 ms 无爆音硬件音量淡出打断（Zero-Pop Barge-in）与帧位置精确对齐的 `"played"` 播报确认。
   - **Zero-ASR `S_ctrl` 五分类神经网络决策头**：端到端同步服务端 `IDLE / SPEAK / KEEP / BACKCH / BARGE` 概率遥测、礼貌压音 `0.65×`、瞬时打断与 `S_confirmed` 状态回滚。
   - 支持局域网 IP、Tailscale 异地组网或公网 `wss://` + `Authorization: Bearer` 请求头鉴权（不在 WebSocket URL 查询串暴露密钥），并针对 `1013` 占线状态码提供明确提示。

2. **本地完全离线语音级联模式 (`LocalDuplexEngine`)**
   - **真实端侧离线全语音闭环 (`sherpa_onnx` 后台 Isolate + `rwkv_mobile_flutter`)**：
     - **端侧自适应 `Energy-VAD`**：3 帧（240 ms）预卷环形缓冲保护句首辅音，支持双工对话中 `0.65×` 礼貌压音、持续说话即时打断并无缝衔接新一句录音；遥测面板真实展示实测 SNR 置信度与 VAD 耗时（与云端 `Zero-ASR S_ctrl` 明确区分）。
     - **离线语音识别 (`SenseVoice-Small INT8`)**：句末静音收敛后在后台 Isolate 解码 16 kHz PCM 并开启逆文本正则化（ITN），过滤过短杂音片段（`< 240 ms`）。
     - **端侧口语推理 (`RWKV-7 1.5B`)**：集成 `RWKV-APP/rwkv_mobile_flutter` `arm64-v8a` 原生引擎，自动将 `libQnnHtp.so` / `libQnnHtpV81Skel.so` 等高通 QNN 运行库部署至运行时目录；若当前设备未打包 QNN 运行库或 NPU 加载失败，自动无感回退至通用 `.gguf` (`llama.cpp`) 权重。
     - **离线 8 角色零样本语音合成 (`ZipVoice-Distill INT8`)**：基于有序异步子句队列（`_ttsQueue`）与 `voices_anime8/` 24 kHz 角色干声锚点进行零样本克隆合成，确保全部子句音频完整入队播放且支持打断时严格维护对话历史奇偶配对（仅保留已确认播报的子句）。
   - **原子化局域网离线包同步**：严格校验 `manifest.json` 相对路径防穿越，采用 `.part` 临时文件流式下载 + 单遍流式 SHA-256 校验 + 20 秒分块空闲超时 + 一键「取消同步」，全部文件校验通过后最后原子写入 `manifest.json`。

## 快速上手（一加 15 实机测试）

### 1. 安装 APK 到一加 15
一加 15 打开 **设置 -> 关于本机 -> 版本信息 -> 连续点击版本号 7 次** 开启开发者模式，打开 **USB 调试** 连接电脑：

```bash
adb devices
adb install -r mobile_app/build/app/outputs/flutter-apk/app-release.apk
```

### 2. 启动云端 / 局域网服务端
在电脑或服务器上启动 `scripts/run_v4_web.py`（绑定 `0.0.0.0` 允许手机连接，可选 `--token`）：

```bash
.venv-export/bin/python -m scripts.run_v4_web \
  --host 0.0.0.0 --port 8765 \
  --ssh-host <remote-gpu-host> \
  --tts-backend qwen --tts-size 0.6B \
  --tts-model models/Qwen3-TTS-12Hz-0.6B-Anime8/best \
  --voice march7th
```

打开手机 App 右上角 **「设置」**，填入电脑局域网地址（例如 `http://192.168.x.x:8765`），点击 **「一键测试连接」** 确认状态后返回主界面点击通话按钮即可直接对话！

### 3. 开启完全离线本地模式
1. 在 App 设置页点击 **「从局域网一键同步离线基础包」**（原子下载并流式校验词表、8 角色声线锚点、投影器 ONNX、SenseVoice INT8 与 ZipVoice INT8）。
2. 将 RWKV-7 1.5B 的移动端权重（通用 `.gguf` 或高通 SM8850 QNN `.so`，以及可选 `qnn_libs/libQnn*.so`）推送至手机目录：
   ```bash
   adb push rwkv7-g1-1.5b-Q4_K_M.gguf /sdcard/Android/data/com.rwkv.duplex.rwkv_duplex_app/files/rwkv_models/
   ```
3. 顶部切换至 **「本地」** 模式，开启飞行模式即可直接用麦克风进行完全离线的 8 角色双向语音对话。

## 开发与验证

```bash
cd mobile_app
# 拉取 rwkv_mobile_flutter 预编译原生库（如首次克隆仓库）
git clone --depth 1 -b dev https://github.com/RWKV-APP/rwkv_mobile_flutter.git packages/rwkv_mobile_flutter
python3 packages/rwkv_mobile_flutter/tools/fetch_native_libraries.py --platform android

PUB_HOSTED_URL=https://pub.dev flutter pub get
flutter analyze --no-pub
flutter test --no-pub -r expanded
flutter build apk --release --target-platform android-arm64
```
