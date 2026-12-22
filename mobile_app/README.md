# RWKV-7 全双工语音 App (Android / iOS 双模客户端)

支持 **云端 / 局域网 GPU 全双工模式** 与 **手机本地完全离线模式 (`rwkv_mobile_flutter` + 高通 QNN HTP NPU / llama.cpp)** 一键切换，专为一加 15 (Snapdragon 8 Elite Gen 5 / SM8850 / Hexagon HTP v81) 及现代旗舰手机优化。

## 核心特性

1. **云端 / 局域网全双工模式 (`CloudDuplexEngine`)**
   - 原生硬件 AEC 回声消除 + 降噪 + AGC（Android `VOICE_COMMUNICATION` + `AcousticEchoCanceler`，iOS `VoiceProcessingIO`）。
   - 80 ms PCM16 流式上行 + 24 kHz 低延迟 `AudioTrack` 流式播放 + 30 ms 余弦淡出无爆音打断（Zero-Pop Barge-in）。
   - 完整同步服务端 `S_ctrl` 五分类决策头（礼貌压音 `0.65×`、瞬时打断与 `S_confirmed` 回滚）、内置 8 角色动漫画风声线及对应人设 Prompt（无用户上传入口）。
   - 支持局域网 IP、Tailscale 异地组网或公网 `wss://` + Bearer Token 鉴权。

2. **本地完全离线模式 (`LocalDuplexEngine`)**
   - 集成 `RWKV-APP/rwkv_mobile_flutter` 预编译 `arm64-v8a` `librwkv_mobile.so`（支持高通 QNN HTP v81 NPU 与 `llama.cpp` GGUF）。
   - 启动时自动识别本机 SoC、HTP 架构、内存与硬件 AEC 状态。
   - 内置「从局域网一键同步离线包」功能，自动拉取 `/mobile-bundle/manifest.json` 并逐文件校验 SHA-256（包含 3 个端侧 ONNX 投影/控制头、8 角色 24kHz 锚点声线、SenseVoice INT8、ZipVoice INT8 与 RWKV 词表）。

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
  --ssh-host mi250-1 \
  --tts-backend qwen --tts-size 0.6B \
  --tts-model models/Qwen3-TTS-12Hz-0.6B-Anime8/best \
  --voice march7th
```

打开手机 App 右上角 **「设置」**，填入电脑局域网地址（例如 `http://192.168.x.x:8765`），点击 **「一键测试连接」** 确认状态后返回主界面点击通话按钮即可直接对话！

### 3. 开启完全离线本地模式
1. 在 App 设置页点击 **「从局域网一键同步离线基础包 (537 MB)」**（自动同步词表、8 角色声线锚点、投影器 ONNX、SenseVoice/ZipVoice INT8 并校验 SHA-256）。
2. 将 RWKV-7 1.5B 的移动端权重（通用 `.gguf` 或高通 SM8850 QNN `.so`）推送至手机目录：
   ```bash
   adb push rwkv7-g1-1.5b-Q4_K_M.gguf /sdcard/Android/data/com.rwkv.duplex.rwkv_duplex_app/files/rwkv_models/
   ```
3. 顶部切换至 **「本地」** 模式即可在飞行模式下完全离线运行。

## 开发与重新编译

```bash
cd mobile_app
# 拉取 rwkv_mobile_flutter 预编译原生库（如首次克隆仓库）
git clone --depth 1 -b dev https://github.com/RWKV-APP/rwkv_mobile_flutter.git packages/rwkv_mobile_flutter
python3 packages/rwkv_mobile_flutter/tools/fetch_native_libraries.py --platform android

flutter pub get
flutter test
flutter build apk --release --target-platform android-arm64
```
