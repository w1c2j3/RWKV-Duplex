# RWKV-Duplex

当前 main 收录 MI250 v3 级联语音项目。原始发布包的说明见 [app/README.md](app/README.md)，其中的性能数据对应旧环境。仅检出源码尚不能运行完整语音服务。

## 推理引擎

推理后端位于 `rwkv-lightning-v1.8.20`，使用 [rwkv_lightning_cuda](https://github.com/Alic-Li/rwkv_lightning_cuda) 的 Git submodule。在仓库根目录执行以下命令即可取回锁定版本。

```bash
git submodule update --init --recursive
git submodule status
```

本地有完整的上游仓库时，也可以离线初始化。

```bash
git -c protocol.file.allow=always \
    -c "url.$HOME/rwkv_lightning_cuda.insteadOf=https://github.com/Alic-Li/rwkv_lightning_cuda.git" \
    submodule update --init --recursive
```

父仓库记录具体提交。显式执行 `git submodule update --remote rwkv-lightning-v1.8.20` 才会跟进上游 main，测试后用 `git add rwkv-lightning-v1.8.20` 记录新版本。子模块使用独立工作区，外部仓库的未提交改动和 build 目录不会同步。

初次迁移锁定 1.8.20（`e218f9d`）。原快照（父仓库 `94833b5`）与上游 1.8.17（`40b29e9`）相比只缺 `docs/build.md`、`docs/build.zh-CN.md` 和 `tools/ci/build_release.py`。上游 main 已包含该提交。部署所需 CLI 参数和 batch completions 接口仍在，MI250 实机性能和数值一致性尚未复测。

## 语音链路审查

审查范围为 `94833b5` 的 app 和顶层脚本。另一个分支 `origin/pure-rwkv-v2` 含独立的 Ear、Thinker、Talker 实验，以下结论只针对 main。

[Web 入口](app/scripts/start_mi250_voice_demo.sh) 选择 SenseVoice → RWKV 文本服务 → Qwen3-TTS。浏览器可以同时录放，服务端按 80 ms 输入帧取出音频。正常情况下先等用户停顿，再提交整句文本，随后按生成的分句合成语音。检查了 v3 训练集全部 9,604 条记录，28,812 段只有 text、train 和可选的 end_target 字段。这份数据没有双声道时间对齐、重叠发言或逐帧听说决策监督。

### 阻塞运行的问题

1. [SenseVoice](app/py_duplex/sensevoice_bridge.py#L21) 和 [Tokenizer 导入链](app/train_py/run_local_hybrid_thinker.py#L46) 依赖缺失的 `app/train_py/models/`。根目录的 `models/` 忽略规则也匹配源码目录。另一个分支的 `train_py/models/sensevoice_encoder.py` 与发布清单哈希相符。恢复前还要核对其余依赖。清单中的 v3 adapter 和参考录音也未随仓库提供。
2. [远端初始化](app/py_duplex/lightning_duplex_engine.py#L155) 创建的是 `_remote_http`，但 [生成分派](app/py_duplex/lightning_duplex_engine.py#L1291) 和 [重置](app/py_duplex/lightning_duplex_engine.py#L467) 检查一直为 None 的 `_remote_client`。因此进入本地预填充，而远端模式没有本地模型。应统一使用实际 HTTP 会话，并在 reset 时更新请求头。
3. 顶层脚本强制使用 `/tmp/rwkv-speechchat-mi250`，子脚本的默认根目录也不一致。下载脚本将词表放在根目录 models 下，而 SenseVoice 默认在 app/models 下读取。应统一路径并在启动前验证文件是否齐全。

### 影响对话的行为

- [轮次控制](app/py_duplex/lightning_duplex_engine.py#L1204) 要求至少 3 次语义事件和 8 帧静音（640 ms）。用模拟感知和 TTS 调用实际 step_frame_80ms，2 次事件后输入 15 帧静音没有回复，第 3 次事件后再静音 8 帧才触发本地 worker。短回答可能并入下一句。
- 生成期间仍做感知，但打断前不累计语义事件和增量文本。打断主要看音量，默认连续 4 帧达到阈值就能触发，无法可靠区分附和与抢话。远端模式还会将空张量持续放入没有消费者的队列。应独立维护输入时间线，并只在需要软嵌入的模式下排队。
- [历史写入](app/py_duplex/lightning_duplex_engine.py#L870) 早于播放完成。中途打断时可能记入未听到的内容。[浏览器](app/scripts/live_pytorch_lightning_demo.py#L121) 只重置播放时间，没有取消已调度的音源。应按轮次取消旧音频，并按播放进度提交历史。
- [WebSocket](app/scripts/live_pytorch_lightning_demo.py#L157) 共用一个 engine，新连接会重置旧连接。单用户部署应拒绝第二个连接，多用户部署需隔离状态、生成任务和音频队列。

### 验收建议

[现有录测](app/scripts/run_mi250_voice_audition.py#L394) 在第一分句末尾人为做 40 ms 淡出。应通过真实 WebSocket 回放双轨音频，覆盖短答、附和、合成中抢话、播放中改口、背景噪声和双连接。记录用户停说到首个可听音频、打断起点到旧音频实际停止的 P50/P95，以及漏答、误打断和历史不一致次数。单帧计算耗时和文本首 token 时间不能替代这些指标。
