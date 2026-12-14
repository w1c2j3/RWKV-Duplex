# Pure-RWKV 2.0 · 100% 纯种 RWKV-7 12.5 Hz 原生全双工独立工作区

> **完全隔离于已交付的 `v3` 模块化版本！**
> - 已验收可用的 `v3` 模块化版本已推送备份至远端分支 **`origin/backup/v3-mi250-modular`** 与标签 **`v3-mi250-modular-20261211`**，且本机 `py_duplex/`、`dist/rwkv7-2p9b-zh-v3-mi250-release.tar.gz` 及 `mi250-2:/tmp/rwkv-speechchat-mi250` 均保持 100% 原封不动。
> - **一键回退至 `v3`**：`git checkout v3-mi250-modular-20261211`（零损耗、秒级回退）。

---

## 1. 纯种 RWKV 2.0 三模型架构（全链路严格 $O(1)$ 状态）

| 序号 | 器官 | 代码文件 | 参数量（BF16） | 核心职责 |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **RWKV-7 Ear（耳朵）** | `models/rwkv7_ear.py` | 57.5M（8L, D=768, ~0.12 GB） | 因果 8× 下采样 + 8 层因果 RWKV-7，Stage 0 蒸馏替代 SenseVoice Transformer |
| **2** | **Dual-Clock Thinker（大脑）** | `models/dual_clock_thinker.py` | 2.9B（5.5 GB） | 继承 `v3` 无损 BF16；Clock A（12.5 Hz 听觉打断/短附和）+ Clock B（`ear=0` 满速 148 tok/s 突发 `<think>` / `<tool_call>`） |
| **3** | **Dual-Delay Talker + 4L RWKV Depth（声带）** | `models/dual_delay_talker.py` | ~0.5B（~1.0 GB） | `acoustic_delay=2`（160 ms 预告）+ `q=0` 提前 1 帧交错延迟 + 4 层纯 RWKV-7 Depth Head + 3 秒零样本状态锁三月七音色 |

---

## 2. 中文数据集目录（`pure_rwkv_v2/data_raw/`，实测 102.04 GB / ~640+ 小时）

| 数据集 | 存放路径 | 体量 | 用途阶段 |
| :--- | :--- | :---: | :--- |
| **AISHELL-1**（复用本机软链） | `data_raw/aishell1_178h` | 14.50 GB / 178h | Stage 0 & Stage 1 听觉对齐 |
| **MagicData-RAMC**（复用本机软链） | `data_raw/magicdata_ramc_180h` | 14.41 GB / 180h | Stage 0 & Stage 1 自然中文口语 |
| **SmoothConv 2ch（全部 5 个双声道子集，3,276 文件）** | `data_raw/smoothconv_2ch_130h` | 40.89 GB / ~130h | Stage 2 真人双声道中文全双工 |
| **DuplexConv 精选多领域分片（Edu + none_Edu）** | `data_raw/duplexconv_curated` | 14.48 GB / ~60–80h | Stage 2 跨领域中文全双工 |
| **AISHELL-3（OpenSLR #93）** | `data_raw/aishell3_85h` | 17.75 GB / 85h | Stage 3A 218 人高保真普通话声学底座 |
| **`v3` 认证纯中文脚本 + 三月七干声参考** | `data_raw/train_v3_zh.jsonl.gz` + `march7th_refs/` | 9,604 条 / ~10 MB | Stage 1/2 25% 文本回放 + Stage 3B 三月七音色精调 |

补拉 / 续传数据命令：
```bash
python3 pure_rwkv_v2/data/download_datasets.py --only all --workers 12
```

---

## 3. 直接运行命令（开箱即用，独立于 `v3`）

```bash
# 1. 全架构单元测试（因果性、流式一致性、双时钟打断、Dual-Delay + 4L RWKV Depth）
.venv-export/bin/python pure_rwkv_v2/tests/test_pure_rwkv_v2.py

# 2. 一键环境、模型与数据清单自检
.venv-export/bin/python pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py --mode self_check

# 3. 直接跑本地已编译纯 RWKV C++/CUDA 引擎（WAV -> 24kHz WAV 端到端测试）
.venv-export/bin/python pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py \
  --mode cpp_wav --in-wav /path/to/user_16k.wav --out-wav /tmp/pure_rwkv_out.wav

# 4. 启动纯 RWKV 独立实时网页麦克风实验台（端口 18888，与 v3 18765 完全隔离）
.venv-export/bin/python pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py \
  --mode live_web --port 18888
```
