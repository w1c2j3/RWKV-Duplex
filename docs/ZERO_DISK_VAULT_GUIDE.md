# 共享 GPU 服务器训练防窃密方案：公私钥信封 + 内存流式解密（零硬盘明文）

> **适用场景**：在多人共用 / 租用的 GPU 训练服务器上训练私有数据集或私密微调权重，防止硬盘拷贝、同账号/多用户窥探、命令历史与环境变量泄露、以及训后残留文件被窃取，同时兼顾服务器本地磁盘紧张的问题。

---

## 一、核心设计原则（四条铁律）

1. **私钥永不离本地**：非对称私钥（RSA-4096，带随机高熵口令加密保护）只保存在本地可信机器（`chmod 600`），**绝对不上传到任何 GPU 服务器**；服务器上最多只出现公钥（只能加密，无法解密）。
2. **服务器物理硬盘零明文（甚至零密文长驻）**：
   * 原始样本（音频/图片/文本）永不上服务器，全部在本地打包加密成紧凑的二进制加密分片；
   * 加密分片只按**滚动窗口**暂存在服务器纯内存盘 `/dev/shm`（`tmpfs`, `chmod 700`），**不落物理 SSD**，训练结束或异常退出自动清零删除。
3. **训练进程内存按样本即时解密**：
   * 不做“先解压缩到 `/tmp` 再训”的传统做法；
   * 启动训练时，本地私钥解出本次会话的对称密钥 **DEK**，通过 **SSH 加密通道的 `stdin` (`--key-fd 0`)** 一次性写入训练进程锁页内存（`mlock`），**不走命令行参数 `argv`、不走环境变量 `env`、不写任何文件**；
   * 进程启动即调用 `prctl(PR_SET_DUMPABLE, 0)` 禁止普通进程 `ptrace` 调试与 core dump；
   * 每读 1 条样本（~百 KB）直接在进程内存用 **AES-256-GCM** 解密 $\rightarrow$ 送入 GPU 显存 $\rightarrow$ 立刻调用 `OPENSSL_cleanse()` 擦除 CPU 明文缓冲。
4. **训练产物（Checkpoint）也零硬盘明文落盘**：
   * 保存权重时，只在 `/dev/shm` 私有 `0700` 目录瞬时写入内存 $\rightarrow$ 立刻读取并用服务器上的**公钥**加密成 `.pth.enc`（`RSA-4096-OAEP + AES-256-GCM`）$\rightarrow$ 立刻覆写清零并删除 `/dev/shm` 临时副本；
   * 加密权重通过 `rsync` 自动拉回本地并删除远端副本，仅本地持有私钥可解密。

---

## 二、密码学结构（信封加密 Envelope Encryption）

```text
[本地可信机器：唯一持有 private.pem + .passphrase]
  │
  ├─ 1. 打包数据后，为每个分片随机生成 256-bit DEK + 96-bit base_nonce
  ├─ 2. 逐样本 AES-256-GCM 认证加密（支持 O(1) 随机 seek 乱序训练）：
  │       nonce_i = base_nonce XOR uint64_le(sample_index)
  │       AAD_i   = MAGIC (8B) || uint64_le(sample_index)  // 防篡改、防样本调包
  ├─ 3. 用 RSA-4096-OAEP-SHA256 公钥包裹 DEK -> 写入加密分片头部 (512B)
  │
  ▼ (rsync over SSH -> 仅传密文分片 + public.pem 到远端 /dev/shm)
[远端 GPU 服务器：无私钥、无明文、无物理盘残留]
  ├─ /dev/shm/.dpx_<rand>/  (chmod 700, tmpfs 纯内存盘)
  │    ├─ shard_0.enc ...   (AES-256-GCM 密文)
  │    └─ public.pem        (仅公钥，只能加密输出权重)
  │
  ├─ 本地脚本仅拉取 512B wrapped_dek -> 本地解出 DEK -> 经 SSH stdin 喂入进程内存
  ├─ 训练进程 (prctl PR_SET_DUMPABLE=0, KeyRing mlock):
  │    ├─ 按 sha256(wrapped_dek) 匹配内存 DEK
  │    ├─ 每步解密单条样本 -> 送 GPU -> OPENSSL_cleanse 擦除明文缓冲
  │    └─ 存盘时用 public.pem 生成新随机 DEK 加密权重 -> 仅输出 ckpt.pth.enc
  │
  └─ 每批训完 / 退出 / Ctrl-C -> 自动拉回 .pth.enc 并 rm -rf /dev/shm/.dpx_<rand>
```

---

## 三、格式规范（支持随机读取 + 防篡改）

### 1. 随机访问加密分片（`.duplex.enc` / `RWKVDPE1`）
| 字段 | 大小 | 说明 |
| :--- | :---: | :--- |
| `magic` | 8 B | 固定 `"RWKVDPE1"` |
| `version`, `meta...`, `wrapped_dek_len` | 16 B | 版本与样本维度元信息 |
| `num_samples`, `index_offset` | 16 B | 样本数与尾部索引偏移 |
| `base_nonce` + `reserved` | 24 B | 96-bit 随机基础 Nonce |
| `wrapped_dek` | 512 B | RSA-4096-OAEP-SHA256 加密后的 32B DEK |
| `sample[0..N-1]` | 变长 | 每条为 `ciphertext + gcm_tag(16B)`，带独立 `nonce_i` 与 `AAD_i` |
| 尾部索引 | `12*N` B | `offsets[N] (uint64)` + `cipher_lens[N] (uint32)`，支持 $O(1)$ 随机采样 |

### 2. 公钥加密权重（`.pth.enc` / `RWKVPWE1`）
* 头部：`magic("RWKVPWE1")` + `version(1)` + `wrapped_dek_len(512)` + `plaintext_size` + `nonce(12B)` + `wrapped_dek(512B)`
* 主体：`AES-256-GCM(ciphertext)` + `gcm_tag(16B)`（AAD 绑定 `magic || plaintext_size`）

### 3. SSH `stdin` 一次性密钥包（`DKR1`）
* 格式：`"DKR1"(4B) || count(uint32) || count * (sha256(wrapped_dek)[32B] || dek[32B])`
* 优势：支持任意多训练/验证分片自动按哈希匹配，不依赖文件名，永不出现在 `ps aux`、`/proc/<pid>/environ` 或 `.bash_history`。

---

## 四、落地收益与诚实的安全边界

### 能 100% 防住的风险
* 共享服务器其他用户翻看目录或拷走硬盘文件；
* 同账号多人登录时顺手复制训练数据或训好的权重；
* `ps aux` / `/proc/<pid>/cmdline` / `environ` / shell 历史泄露密码或密钥；
* 训练结束后磁盘残余文件、swap 交换分区或 core dump 泄露明文；
* 数据或权重在传输/存储中被篡改或替换（GCM 1 bit 篡改即报错中止）；
* 服务器物理盘空间紧张（借助 `/dev/shm` 滚动分片窗口，物理 SSD 0 字节数据占用）。

### 安全边界（必须如实了解）
* **无法对抗具备恶意意图且实时在线监控的宿主机 `root` 管理员**：在 Linux 下，如果对方拥有宿主机 `root` 权限，且在你训练正在运行的瞬间主动对你的进程做内核级内存转储或 GPU 显存劫持，任何纯软件加密（非硬件机密计算 TEE / NVIDIA H100 Confidential Computing）在理论上都无法绝对免疫。
* 不过本方案已经把窃取门槛从「一条 `cp` 命令」拉高到「必须在线实时逆向运行中的内存」，且训练一停止服务器零痕迹，对绝大多数共享服务器/外包算力防剽窃场景已经达到软件层天花板。

---

## 五、迁移到任意 PyTorch / Python 训练项目的简易改造法

如果你的朋友用的是 **PyTorch / Python** 而不是 C++，同样可以 1:1 复刻这套架构（约 150 行代码）：
1. 本地用 `openssl` 或 `cryptography` 库生成 RSA-4096 密钥对，把数据集按样本或按小 shard（如 WebDataset `.tar` / `.npz` / `.pt`）用 `AESGCM` 加密；
2. 远端 Python `Dataset.__getitem__()` 直接在内存里调用 `AESGCM(dek).decrypt(nonce_i, cipher, aad)` $\rightarrow$ `io.BytesIO` 还原成 Tensor，绝不写磁盘；
3. 启动脚本在本地解出 DEK，通过 `ssh host python train.py --key-fd 0` 把密钥从 `stdin` 喂入进程，再用 `ctypes` 调用 `libc.prctl(PR_SET_DUMPABLE, 0)`；
4. 保存 `torch.save(state_dict, bio)` 直接写到 `io.BytesIO()` 内存缓冲，用公钥加密成 `.pt.enc` 落盘并 `rsync` 回本地。
