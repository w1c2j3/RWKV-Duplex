# 严苛零信任 GPU 服务器训练保密架构（Zero-Trust Vault v3）

> **单一最高保密等级（无任何降级回退模式）**：专为在不可信第三方 / 多人共享 GPU 服务器上训练私有语音数据集与私密微调权重设计。同时防御**同机用户/同 UID 窥探**、**宿主机 `root` 静态拷贝与在线显存逆向**，以及**恶意服务器利用模型权重反向 RCE 攻击本地私钥机**。

---

## 一、六条安全铁律

1. **双根密钥永不离本地**：
   * 非对称私钥 `~/.duplex_keys/private.pem`（RSA-4096，高熵口令保护）与 512-bit 代数混淆主密钥 `~/.duplex_keys/zero_trust_morph.key` **严格只存在于本地可信机器（`chmod 0600`）**；
   * 绝不通过任何文件、环境变量或远程 `stdin`（已彻底禁用远程迁移模式）进入服务器内存；服务器上所有原始音频特征提取、代数混淆与加密均在本地预处理完成后再上传。
2. **服务器零主密钥（Per-Record HKDF 在线流式子密钥）**：
   * 数据分片采用 `RWKVDPE2` 格式：分片头部的 32B 主密钥 `K_shard` 使用带显式域标签 `b"RWKVDPE2_SHARD_MASTER_V2"` 的 **RSA-4096-OAEP-SHA256** 包裹；
   * 训练时，本地 `LocalKeyOracle` 仅拉取远端 512B 加密头并在本地 `mlock` 内存解包，**`K_shard` 永不发往服务器**；仅按需通过 SSH 二进制管道派发单条样本一次性的 44B `(rec_key, rec_nonce)` HKDF-SHA256 子密钥，解密完单条记录后立即在可变 `bytearray` 上调用 `OPENSSL_cleanse` 原地擦除。
3. **严格的密码学域隔离与公钥 SPKI 指纹钉扎**：
   * 数据分片（`OAEP_LABEL_SHARD_V2`）与模型/Checkpoint（`OAEP_LABEL_CKPT_V2`）在 OpenSSL RSA-OAEP 层强制域分离，且 `LocalKeyOracle` 拒绝任何跨地域解包或未在本次会话白名单内注册的 `OP_UNWRAP_CKPT` 请求，彻底封死解密预言机攻击；
   * 远端所有加密操作均在进程内直调 `libcrypto`（零外部 `openssl` 子进程调用），并在加密前向 `LocalKeyOracle` 实时核验服务器 `public.pem` 的规范 `SubjectPublicKeyInfo` SHA-256 指纹，一旦服务器公钥被篡改立即熔断。
4. **零 `pickle` 安全张量容器（`RWKVSFT1` 封装于 `RWKVPWE2`），杜绝反向 RCE**：
   * 彻底废除 `torch.load(..., weights_only=False)`；服务器上所有基座模型（`.pth.enc`）与各阶段 Checkpoint 统一采用零 `pickle` 的二进制 `RWKVSFT1` 安全张量格式并加密为 `RWKVPWE2`；
   * `RWKVPWE2` 将全部 88 字节头部（含随机 `ckpt_uuid` 与阶段角色哈希 `sha256(role_tag)`，如 `thinker:s2`、`talker:s3b`）绑定进 AES-256-GCM `AAD`，阻断跨阶段降级与权重调包攻击。
5. **毫秒级进程加固与匿名 `socketpair`（零环境变量秘密）**：
   * DDP Worker 通过内联 C 级引导在 `execve` 后 **< 2 毫秒（早于 `import torch`）** 即设置 `RLIMIT_CORE = (0, 0)` 与 `prctl(PR_SET_DUMPABLE, 0)`；
   * 父子进程仅通过继承的匿名 `AF_UNIX` `socketpair()` (`--oracle-fd`) 通信，`/proc/<pid>/environ` 与 `/proc/net/unix` 零秘密、零可连接端点，并自动巡检 `/proc/swaps` 防止内存换出到物理盘。
6. **四空间解耦代数同构混淆 + 全词表 Dirichlet 同音分裂（对抗 `root` 显存转储）**：
   * **音频特征**：`GL(512)` 双 Haar 正交缩放变换 + 偏移 + 微差分隐私扰动，训后在本地解析折叠回 `AudioAdapter.{w1, b1}`；
   * **Mimi 8-RVQ 声学码本**：8 组独立 `S_2048` 密码学置换（锚定 `0 -> 0`），公开 Mimi 解码器输出 100% 白噪；
   * **全覆盖 Dirichlet 同音分裂词表（`65,536 -> 147,456`）**：全部 `65,536` 个原词均拥有 $m(v) \ge 2$ 个克隆槽位（零 `m=1` 单表代换词、零稀有词覆盖损失），配合连续随机 Dirichlet 权重 $\pi_{v,k}$ 与全局等方差 $\pi$-加权零和抖动（$\sum_k \pi_{v,k}\eta_{v,k} = 0$），使 `zt.homophonic_head_bias` 的 `147,456` 个偏置全部为互不相同的连续负浮点数，零聚类特征、零原词 `row_rms` 泄露；
   * **RWKV-7 四空间解耦规范变换**：将残差流通道 `cp_res`、全局 WKV Value/GroupNorm 通道 `cp_val`、**逐层独立**的 WKV Key/Receptance/Decay 通道 `cp_key_l` 与 FFN 隐层 `ffn_l` 彻底解耦，并吸收全部连续对角/`GL(r)` 缩放系数与 `ln0` 零空间行掩码，本地导出时零精度损失解析还原为标准 `65,536` 词表 BF16 C++ `.pth`。

---

## 二、专门针对「多人共用唯一 `rwkv` 账号」的零代码驻留 + 三明治 `ctime` 锁死架构

当服务器只有唯一的非 `root` 公共账号 `rwkv` 时，传统部署把 `train_py/` 放在 `/home/rwkv` 下会被同账号人员直接偷看源码或中途改写 `.py / .bashrc / .venv` 注入后门。为此本架构强制执行 **四重同 UID 物理隔离**：

1. **服务器硬盘零项目代码（Zero-Code-On-Server + `F_SEAL_WRITE` 内存封印）**：
   * 服务器 `/home/rwkv` 上**不需要、也不允许存放任何本项目代码**（彻底删除服务器上的 `train_py/`，且 `zero_trust_morph.py` 甚至不会进入内存传输包！）；
   * 启动时，本地工作站仅将最小服务端运行时（~45 KiB）通过 SSH 管道直接流式写入远端匿名内核 `memfd`，并调用 `fcntl(F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL)` 永久只读封印；
   * 所有启动参数均通过内存管道下发，服务器 `ps aux`（`/proc/<pid>/cmdline`）**零路径、零阶段名、零参数暴露**。
2. **SFTP 绕过 Shell 审计 + `/usr/bin/python3` (`root:root`) 三明治 `st_ctime_ns` 完整性锁**：
   * **第 1 次校验（开跑前）**：本地通过 OpenSSH `sftp`（`internal-sftp` 子系统，**完全不经过 `/bin/bash`，不触发 `~/.bashrc`**）拉取校验 `~/.bashrc`、`~/.profile`、`~/.zshenv`、`~/.ssh/rc`、`~/.ssh/authorized_keys`，并调用宿主机 `root:root` 所有的 `/usr/bin/python3 -I -S` 校验 `.venv` 中解释器、`torch / triton / fla / numpy` 全部 `.py / .so` 的 SHA-256 默克尔根与内核 `st_ctime_ns`；
   * **预加载锁死期（0 密钥下发）**：远端 Zygote 以 `-I -S` 模式启动（完全禁用 `site.py`、`*.pth`、`sitecustomize.py` 与 `~/.local`），在 `< 1ms` 内执行 `prctl(PR_SET_DUMPABLE, 0)`，将 `torch / triton / fla` 及 Triton 唯一宿主扩展 `cuda_utils.so` 一次性载入私有内存，**随即删除临时 `.so` 并永久焊死 `dlopen` 入口**。此期间本地 `LocalKeyOracle` 处于 `LOCKED` 锁死状态，**0 字节密钥发往服务器**；
   * **第 2 次三明治校验（解锁前）**：Zygote 载入完毕上报 `OP_ZYGOTE_READY` 后，本地**再次**通过 `sftp` + `/usr/bin/python3` 核验所有文件 `st_ctime_ns` 与 `st_ino` 未发生任何变化（非 `root` 的 `rwkv` 用户绝无可能伪造或回滚 Linux 内核 `st_ctime_ns`，即便用 `inotify` 瞬间掉包再还原也会被 100% 抓获熔断！），校验通过后 `LocalKeyOracle` 才解锁派发单样本子密钥。
3. **跨阶段零 `execve` 的 Pre-CUDA Zygote `os.fork()`（`0.000 ns` 零时间窗）**：
   * 从 Stage 1 到 Stage 3B 的所有 DDP GPU Worker 均直接由已锁定的内存 Zygote 通过 `os.fork()` 派生（不调用 `execve`）：子进程**从第 0 纳秒起直接继承 `PR_SET_DUMPABLE = 0`**（Linux 内核对同 `rwkv` 账号的其他进程拒绝一切 `ptrace`、`gdb`、`/proc/<pid>/mem` 与 `/proc/<pid>/fd` 访问），且全程**不再从 `/home/rwkv` 磁盘重读任何 `.py` 或 `.so` 文件**。

---

## 三、标准全链路操作流程（服务器零项目代码）

### 1. 本地生成密钥、混淆加密，并锁定远端干净 `.venv` 基线

```bash
# 1) 本地生成 RSA-4096 密钥对 (private.pem 与 zero_trust_morph.key 永不离本地)
python3 scripts/duplex_vault.py keygen --out-dir ~/.duplex_keys

# 2) (首次在确认远端 .venv 干净且已删除远端项目源码后) 在本地锁定远端 dotfiles + .venv SHA-256 基线
python3 -m train_py.crypto.pack_local_zerotrust lock-remote-env \
  --host rwkv-125 \
  --remote-python /home/rwkv/.venv-vc/bin/python \
  --env-lock ~/.duplex_keys/remote_env_lock.json

# 3) 本地对数据集分片做代数混淆 + RWKVDPE2 逐样本 HKDF 16KB 对齐随机填充加密
python3 -m train_py.crypto.pack_local_zerotrust pack-local \
  --morph-key ~/.duplex_keys/zero_trust_morph.key \
  --pubkey ~/.duplex_keys/public.pem \
  --in-shards models/datasets/local_plain_shards \
  --out-dir models/datasets/zt_dpe2_shards

# 4) 本地对基座模型做四空间规范混淆 + RWKVPWE2 零 pickle 加密（自动钉扎公钥 SPKI SHA-256）
python3 -m train_py.crypto.pack_local_zerotrust morph-model-local \
  --role thinker \
  --morph-key ~/.duplex_keys/zero_trust_morph.key \
  --pubkey ~/.duplex_keys/public.pem \
  --privkey ~/.duplex_keys/private.pem \
  --passin file:~/.duplex_keys/.passphrase \
  --in-pth models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
  --out-enc models/zt_morphed_v3/thinker_2.9b_zt.pth.enc

python3 -m train_py.crypto.pack_local_zerotrust morph-model-local \
  --role talker \
  --morph-key ~/.duplex_keys/zero_trust_morph.key \
  --pubkey ~/.duplex_keys/public.pem \
  --privkey ~/.duplex_keys/private.pem \
  --passin file:~/.duplex_keys/.passphrase \
  --in-pth models/rwkv7-g1d-0.4b-20260210-ctx8192.pth \
  --out-enc models/zt_morphed_v3/talker_0.4b_zt.pth.enc
```

### 2. 仅上传密文至远端 `/dev/shm` 或 `/home/rwkv/.zt_vault`，从本地流式注入封印内存 Zygote 启动训练

```bash
# 服务器上无需任何 train_py 代码！代码经 SSH 注入远端 F_SEAL_WRITE 匿名内存并经三明治 ctime 校验后才解锁密钥
python3 -m train_py.crypto.pack_local_zerotrust run-ssh-oracle \
  --host rwkv-125 \
  --privkey ~/.duplex_keys/private.pem \
  --passin file:~/.duplex_keys/.passphrase \
  --env-lock ~/.duplex_keys/remote_env_lock.json \
  --remote-python /home/rwkv/.venv-vc/bin/python \
  --remote-enc-paths "/dev/shm/rwkv_zt_vault,/home/rwkv/.zt_vault/bases" \
  --entry-module train_py.run_4stage_curriculum_vault \
  -- --start-stage s1 \
     --nproc 4 \
     --vault-dir /dev/shm/rwkv_zt_vault \
     --ckpt-dir /home/rwkv/.zt_vault/ckpts \
     --pubkey /home/rwkv/.zt_vault/public.pem \
     --thinker-base /home/rwkv/.zt_vault/bases/thinker_2.9b_zt.pth.enc \
     --talker-base /home/rwkv/.zt_vault/bases/talker_0.4b_zt.pth.enc
```

### 3. 拉回加密权重并在本地零 `pickle` 解密 + 解析去混淆导出 C++ `.pth`

```bash
python3 -m train_py.export.export_to_cpp_pth \
  --mode thinker \
  --enc-ckpt vault_ckpts_pulled/thinker_s2_best.pth.enc \
  --privkey ~/.duplex_keys/private.pem \
  --passin file:~/.duplex_keys/.passphrase \
  --base-pth models/zt_morphed_v3/thinker_2.9b_zt.pth.enc \
  --clean-base-pth models/rwkv7-g1m-2.9b-20261130-ctx65536.pth \
  --morph-key ~/.duplex_keys/zero_trust_morph.key \
  --out-base-pth models/exported/thinker_2_9b_clean.pth \
  --out-companion-pth models/exported/thinker_2_9b_overlay.pth
```
