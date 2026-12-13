# RWKV-SpeechChat 语音对话逻辑审查

审查基线为 `pure-rwkv-v2` 分支的 `874d8c1`。重点是从麦克风到扬声器的调用路径、连续多轮对话、训练目标和验收。以下建议尚未改入运行代码。

**先让用户从真实入口完成一轮对话，再让下一轮记忆与用户实际听到的内容一致。** 当前的三项 Pure 模型单测可以通过，网页却在接收第一帧之前就断开。v3 的独立试听脚本也绕过了真实麦克风路径中的推理分派错误。

| 用户入口 | 代码实际执行的路径 | 当前能证明的能力 |
| --- | --- | --- |
| [Pure 自检](../pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py#L142) | 随机初始化 Ear，小型随机 Thinker 和 Talker，随机输入 | 三个模块可前向计算 |
| [Pure 网页和 WAV](../pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py#L212) | 旧版 C++ CLI，默认 Mimi 编码、S2 Thinker、S3B Talker、Mimi 解码 | 代码有 RWKV 推理路径，尚未接入三个新模型 |
| [MI250 v3 网页](../scripts/start_mi250_voice_demo.sh#L27) | SenseVoice 端点识别、RWKV 文本与工具生成、独立 TTS | 本地复现了远端生成入口失败 |
| [C++ 对话模式](../cpp/src/conv_duplex_engine.cpp#L829) | 独立的 VAD、ASR、RWKV 状态快照与分句合成 | 已有可复用的中断恢复逻辑 |
| [根目录入口](../main.py#L202) | 空格录音、WavLM、RWKV-6、终端输出 | 多轮重新编码并拼接历史 |

建议按下面的顺序安排工作。

1. **恢复可用性。** 修通两条网页入口，明确加载哪套模型，使用同一段录音分别验证实时与文件回放。修正训练门槛后再据此选择下一批权重。
2. **解决对话错误。** 隔离连接，处理短句、打断、缓存和重置。先在现有 v3 前后端上验证“查成都、改重庆、追问后天”。
3. **验证 RWKV 的贡献。** 复用已有快照和递推接口，比较保留状态、每轮重置、重放全部历史三种路径。再逐一替换听觉与合成模型。

下文的“复现”表示运行过对应函数或测试，使用替身的地方单独注明。“代码检查”表示根据控制流判断，音质及设备延迟仍需实机验证。

## 一、优先修复的运行问题

### P0 · Pure 网页有两处独立的连接故障

1. **路由握手，已复现。** [网页入口](../pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py#L223) 使用延迟求值的类型注解，`WebSocket` 只在函数内部导入。在本机 FastAPI 0.165.2 直接发起 ASGI 连接，路由把 `ws` 识别成必填查询参数，返回关闭码 1008，错误位置为 `query.ws`。将类型放到模块作用域，或把应用工厂放进独立的 Web 模块，让其他运行模式仍可按需加载依赖。
2. **引擎收发，已用协议替身复现。** [Python](../pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py#L234) 直接写 5,120 字节、读 7,680 字节。[C++](../cpp/tools/duplex_s2s_cli.cpp#L657) 启动先发 20 字节 `RDX1` 头，每次读取 1 字节命令及 1,280 个 float32 样本。[回包](../cpp/tools/duplex_s2s_cli.cpp#L1012) 含 20 字节帧头、变长 UTF-8 文本和 1,920 个 float32 样本。绕过握手直接喂全零帧，首字节被当作退出命令，网页收到 0 帧音频。即使首字节恰为 1，仍会少一个输入字节。

从 [现有协议客户端](../scripts/live_win_audio_demo.py#L158) 提取公共编解码器。握手成功才向页面发 ready，按长度读完整帧，把文字、静音和淡出标志与 PCM 分开发送。持续排空 stderr，给启动及单帧读取设超时，子进程退出应通知页面。用“静音 → 含中文的非静音帧 → 淡出 → 重置”覆盖协议，断开后验证进程已回收。

### P0 · v3 远端模式收到语音后调用空的本地模型

[初始化](../py_duplex/lightning_duplex_engine.py#L155) 只给 `_remote_http` 赋值，远端模式保留 `model=None`。[分派](../py_duplex/lightning_duplex_engine.py#L1291) 和 [重置](../py_duplex/lightning_duplex_engine.py#L465) 却检查一直为 `None` 的 `_remote_client`。进入本地生成线程后，[预填充](../py_duplex/lightning_duplex_engine.py#L401) 调用空对象的 `forward`。

**复现。** 用本机 SenseVoice 权重在 CPU 回放 16 kHz 单声道 `models/datasets/gate_a/u018.wav`，补尾部静音。HTTP、工具和 TTS 用替身。排除初始化预热，生成请求 0 次，TTS 入队 0 次，线程抛出 `AttributeError`。重置后的 HTTP 会话头也与引擎记录不一致。该实验针对本地代码，未访问远端服务器。

使用单一后端对象负责生成、取消、重置与关闭。短期可统一检查 `_remote_http`，同步更新它的会话头。修复分派时一并处理 [接收队列](../py_duplex/lightning_duplex_engine.py#L1229)。远端识别用空张量计数，远端 worker 不消费这些张量，应该只累加计数。生成异常需在页面显示并允许重试。

### P0 · Pure 的对外名称、模型和权重不一致

**代码和权重检查。** [命令构造](../pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py#L120) 未读取 [模型配置](../pure_rwkv_v2/config/pure_rwkv_v2.yaml#L20)，也没有加载新 Ear、双时钟调度器、v3 适配器或新 Depth 模型。仓库中这三个新类的调用集中在单测和自检。需要明确以下三处差异。

- 默认指定了面向 SenseVoice 的 [S2 适配器](../train_py/README.md#L201)，却没有传 `--sensevoice-enc`。[CLI](../cpp/tools/duplex_s2s_cli.cpp#L538) 因此选择 [Mimi 潜向量](../cpp/src/mimi_codec.cu#L1263)。两种特征都是 512 维，维度相同无法保证语义对齐。实际影响需要用匹配和错配前端做对照。
- [当前 C++ Talker](../cpp/src/rwkv_mimi_talker.cu#L274) 要求 8 码本，使用 [门控前馈 Depth](../cpp/src/rwkv_mimi_talker.cu#L549)。本机 `talker_s3b_depth.pth` 的 `talker.meta` 为 `[1024,2816,4,0,1,1]`，声学延迟为 0。Pure 配置选择 16 码本、4 层 RWKV Depth、2+1 帧延迟。这两组权重与解码规则不能直接互换。
- [流式 CLI](../cpp/tools/duplex_s2s_cli.cpp#L959) 把有字的 token 拆字入队，再把直接传给 Talker 的 token 改成静音。本机默认权重的延迟为 0，启动参数也未开启连续模式。[消费队列的逻辑](../cpp/src/rwkv_mimi_talker.cu#L650) 只在连续模式执行，[另一分支](../cpp/src/rwkv_mimi_talker.cu#L865) 直接读 token。普通文字可能积压，且无法按设计驱动合成。应让非连续模式直接消费 token，连续模式才走拆字队列，并按字符保留对应的 Thinker 条件。不要仅靠强开连续模式掩盖权重差异。

建议先将原入口标为兼容后端，显示实际前端、权重、码本和延迟配置。为三个新模型建立一条可逐帧跑通的 Python 参考路径，训练、选定匹配权重、验证后再向 C++ 迁移。自检分开报告模块、资产、后端加载和端到端结果。

### P1 · 自检会误报，WAV 可能没有回答时间

- **复现。** 把 `--cpp-cli` 和 `--talker` 指向不存在的文件，[自检](../pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py#L160) 打印两条 MISS，最终仍输出 PASSED 并返回 0。缺 Talker 时 [CLI 的回退](../cpp/tools/duplex_s2s_cli.cpp#L1088) 用 token 和帧号取模构造码本，缺 Depth 参数时[可用初始化值替代](../cpp/src/rwkv_mimi_talker.cu#L335)。仅在显式演示模式允许这些替代，真实运行缺必需资产应失败。没有下载数据集时也应允许进行独立推理检查。
- **代码检查。** [WAV 模式](../cpp/tools/duplex_s2s_cli.cpp#L1039) 只运行输入帧数，用户在文件结尾说完问题就没有额外帧供模型回答。它和实时模式的接话、拆字、打断逻辑还不同。保留等长回放选项，另提供问答模式，EOF 后补静音直至 EOS、队列排空或超时。两种入口复用同一个逐帧处理函数。

## 二、用户能直接感受到的错误

| 优先级与场景 | 证据和影响 | 建议与验收 |
| --- | --- | --- |
| P1 · 两个网页同时说话 | [v3 WebSocket](../scripts/live_pytorch_lightning_demo.py#L164) 复用同一引擎，新连接先 reset。替身引擎累计数值，A 传 5，B 连接并传 2，A 再传 1 得到 3，隔离时应为 6。识别、记忆、语音队列都会互相干扰。 | 单用户演示可拒绝第二个连接并提示占用。多用户共享只读权重，每个连接单独维护声学缓存、RWKV 状态、工具任务和播放队列。断开时清理该会话。 |
| P1 · “好”“停”“继续”可能没回应 | [端点逻辑](../py_duplex/lightning_duplex_engine.py#L1209) 要求至少 3 次有效 CTC 输出，之后才有机会调用整句识别。模拟 2 次输出再等 30 个静音帧，2.4 秒后仍未启动回复。没有超时清空，下一句可能与短句合并。 | 空闲时让语音端点触发整句识别，允许高置信短答。播放时优先判断停止、纠正和附和。对低置信片段设置独立截止时间。用“好”“嗯”“停”和纯背景声分别回放。 |
| P1 · 说到一半停顿就被抢话 | [默认端点](../py_duplex/lightning_duplex_engine.py#L125) 是 8 帧静音，即 640 ms。条件满足后直接发起生成。打断计数在静音时减 1，模拟 3 帧强音、1 帧静音、2 帧强音也触发了打断。 | 分开“可以开始准备回答”和“允许出声”。句意未完时允许用户继续。将衰减计数与连续计数作为两种明确策略，按误打断和漏打断率选择。 |
| P1 · 长问题漏掉末尾改口 | [整句识别缓存](../py_duplex/sensevoice_bridge.py#L196) 达到约 250 个 60 ms 帧后停止追加，约为 15 秒。[挑选文本](../py_duplex/lightning_duplex_engine.py#L1265) 只要整句结果长度达到 3 就优先使用，流式尾部可能被丢弃。 | 为识别片段记录起止帧，分段提交稳定前缀，仅重算末段。测试 20 秒录音最后一句“等等，换成重庆”，最终城市必须正确。 |
| P1 · 用户打断了声音，记忆里却已经说完 | [本地提交](../py_duplex/lightning_duplex_engine.py#L1006) 和 [远端提交](../py_duplex/lightning_duplex_engine.py#L858) 都早于播放确认。直接测试远端 worker，模拟两句回复，在拉取任何 PCM 前历史已含两句，打断后第二句仍在。 | 生成内容先暂存。每个短句标记轮次和音频范围，客户端确认播完才提交。打断后追问“你刚才说到哪”，不能出现未播出的下文。 |
| P1 · 点击停止或重置后仍有旧声 | [v3 页面](../scripts/live_pytorch_lightning_demo.py#L115) 在淡出时只修改后续起播时间，已排程的音源仍在。重置无需服务端确认就显示成功。[Pure 页面](../pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py#L78) 断开时也没有统一回收录音与播放资源。 | 保存待播音源，取消旧轮次并做短淡出。停止、拒绝麦克风、意外断线统一关闭录音轨道和 AudioContext。显示连接中、引擎就绪、麦克风可用三个独立状态。重置收到确认再更新界面。 |
| P1 · 改问另一座城市，查到上一座 | [缓存键](../py_duplex/dsh_live_tools.py#L277) 只包含前两个查询词，城市还可能由原问题推断。用模拟天气源，两次工具参数均为“明天天气”，先问成都再问重庆，第二次元数据是重庆，正文仍为成都。 | 天气按解析后的地点、日期、时区缓存。通用检索仅复用语义相同的请求，或仅缓存无需上下文的底层检索结果。 |
| P1 · 禁用联网后静默结束 | [远端](../py_duplex/lightning_duplex_engine.py#L797) 和 [本地](../py_duplex/lightning_duplex_engine.py#L937) 都可能跳过工具调用，随后因答案为空返回。直接向远端 worker 注入合法搜索请求并关闭搜索，得到零次 TTS、空文字。 | 关闭联网时同步调整提示和工具列表。超过跳数、格式错误、超时均应返回可听见的降级答复。被取消的轮次保持静默。 |
| P2 · 根目录多轮越来越重 | [录音循环](../main.py#L204) 依靠按键电平，持续按住超过一秒即可再次触发。每轮保存历史音频，再由 [preprocess](../src/asr.py#L333) 全部重新编码。 | 用按键边沿控制录音，采集与生成分离。生成接口返回下一轮状态，显式处理回答结束标记。只保留满足撤销需求的有限历史。 |

另外，[远端历史](../py_duplex/lightning_duplex_engine.py#L751) 每次只读最近 16 项，但底层列表一直追加。若仅打算保留 8 轮，应直接限制容器长度。服务端前缀缓存的命中率和增量状态的复用率应分别测量。

## 三、三个新模型在接入前需要明确的时序

### Ear 的输出对应一帧的哪一刻

[三层步长为 2 的卷积](../pure_rwkv_v2/models/rwkv7_ear.py#L36) 都在左侧补两个时间步。以 0 为起点，输出依次看到了第 0、8、16、24 个 Mel 帧。对 32 帧输入只修改末尾 7 帧，当前四个输出最大差值为 0，下一次输入相同静音后输出才有差异。

这符合因果性。若训练目标和端点事件标在每个 80 ms 块尾，时间基准就相差 7 个 Mel 步，即约 70 ms。应统一教师特征、Ear、事件标签的时间戳，规定结束时如何排空缓存。补测在块末才出现的短音。非 8 的倍数的输入由上层攒齐或明确拒绝。

### Thinker 的两种时钟必须使用一致的输入和输出定义

| 发现 | 可复现的证据 | 修复方向 |
| --- | --- | --- |
| 批量和逐帧的无工具输入不一致 | [批量](../pure_rwkv_v2/models/dual_clock_thinker.py#L71) 默认传 None，[单步](../pure_rwkv_v2/models/dual_clock_thinker.py#L110) 默认传 65533。默认 `gamma_tool=0.5`，[融合函数](../train_py/models/thinker_duplex.py#L158) 直接叠加 PAD 向量。0.1B FP32 基座、零音频、同一前缀下，批量与单步的隐藏向量最大绝对差约为 19.39。 | 无工具时屏蔽 PAD 贡献。对相同初态、相同输入分别比较批量、逐帧和分块的 logits 以及三种状态张量。该问题针对 Pure 默认配置，本机旧 S2 覆盖权重的工具系数为 0。 |
| Clock B 的纯文本分布可能被控制行改变 | [加载器](../train_py/models/rwkv7_fla.py#L848) 对接近零的末 6 行词嵌入执行初始化，同时[重写输出头](../train_py/models/rwkv7_fla.py#L591)。本机未合并的 2.9B 基座，文末样例末步最高分变成 65531，即发言开始标记。恢复原输出头末 6 行后最高分为 63，普通词表 logits 保持相同。 | 文本模式保留原始输出头或显式屏蔽未授权的控制行。Clock A 只开放当前合法的控制动作。针对合并后的 v3 另测工具调用和文本能力，本次未对其做等价性判断。 |
| 被取消的内容会留在返回状态 | [突发解码](../pure_rwkv_v2/models/dual_clock_thinker.py#L154) 先预填充 seed 再检查取消。第一次检查就取消，输出为空，返回状态仍等于消费了 seed 的状态。[现有单测](../pure_rwkv_v2/tests/test_pure_rwkv_v2.py#L88) 用取消后的状态继续听，只检查模式字符串。 | 预填充前和分块间检查取消。明确返回的是临时状态。取消后恢复到最近一次确认点，并补回生成期间的有效用户输入。 |
| 两个时钟的 token 与隐藏向量错位 | Clock A 返回预测当前 token 的隐藏向量。[Clock B](../pure_rwkv_v2/models/dual_clock_thinker.py#L169) 返回消费该 token 后的隐藏向量，停止 token 只进入 token 列表。 | 统一为预测时的 `(token, hidden, frame_id)`，终止原因单列。若选择消费后的向量，Talker 的训练也要同步修改。 |
| Python top-p 容易退化成贪心 | [Pure](../pure_rwkv_v2/models/dual_clock_thinker.py#L194) 与 [v3 本地](../py_duplex/lightning_duplex_engine.py#L444) 均删除使累计概率第一次超过阈值的 token。输入概率 0.60、0.35、0.05，阈值 0.90，实测只剩首项。[C++](../cpp/tools/duplex_s2s_cli.cpp#L111) 保留前两项。 | 按加入当前项之前的累计概率筛选，与 C++ 统一边界测试。 |

### Talker 要把错开生成的码本重新对齐

[标签变换](../pure_rwkv_v2/models/dual_delay_talker.py#L45) 默认在第 `t` 步预测原始帧 `t−2` 的 q0 和 `t−3` 的其余码本。[step_80ms](../pure_rwkv_v2/models/dual_delay_talker.py#L371) 只返回这一次的预测。新路径尚无将两批码本还原为同一声学帧的解码器。下面是默认延迟下的正确组合。

| 生成步 | q0 所属原始帧 | 其余码本所属原始帧 | 可送解码器 |
| --- | --- | --- | --- |
| 0、1 | 无 | 无 | 暂不输出 |
| 2 | 0 | 无 | 缓存 q0 |
| 3 | 1 | 0 | 上一步 q0 + 本步其余码本，合成帧 0 |
| 4 | 2 | 1 | 合成帧 1 |

首个完整码本组需要相对文本起点 3 帧，即 240 ms 的时序偏移，额外合成和设备播放时间另计。模型下一步反馈使用生成顺序，解码器使用对齐顺序。正常结束要补齐尾帧，打断要丢弃旧轮次待播帧。

训练也要跨窗保留延迟。用 8 帧、2 码本的全有效序列，整段移位后有 11 个有效目标，切成 4+4 分别移位后只有 6 个。应先按会话移位并补尾，再切训练窗口，或者让缓冲跨窗口传递。[当前训练入口](../pure_rwkv_v2/models/dual_delay_talker.py#L318) 只有上一组码本和 RWKV 状态，无法补回所有边界目标。音色预填充目前也只验证了张量形状，须用相同文本、更换参考音频或清零状态的对照测音色保持。

## 四、训练和验收会给出过于乐观的结果

### P0 · 永远选择静音的模型也可能通过 Stage 2

**受控反例。** 在 [训练器使用的变换词表分支](../train_py/models/thinker_duplex.py#L338) 构造 6 帧标签 `静音、BOS、静音、静音、EOS、静音`，权重沿用 [数据打包规则](../train_py/data/pack_sensevoice_mimi_shm.py#L187)。模拟模型始终把静音排第一，静音 logit 有音频时为 10，零音频时为 14，其余 15 类全为 0。运行原始评估函数及 [Stage 2 判断](../train_py/train_thinker.py#L82) 得到下表。

| 指标 | 实际观察 | 评估函数返回 |
| --- | --- | --- |
| BOS / EOS 召回 | 0 / 0 | 100% / 100% |
| 静音帧误说 | 0 | 0 |
| 置零音频损失增量 | 两种输入的首选动作始终是静音 | 3.999 nats |
| 阶段判断 | 一次也没接话 | PASS |

原因是窗口池化检查邻近帧有没有答对**各自的目标**。相邻静音预测正确也能算作边界命中，填充帧同样有风险。随后同一个数同时当作 BOS 和 EOS 召回。无边界窗口记作 1，又按窗口等权平均。反例证明评估器有误判能力，不能据此认定已有权重只会静音。

建议在可还原类别的评估端分别统计 BOS、EOS 预测事件，按同类、±2 帧、一对一匹配。累计命中数、真实数量和预测数量后再求召回率、精确率，忽略填充。缺失标签应报告无样本。无法还原类别时单列边界代理指标。加入纯静音基线、时间错位基线和自由生成回放。

[训练脚本](../train_py/train_thinker.py#L405) 根据损失差选 best，允许 HOLD 权重入选。[阶段调度](../train_py/run_4stage_curriculum_vault.py#L63) 只检查进程退出码，下一阶段直接取 best。建议区分“训练可恢复”和“评估达标可晋级”的权重，后者不存在时应停止自动晋级。

### P1 · 本地混合训练会删除用户插话的证据

[构造多轮样本](../train_py/run_local_hybrid_thinker.py#L702) 把下一句的头 4 帧叠进助手说话期，期望模型听到插话后让出话轮。[随后压缩目标](../train_py/run_local_hybrid_thinker.py#L817) 把文字和 EOS 一起前移，再按上一文本 token 无条件清零音频。用 8 帧非零特征，目标为 `静音、BOS、字、静音、字、静音、静音、EOS`，实测 EOS 从帧 7 移至帧 4，帧 2 至 4 特征变为 0。此时模型可能要在听到打断前预测结束。

保留原始 80 ms 时间线训练接话、附和、让话。将紧凑文字放入独立的生成序列，显式保存两条时间线的对应关系。只在确认无用户声的播放帧抑制回声。加入成对样本，同一段助手音频分别叠加“嗯嗯”和“等一下”，检查只有后者触发让话。

### P1 · 试听、延迟估算与实时验收覆盖不同

- [MI250 试听](../scripts/run_mi250_voice_audition.py#L343) 直接输入脚本文字，T4 的打断通过剪掉后续句并对首句末尾淡出模拟。[首声时延](../scripts/run_mi250_voice_audition.py#L407) 是最后一跳首分句时间、工具时间与首次合成时间相加。它缺少前面生成工具调用的时间、麦克风端点等待、识别、排队和实际播放，无法验收真实麦克风链路。
- [C++ 验收](../scripts/accept.py#L284) 用不同回答间的中文二元组差异衡量听懂程度。互不相关的随机回答也可能得高分。[打断测试](../scripts/accept.py#L361) 遇到一次静音就算停声，无法捕获短暂停顿后的旧语音重播。应增加事实判分、成对输入、打断后持续观察和浏览器播放确认。
- [导出一致性检查](../train_py/export/verify_parity_and_gates.py#L63) 在 CPU 上的两次前向都走 [参考递推](../train_py/models/rwkv7_fla.py#L204)，只能说明 CPU 自洽。检查脚本注释与实际阈值也不同，合并后的 argmax 实际门槛为 93%，本机 MiSS 为 95.3%。报告中应区分 CPU、FLA 和 C++ 实测。

## 五、把 RWKV 的作用放在用户能够感知的地方

**建议第一个演示做“随时改口”。** 用户说“查成都明天的天气”，助手开始准备回答，用户补充“不，改成重庆”，随后追问“那后天呢”。理想表现是立即让话、只播重庆的结果、下一轮继续围绕重庆，即使成都结果稍后返回也不会插嘴。

### 用固定数量的状态管理听、想、说

| 状态 | 谁推进 | 在例子中的行为 |
| --- | --- | --- |
| 持续听取 | 每 80 ms 更新 Ear 和话轮判断 | 助手在生成、查工具和播放时，仍保留“不，改成”的开头。 |
| 已确认对话 | 每次确认用户输入、每次确认播完一个意群时更新 | 先保留用户的成都请求，随后接收“改成重庆”。未播出的成都回答不进入历史。 |
| 当前生成分支 | 从已确认状态派生，执行 Clock B、工具调用和语音规划 | 成都分支取消后丢弃，重庆分支从已确认状态继续。每轮最多保留有限个候选。 |

Ear、Thinker、Talker 各有独立张量。上表表示状态职责，不能把不同模型的张量互换。若同一 Thinker 同时承担听和生成，使用相同只读权重和彼此独立的状态，禁止两条时钟并发写同一份状态。每个会话只由一个调度器提交事件。分支切换时按确定的先后顺序重放少量尚未提交的事件，避免直接平均两个 WKV 矩阵。

1. **每帧更新听觉。** 先用现有识别前端保留稳定文本前缀和最近的可修订片段。语音活动检测提供起止候选，RWKV 结合语义和播放位置预测“继续听、短附和、接话、让话”。低置信时继续听。对明确的“停”保留立即停止通道。
2. **允许提前准备。** 在用户可能说完时，从稳定前缀创建临时状态。尚未确认接话前可以准备首句，不能播放。用户继续说或识别结果被修订时，从最近稳定边界重算变动部分。限制每次突发解码的时间片，优先处理到期的听觉帧。
3. **以播放位置确认历史。** 每份音频携带会话、轮次、短句序号和采样范围。生成完成、音频入队和播完是三个事件。客户端确认完整短句播完后，再把可见回复增量写入已确认状态。句中被截断时，保留可对齐的部分，没有对齐信息则只确认完整短句。推理草稿和原始工具输出留在临时分支。
4. **中断时先停声。** 新轮次立即使旧任务失效，客户端停止已排程音源，服务端清理旧 PCM、Talker 延迟队列与临时分支。持续听取状态保留。工具返回、TTS 入队和历史提交都必须核对轮次。用“旧任务完成恰好撞上打断”测试这一步。

现成基础包括 [C++ 状态快照](../cpp/src/lightning_thinker_engine.cu#L1432)、[对话模式的回滚](../cpp/src/conv_duplex_engine.cpp#L833) 和 [播放前缀估计](../cpp/src/conv_duplex_engine.cpp#L1303)。当前估计按服务端取走的采样数折算字数，浏览器可能仍在排队。还要测试连续两次打断，回滚分支不会像普通分支一样刷新 `pre_user_turn`。快照键应按会话隔离并限制总量。

**部署顺序。** 先用 v3 现有前后端跑通上述交互，远端 HTTP 仍可用已确认文本重建上下文验证语义。要证明状态复用带来的成本优势，需用支持快照的本地或 C++ 后端，或给远端增加显式状态接口。随后分别替换 Ear 和 Talker，每次只改一个变量，避免同时更换三套权重后无法定位退化。

### 本机 2.9B 前缀状态实验

使用原始 `rwkv7-g1m-2.9b-20261130-ctx65536.pth`、CPU、BF16 权重与 FP32 WKV。A 为成都请求，B 为用户改口，C 为未播出的成都回答开头。用相同 token 序列比较末步结果。这里只验证状态复用与分支差异，未评判答案正确性。

| 路径 | 相对从头计算 A+B 的末步 logits 最大绝对差 | WKV 最大绝对差 |
| --- | ---: | ---: |
| 保存 A，另算 C，丢弃 C，从 A 接 B | 0 | 0 |
| 直接从 A+C 接 B | 4.125 | 10.073 |

本次两条路径最高分 token 相同，分布已经改变。单个 [RWKV7State](../train_py/models/rwkv7_fla.py#L78) 的三个张量合计 21,299,200 字节，约 20.31 MiB，14 和 27 token 时一致。三份同规格状态约 60.94 MiB。该计算不含权重、激活、音频、文本和工具队列。固定大小的递推状态也不能保证长期事实绝对不遗忘。

### 建议用同一批录音做对照

| 对照 | 要回答的问题 | 指标 |
| --- | --- | --- |
| 固定静音阈值 / RWKV 话轮判断 | “我想订……明天的票”中间停顿是否被抢话，“嗯”和“停”能否区分 | 抢话率、误打断率、漏打断率、短句完成率 |
| 全历史重放 / 前缀状态增量 | 第 1、10、50 轮的成本与语义是否稳定 | 每轮预填充 token、状态字节、峰值显存、首声 P50/P95、追问正确率 |
| 生成完成即提交 / 播放确认后提交 | 连续打断和迟到工具结果是否污染历史 | 未播内容引用率、旧音频重播次数、改口后实体正确率 |
| 正常保留状态 / 每轮重置 | “那后天呢”是否真的依赖历史 | 跨轮时间、城市和指代准确率 |
| 真实音频 / 静音 / 错配音频，保留同一历史 | RWKV 是否真的使用了当前用户声音 | 语义正确率、边界事件 F1、生成差异和音频消融损失 |

首声从客户端最后一帧用户语音到第一个实际播放的非静音采样计时。打断从插话起点到最后一个旧轮次采样结束计时，单独记录检测、取消、播放缓冲耗时。查工具的过渡语和包含实际答案的首声分开统计。

## 六、复核方法和范围

在仓库根目录运行。前三项在本机通过。第四项故意指定两个不存在的路径，用于复现自检误报。已有 C++ 二进制仅运行了数据集与时间线测试。

```bash
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
.venv-export/bin/python -B pure_rwkv_v2/tests/test_pure_rwkv_v2.py
.venv-export/bin/python -B -m train_py.export.verify_parity_and_gates
./build/test_duplex_dataset
.venv-export/bin/python -B pure_rwkv_v2/runtime/run_pure_rwkv_duplex.py --mode self_check --cpp-cli ./missing-cli-for-audit --talker ./missing-talker-for-audit
```

以下小实验仅在内存中载入并比较本地权重，需要有足够主机内存和对应的基座文件。手动恢复最后六行只作用于当前 Python 进程。

```bash
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 .venv-export/bin/python -B - <<'PY'
import torch
from train_py.models.rwkv7_fla import RWKV7Backbone
from train_py.run_local_hybrid_thinker import RWKVWorldTrieTokenizer

torch.manual_seed(123)
torch.set_grad_enabled(False)
sd = torch.load("models/rwkv7-g1m-2.9b-20261130-ctx65536.pth",
                map_location="cpu", weights_only=True, mmap=True)
model = RWKV7Backbone.from_blinkdl_state_dict(sd, dtype=torch.bfloat16).eval()
tok = RWKVWorldTrieTokenizer("src/rwkv/rwkv_vocab_v20230424.txt")

def run(ids, state=None):
    logits, _, state = model.forward_tokens(
        torch.tensor([ids]), state=state, force_recurrent_ref=True)
    return logits[0, -1].float(), state

a = tok.encode("User: 查一下成都明天的天气。")
b = tok.encode("不，改成重庆。\n\nAssistant: <think")
c = tok.encode("\n\nAssistant: 成都明天")
_, prefix = run(a)
_, draft = run(c, prefix)
cached, s1 = run(b, prefix)
full, s2 = run(a + b)
stale, s3 = run(b, draft)
for logits, state in [(cached, s1), (stale, s3)]:
    print("logits / WKV", (logits - full).abs().max().item(),
          (state.wkv_state - s2.wkv_state).abs().max().item())
for state in [prefix, s2]:
    tensors = (state.att_shift, state.ffn_shift, state.wkv_state)
    print("bytes", sum(x.numel() * x.element_size() for x in tensors))
model.head.weight[-6:].copy_(sd["head.weight"][-6:])
original, _ = run(a + b)
print("top token", full.argmax().item(), original.argmax().item())
PY
```

**范围限制。** 当前环境中 PyTorch 未检测到可用 GPU。本次没有测量 MI250 或 CUDA 实时吞吐、真实麦克风回声、扬声器停声、音色相似度，也没有调用真实联网工具或远程部署。报告不对线上运行版本作结论。建议在修复入口后，首先用浏览器录制一次完整的“提问、改口、追问、重置”事件时间线，作为后续改动的对照基线。
