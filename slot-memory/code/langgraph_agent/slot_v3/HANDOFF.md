# Slot Memory V1–V3 大规模验证交接

基线为 AgileCode 73b26691b554363414b65799f389396a4f19c135。新增代码未提交，旧基线里没有本轮入口。当前工作树可以直接使用。干净基线上先检查并应用交接包内的 code.patch，或拷贝包内 source/ 对应文件，二选一。已有同名文件时先比对，不覆盖并行修改。代码不下载模型、不提交任务。

## 1. 给执行 Agent

先跑 V3 memory，再跑 V1 memory 和 V2 memory。三个任务完全独立。通过预检后可并行起独立任务。真实 LLM 用 actor 模式，在同一个进程中生成需要的 Slot，只读本地冻结权重，无需等待其他任务的输出。首选 V3 actor，其次 V1 actor，V2 actor 是错误经验诊断。只用单节点。按项目已有授权、资源池和官方 CLI 规则操作。提交前检查实际部署的完整提交包含新增代码，禁止把基线哈希冒充已包含新增实现的版本。

- 核心实验用 Python 3.11、PyTorch 2.x（需 torch.func）、NumPy、Pillow。建议使用已验证的项目镜像，开发机为 PyTorch 2.10.0。pytest 用于验收。没有 MiniWorld、图形界面、vLLM 或 LLM 权重依赖。
- Actor 另需能加载 Qwen3.5 的 Transformers、tokenizers 和 safetensors。本地用 Transformers 5.23.0。冻结权重按 AutoModelForImageTextToText 加载，CUDA 使用 BF16，首 token 要求 A/B/C/D 为单 token。每张卡一份完整模型，禁止将单卡放不下的模型直接用本入口扩卡。可选兼容的 fast kernels 用于加速 Qwen。模型路径须指向含 config.json 和 tokenizer 文件的本地 HF 目录。
- bash 入口会切到仓库根目录。默认输出为当前任务 PRIMUS_SAVE_CHECKPOINT_DIR 下的 slot_v3/{阶段}_{模式}_{划分}。设置 SLOT_OUT 可显式覆盖。保持不同配置独立目录，禁止两个任务共写。主程序没有联网调用或提交逻辑。
- 预检用 1 卡。memory 是小模型，先看单卡时间与吞吐量，每个批次并行 4 世界 × 3 初始化，不保证显卡饱和。大批量先试 SLOT_BATCH=8。actor 首先用 1 卡 smoke，后续按资源采用 1/2/4 卡，SLOT_BATCH=4 或 8 表示每卡提示数。默认使用全部可见卡，SLOT_SHARDS 指定实际进程数。smoke 固定一个工作进程。
- 所有确认集默认 80 世界。V2 的系统性噪声探索对比若要以 5 pp 为目标，按本次开发样本估计需约 197 个世界。可在任何确认结果揭盲前改用下文 200 世界命令。保持主终点不变，不事后筛有利条件。

### 提交前检查与单卡预检

以下命令均在 AgileCode 根目录执行。GPU smoke 的参数可直接交给已获授权的任务执行者。运行时需由平台提供本任务的持久目录。平台启动命令在下面每一行前加 cd /root/code/AgileCode && 并保持为单行。

~~~bash
python -m pytest -q -rs langgraph_agent/tests/test_slot_v3.py
SLOT_SHARDS=1 bash langgraph_agent/launch_slot_v3.sh v3 memory smoke
SLOT_SHARDS=1 bash langgraph_agent/launch_slot_v3.sh v1 memory smoke
SLOT_SHARDS=1 bash langgraph_agent/launch_slot_v3.sh v2 memory smoke
~~~

CUDA 环境中 test_cuda_batch 必须实际执行，通过后再扩展。Actor 的 SLOT_CHECKPOINT 必须传实际冻结版本，不会自动校验权重内容。下面沿用 Qoder 同版 9B 的示例，路径与版本均须与实际挂载一致。若使用平台挂载环境变量可省略 SLOT_MODEL。

~~~bash
SLOT_SHARDS=1 SLOT_MODEL=/primus_actor_source_checkpoint/Qwen3.5-9B SLOT_CHECKPOINT=ea2bd8b1e741402c9c5c4f39f367c385 SLOT_BATCH=4 bash langgraph_agent/launch_slot_v3.sh v3 actor smoke
~~~

### 确认集命令

~~~bash
bash langgraph_agent/launch_slot_v3.sh v3 memory confirm
bash langgraph_agent/launch_slot_v3.sh v1 memory confirm
bash langgraph_agent/launch_slot_v3.sh v2 memory confirm
SLOT_MODEL=/primus_actor_source_checkpoint/Qwen3.5-9B SLOT_CHECKPOINT=ea2bd8b1e741402c9c5c4f39f367c385 SLOT_BATCH=4 bash langgraph_agent/launch_slot_v3.sh v3 actor confirm
SLOT_MODEL=/primus_actor_source_checkpoint/Qwen3.5-9B SLOT_CHECKPOINT=ea2bd8b1e741402c9c5c4f39f367c385 SLOT_BATCH=4 bash langgraph_agent/launch_slot_v3.sh v1 actor confirm
~~~

V2 预先决定扩充至 200 世界时，替换对应的 80 世界作业。以下是单 GPU 命令。

~~~bash
python -m langgraph_agent.slot_v3 run v2 --device cuda --split confirm --worlds 200 --batch 8 --out "$PRIMUS_SAVE_CHECKPOINT_DIR/slot_v3/v2_memory_confirm200"
~~~

本地 CPU 示例。相同参数原样重跑检查已完成单元并跳过。故障恢复只允许相同版本、设备类型、批量、模型、样本和预算，允许改变分片数。不同作业需先把之前的 manifest.json 与 records 复制到新作业的独立持久目录。摘要校验失败先隔离损坏的单个记录，保留原件后再重跑。缺失单元时 merge 会报错。

~~~bash
SLOT_DEVICE=cpu SLOT_OUT=/tmp/slotv3-smoke bash langgraph_agent/launch_slot_v3.sh v3 memory smoke
python -m langgraph_agent.slot_v3 merge --out /tmp/slotv3-smoke
~~~

## 2. 验收和失败诊断

检查启动退出码 0、全部分片终态、SLOT_V3_RESULT 或 SLOT_ACTOR_RESULT、complete.json 的 complete=true 以及与 manifest 相符的摘要。80 世界时 memory V1/V2/V3 对应 240/1040/160 条世界条件记录，actor 每个阶段 80 条。若补跑或确认 GPU 性能，记录峰值 MiB、每批墙钟时间、任务总时长和 GPU 利用率。不能只看作业状态。

| 产物 | 应检查的内容 |
|---|---|
| manifest.json | 阶段、split、世界种子、配置摘要、运行版本，Actor 另有 checkpoint 与模型配置摘要 |
| records | 每个世界一个条件一份签名记录，记忆程序区分 public、training、learned、rows。learned 含各初始化的预测，training 含调度摘要、独立 Replay 覆盖、损失轨迹和权重摘要。Actor 保留实际记忆建议、标签、提示哈希、候选分数和长度。整份记录禁止作为模型输入 |
| summary.csv | correct 单题、both 配对两题均对、ties、abstain。历史任务含 one_step、end_state、first_error，无错误取 H+1。V3 含 seen、reverse、held 和三步实走 arrival。Actor 用 advice_follow_rate 衡量有建议时的采纳 |
| by_world.csv | 同世界多初始化已经平均，检查单世界离群值和失败分布 |
| contrasts.csv | a 减 b 的世界配对差，以比例计。主比较 primary=1。区间是描述性 95% 世界 bootstrap，p 是双侧随机符号检验，holm 为阶段内主比较校正值。estimated_n_5pp 是开发集估计，只用于事前预算 |
| complete.json | 验收单元数、摘要行数和对比数。失败后不得复用上次运行的完成标记作为本次成功证据 |

排障顺序为样本与证据指纹 → 训练损失与参数变化 → 单步与已见/反向/双向留出 → 多步末状态与平局 → 首动作和整路 → Actor 建议覆盖、采纳和错误建议对照。V3 表格三步无路时 abstain 记错，必须同时看允许绕行的 graph_bfs。V2 融合未改变决策时不能把高分归功于 Slot。

## 3. 提交后交回

每个任务带回完整提交、启动命令、实际卡数和模型版本、manifest、complete、summary、by_world、contrasts、launch.log，以及保留目录结构的 records。不要平铺同名文件。确认期间不依据分数调参。先完成预先指定的主比较，再解释额外实验。
