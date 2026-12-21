# Controlled Landmark MiniWorld 与 Color–Animal 交接

本地开发版，入口为 `python -m langgraph_agent.landmark_eval`。在 AgileCode 根目录运行。保留 stitched_v1、stitched_v2、既有 UI 与训练入口。模型沿用 `ActionSlotBinder` 与 v2 的正负样本损失。此处没有 PPO、Actor 更新或线上环境采样。脚本不会提交任务。新的 Python 包、两个测试、launch_landmark_eval.sh 和已有的 vlm_miniworld_lora_ppo/maze.py 改动须一起交接。

## 优先执行

1. 先用 sensor 和脚本复现表格。用同一 seed 对齐不同地标条件和预算，不能把同一地图的不同查询当成独立地图。
2. 接入已有的冻结 VLM 服务，先跑 1 图 2 对的真实 RGB 预检。核对请求模型和 checkpoint、图片数量、地标字段正确率、Oracle 跟随、无记忆配对正确率。测试时 Actor 只做第一个岔路决策。完整路径由脚本在相同房间拓扑上逐步执行。
3. 用同题换成 sensor Writer 和 VLM Writer。若 L2 规则上界高、VLM 地标提取低，先看地砖与远端标牌混淆。若 Oracle 正确建议仍不被遵循，先修 Actor 输出或提示词。若两者都正常，优先分析 L1 中 slot_64 对 context、random 和 slot_0 的逐题差异。
4. 完整试验可按 seed 分进程，各自使用独立输出目录。一个进程顺序调用一个端点，不能把卡数当作评测并发数。CPU 版 Binder 已够用。真实服务并发、CUDA 与 Linux EGL 尚待部署端实测。

## 复现

CPU 需要 Python 3.11、torch、numpy、Pillow、langgraph_agent 的依赖。真实视觉还需要 miniworld 2.1.0、pyglet 1.5.31、兼容的 OpenGL 环境。Linux 走 pyglet headless。无显示器的 macOS 需另配离屏上下文。下面的 OUT 是用户指定的新目录。

```bash
export PYTHONDONTWRITEBYTECODE=1
export STITCHED_V2_DEV_PRIVATE="$PWD/langgraph_agent/stitched_v2/dev_handoff/dev_private"
python -m pytest -q langgraph_agent/tests/test_landmark_eval.py langgraph_agent/tests/test_stitched_navigation.py langgraph_agent/tests/test_stitched_v2.py
python -m pytest -q langgraph_agent/tests/test_landmark_world.py vlm_miniworld_lora_ppo/tests/test_junction_env.py
python -m langgraph_agent.landmark_eval maze --out "$OUT/maze" --episodes 16 8 4 2 1
python -m langgraph_agent.landmark_eval symbolic --out "$OUT/symbolic"
python -m langgraph_agent.landmark_eval maze --out "$OUT/fixed" --levels L1 --episodes 16 --sampler fixed
```

`--sampler fixed` 重复同一随机批。默认 resample 第一批与 fixed 一致，之后重采样。每个 prefix 从同一初始参数开始，按演示顺序每段训练一次，然后追加 U 次优化，U 为 0、1、4、16、64。每次至多 32 条边，池小于批量时不能检验重采样。每个 seed 同时固定环境和初始化。默认 12 个开发布局，未做独立确认集或多初始化验证。请勿用此批数据调参后声称确认性结果。

### 真实模型预检

启动器仅连接已有 OpenAI 兼容服务。先设置 LANDMARK_URL（含 /v1）、LANDMARK_MODEL（服务暴露的名字）、LANDMARK_CHECKPOINT（实际冻结权重版本）、LANDMARK_OUT（新持久目录），可选 LANDMARK_BACKEND=vllm 或 sglang、LANDMARK_DEVICE=cpu。客户端检查 /models，自报 checkpoint 必须由部署方验证。不要把凭证写入代码和结果。

```bash
bash langgraph_agent/launch_landmark_eval.sh
# 同题 sensor Writer 对照，改用另一目录
LANDMARK_OUT="$OUT/actor_sensor" bash langgraph_agent/launch_landmark_eval.sh --writer sensor
# 单布局完整查询示例
LANDMARK_OUT="$OUT/actor_41001" bash langgraph_agent/launch_landmark_eval.sh --seeds 41001 --levels L0 L1 L2 --pairs 20 --episodes 16 --updates 0 1 4 16 64
```

默认跑 L1、L2，16 段支持轨迹，2 对查询，Actor 臂为 none、text、rag、graph、context、random、slot_0、slot_64、oracle、wrong。要增加其他 Actor 预算，须同时传入 `--actors` 和对应 `--updates`。默认 Actor 输入是最近三张图、等长扫描信息与记忆。text 为完整结构化轨迹，rag 为余弦检索的最多四段并优先包含目标，图和 Slot 只给第一步建议。信息形式和长度不同，比较结果包含接口差异。Oracle 与 wrong 是评分端正负干预。所有提示词为英文，输出严格解析，失败保留计入错误。真实模型预检时必须检查 `writer.csv`、`requests/` 的输出与图像哈希、`summary.csv` 中的 invalid。none 在同一对上必须使用相同请求键且 both=0。不要把脚本和 Actor 的结果合并。

### 协议与边界

- 每张 8×8 地图从生成树增加 8 条边，71 条无向边，15–20 个三岔或四岔口。取从 41001 开始依次搜索的前 12 个符合条件的布局，每图 20 对覆盖至少 5 个不同 T 形口。筛选只用拓扑、标记和演示，未用模型成绩。
- L0 无标记，L1 十种重复颜色图案且三岔口强制复用五种，L2 每个房间唯一。标记每图随机分配，包含直廊。真实 MiniWorld 复用地砖与实墙标牌，红盒从场景中移除。图像由房间中心按指定姿态渲染。90° 转向后前进一间记为一次相对动作。BACK 为掉头再前进，只用于支持轨迹，最短路搜索排除直接掉头。
- 所有臂公开提供当前朝向起顺时针四向开口位串，这是辅助传感器。sensor 直接给本地颜色图案。vlm 仅从当前 RGB 识别地砖颜色与图案，非法输出为 unknown，不回填真值。该模式检验识别瓶颈，不等同于旧版自由文本 Summary 或纯 RGB 导航。目标 SUN、MOON 是历史访问时的任务事件，不画在查询图上，也不放进 Binder 特征。
- 每图共享 16 段各 14 步探索，取 1/2/4/8/16 段嵌套前缀。完整图保证两侧目标各有一条 3–8 步、最优首动作唯一、至少两段支持的路线，任何一段支持都不同时包含该岔路与该目标。L1 中检查相同标记和相同局部出口的三岔口，要求两步前缀能区分其他合法来路。两版本只对调历史 SUN 与 MOON，保持查询图、前缀、目标名称、轨迹和顺序不变。短前缀会缺证据，仍保留在分母，查看 goal_seen、junction_seen、supported。supported 是指定最短路线所需的连续演示片段数，0 表示该路线缺边。
- graph 根据地标和旋转对齐后的局部开口拼接可逆边。context 增加前驱一致性和历史余弦代价。random 与 slot 使用相同前驱约束，按当前相位匹配和动作条件下一相位预测的平均相似度计边代价。底层用 Dijkstra，代价为 1+2×(1−相似度)，缺前驱证据再加 2，证据冲突则丢弃。故 graph 与 slot 的差异混有规则贡献。random 与 slot_0、slot_0 与 slot_64 更能分离学习和重放。无额外真值对齐监督。
- 独立探针不调用搜索，直接用模型逐步预测 1/2/4/8 步。候选为历史出现记录及其朝向旋转，匹配到目标的所有记录概率相加。NLL 在候选包含目标时报告，温度 0.08。seen/reverse 按物理有向边判定，不保证输入位姿和动作组合出现过。multi 为已知路线组合。unique 按布局内相同前缀和动作串去重，flipped_pose1 只反转第一个左右动作、保持原目标评分。不同 horizon 分母不同。
- 符号任务每个实例独立重采两个长度 8 的置换环。A/C 为颜色正逆动作，B/D 为动物正逆动作。64 个状态全在训练中出现，192 个有向转移用于更新，64 个留出转移与其逆向均不进训练。12 批各 16 条，非连续导航轨迹。exact_lookup 为直接查表，factorized 是已知因子分解的强基线。mask_self 仅用于排查模型偏向保持原状态。主分数始终允许预测当前位置。

## 输出与验收

| 文件 | 用途 |
|---|---|
| config.json 与每个 seed_level/N.json | 校验参数和代码摘要，按完整单元恢复。含公开轨迹、逐题决策、私有评分、更新边与参数哈希，禁止整份传给模型 |
| private/seed.json | 图、支持轨迹和答案，限评测端 |
| summary.csv | correct 首动作，both 同一对两题均对，flip 两有效动作不同，success 和 spl 为整条脚本执行，place1/5 和 pose1 为检索 |
| paired.csv | both 的配对胜负和等权布局差，2,000 次按布局 bootstrap 的描述性 95% 区间，单位为比例 |
| transition.csv | 独立预测、覆盖、去重、反转动作和原地预测 |
| symbolic.csv | 各实例、预算和训练/留出划分的正确率，含自环诊断 |
| writer.csv 与 requests/ | 每种条件和前缀的独立位姿提取正确数、解析有效数，按公开请求缓存的模型原始输出 |

恢复请原样重跑，变更配置或代码后用新目录。各任务独立运行。每个输出目录仅一个写进程。不要把不同的 seed 切片当成完整实验的重复测量。
