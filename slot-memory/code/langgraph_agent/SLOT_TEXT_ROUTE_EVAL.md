# Slot 与纯文本摘要的配对路线决策

首轮使用带可读地标编号的模拟岔路。每张地图有三条主分支。给同一当前岔口提出两个不同的目标查询，正确第一动作必须随目标改变。两次查询共用已经写完的同一记忆，不执行 Actor 动作，也没有 PPO、探索覆盖率或在线策略变化。地图标签、主分支动作和历史次序按固定 seed 打乱。

## 两类查询

| 条件 | 已存经验 | 用途 |
|---|---|---|
| `observed` | 完整走过从当前岔口到目标的路线 | 检查 Writer、检索和 Actor 的基本通过性 |
| `compose` | 分别走过「当前岔口 → 中继」和「同一中继 → 目标」两段。完整路径未在同一段示范出现 | 主检验。定位当前岔口，再从实际观察边拼出可用路线 |

每类都有 3 或 9 条从其他岔口通往同名目标的干扰路线。它们是真实可走路线，适用的起点不同。目标名称和正确第一步没有固定对应。Writer 在知道具体目标前处理每条示范一次。两个目标、所有实际读取臂重用同一个已提交的 `landmark_v2` 摘要和动作回执。

## 对照臂

| `arm` | 从同一份记忆取什么 |
|---|---|
| `text_bm25` | 检索文本化的单步和最多四动作的连续摘要片段。查询同时包含岔口观测和目标。片段保留动作顺序及来源 |
| `slot_no_phase` | 用词项匹配定位候选，按观察图找到路径 |
| `slot` | 用共享 Slot Bank 的学习相位与词项相似度定位候选，查询与 `slot_no_phase` 相同的观察图 |
| `oracle` | 由评测器提供实际走过的正确片段，作为 Actor 决策上限 |

三种实际读法使用同一套证据格式、同一 1800 字节预算、同一冻结 Actor 和候选动作。输出实际证据字节数和模型返回的 prompt token 数。BM25 能读取和 Slot 相同的摘要和动作。全部实际臂的历史内容来自 Writer 输出和真实动作，历史原文只在 Writer 端与独立评测金标可见。

这个版本专门把**摘要本身**作为历史绑定输入。Slot Bank 只用已接受的 landmark 和已执行动作训练，空摘要使用明确的缺失占位。测试时的当前原始公开观测同时给两种检索器。本评测单独实例化一个拼接索引，依据已写入的唯一公开编号合并节点，再沿实际有向边做查询并保留每条边的来源。编号可见的条件主要检验观察图组合能力，相位读出的额外贡献看 `slot` 对 `slot_no_phase`。相位项在当前岔口直接定位时参与排序。

## 主指标与归因

1. 首要指标为 `compose` 的第一动作准确率。报告 `slot`、`slot_no_phase` 与 `text_bm25` 的配对差异，并以地图为抽样单位对两个查询一起做 bootstrap。96 张图中 48 张为组合路线，各贡献 2 个查询。
2. 同时看一张图的两个目标是否都答对、正确路线是否实际装入 Actor 提示、Writer 是否保留起点/中继/终点编号。输出按路线类型和干扰数量拆分。
3. 若两个图臂都胜过文本检索，证据支持组织并查询实际转移图。若 Slot 还胜过关闭相位的图臂，才能进一步归因于这份数据上的学习相位定位。
4. 用 `oracle`、Writer 关键编号保持率和 Actor 格式失败率判断是否存在上游瓶颈。基础设施错误单列，报告会撤销正式配对差异并以非零状态退出。

## Primus 交接

作业启动命令，从包含交付文件的 AgileCode checkout 执行。

```bash
ROUTE_LAYOUTS=12 ROUTE_WORKERS=8 bash langgraph_agent/launch_slot_route_primus.sh
```

12 张图覆盖两类路线、两档干扰与三档长度。确认 Writer 和 `oracle` 基本通过后用 `ROUTE_LAYOUTS=96`。所有实验臂在同一任务里，按地图并发，不会重复生成摘要。默认使用上一轮 Qwen3.5-VL 9B 的服务名，配置模型源为 `qwen3p5-vl-multimodal-geometry_xml_sft_9b`，checkpoint UUID `ea2bd8b1e741402c9c5c4f39f367c385`。脚本用本 job 挂载的 actor checkpoint，或显式 `ROUTE_MODEL_DIR`。使用已运行的同名 vLLM 服务时可传 `ROUTE_BASE_URL=http://host:port/v1`。环境需要现有 vLLM 镜像及 Torch，文本任务无需 MiniWorld 渲染、Java 或游戏资产。

产物在本作业的 `save_checkpoint/slot_text_routes/<run_tag>/`。`manifest.json` 为轨迹和金标，`cases.json` 含共享 Writer 输出、实际打包证据、答复和逐条来源，`report.json` 为分层及配对汇总。`launch.log` 与本地部署的 `vllm.log` 保存启动异常。输出目录应使用新 `ROUTE_RUN_TAG` 或默认时间戳。

## 本地通过性检查

```bash
OMP_NUM_THREADS=2 python -m langgraph_agent.slot_route_eval \
  --local --layouts 24 --output /tmp/slot-route-smoke
bash -n langgraph_agent/launch_slot_route_primus.sh
```

使用规则 Writer 并执行实际文本和 Slot 读出。这个模式不发模型请求，也没有模型动作准确率。固定 seed 和 1800 字节下，24 个已完整走过的路线查询中三种读法均送达正确证据。24 个需要拼接的查询中，BM25 送达 8 个，两个图臂各送达 24 个。正式结果使用同一个 LLM Writer 和真实 Actor。
