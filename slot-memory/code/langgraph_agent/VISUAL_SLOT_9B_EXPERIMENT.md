# 9B 固定布局导航记忆实验

比较 Qwen3.5-VL 9B 在 MiniGrid 与 MiniWorld 中使用结构化 summary、回合内 Slot，以及持续 Slot 学习的导航成功率。Actor 和 `landmark_v2` Writer 使用同一个冻结 checkpoint。Binder 在 CPU 上做在线更新。本交接包含运行入口和固定清单。

## 实验臂

| `--arm` | Actor 读取 | Binder 更新 |
|---|---|---|
| `structured` | 同一 `landmark_v2` 写入的本回合结构化 landmark 和最近回执 | 纯摘要，无 Slot Bank |
| `slot_episode` | 本回合相位、后继预测、观察路线和摘要 | 每个写入窗口对新边更新一次；reset 时清空 Binder、优化器和图 |
| `slot_continual_once` | 本回合和此前回合的 Slot 证据，附来源 | 每个回合结束后对该回合完整已归档轨迹更新一次；继承 Binder、优化器和历史图 |
| `slot_continual_replay_2/4/6/8/10` | 与 `slot_continual_once` 相同 | 对新轨迹做同一次更新，再对该回合开始前已存的回放批次做指定遍数的更新 |

每个持续回放臂在回合结束时，从最近 2048 条历史边中抽最多 64 条，一遍表示对这批固定样本执行一次优化器更新。第一个回合没有先前轨迹，因此只做一次新轨迹更新。当前回合在整个决策过程中使用进入该回合时的权重，最近写入的本回合节点仍可被检索。回合结尾的更新仅影响后续回合。各臂独立初始化，两个环境的经验独立。

`slot_episode` 和 `slot_continual_once` 同时改变了记忆继承范围及更新时点，适合比较两套策略的总体效果。`slot_continual_once` 和各回放臂共享更新时点，适合判断增加历史回放的效应。结构化对照采用同一个 Writer 和写入频率，减少 prompt 与写入时点带来的差异。

## 固定清单和任务判定

使用仓库内的 `navigation_slot_9b_manifest.json`。实验入口重新构建原生布局并核对布局哈希与每对端点的 BFS 距离。清单顺序固定，各臂在同一环境复用相同的 100 组起点、终点、初始朝向和 seed。每个环境在所有 episode 中固定墙和通道布局，起点与目标依清单变化。每个 episode 上限 384 次 Actor 决策。

| 环境 | 观测与动作 | 拓扑最短路 | 成功条件 |
|---|---|---|---|
| MiniGrid FourRooms | 224×224 第一人称 RGB。左转、右转 90°，前进一格 | 9–28 格 | 原生环境实际踩到绿格并终止 |
| MiniWorld 8×8 固定房间迷宫 | 224×224 第一人称 RGB。左转、右转 90°，前进一个相邻房间 | 9–45 个房间转移 | 原生环境判定到达红方块 |

最短路只数可通行边，转向仍计入实际动作预算。MiniWorld 端点筛选还要求拓扑路径长于曼哈顿距离，使任务需要绕行。Actor 输入使用公开 RGB 和动作反馈。端点坐标、最短路、拓扑图及原生 pose 用于清单或验收。固定布局结论适用于同图的新起终点组合。

清单 SHA256 为 `0bb0ca2183ff992c12205d87d5c1aea53d122757776d18433ce40769132d0171`。原生 MiniGrid 使用 `minigrid==3.1.0`。MiniWorld 使用现有 `miniworld==2.1.0` 和 `pyglet==1.5.31`；在 Linux 推理镜像使用既有 headless EGL/GL 依赖配置。保留现有 LangGraph 和支持结构化输出的 vLLM 镜像。

## 启动和产物

沿用上一轮 9B 工单的模型 `qwen3p5-vl-multimodal-geometry_xml_sft_9b` 和 checkpoint UUID `ea2bd8b1e741402c9c5c4f39f367c385`。模型服务需用该 `--served-model-name`，并核对挂载实际来自指定 checkpoint。`--base-url` 指向 vLLM 的 `/v1`。沿用原 `launch_slot_memory_primus.sh` 的视觉 vLLM 启动参数，使用相同模型副本。以下在 AgileCode 根目录执行。

```bash
# 在已存在的 9B endpoint 上运行一个实验臂
OMP_NUM_THREADS=2 python -m langgraph_agent.navigation_slot_eval run \
  --environment minigrid --arm slot_continual_replay_4 \
  --base-url http://127.0.0.1:8000/v1 --output-root "$RUN_ROOT"

# 16 个环境 × 实验臂组合分别写完后合并
python -m langgraph_agent.navigation_slot_eval aggregate --output-root "$RUN_ROOT"

# 两回合本地冒烟，使用实际 MiniGrid 和脚本响应，每回合上限 8 步
OMP_NUM_THREADS=2 python -m langgraph_agent.navigation_slot_eval run \
  --environment minigrid --arm slot_continual_replay_2 \
  --scripted --limit 2 --output-root "$SMOKE_ROOT"
```

`RUN_ROOT` 可使用当前 Primus job 的持久目录。独立 job 的结果按 `<environment>/<arm>/` 归集后执行 `aggregate`。每臂使用独立的新目录。保留 `run.json`、逐回合原始档案和 `summary.json` 便于排查。聚合要求完整的 100 回合、匹配的清单和 checkpoint 标识、零基础设施错误，并排除脚本冒烟结果。

- `experiment_result.json` 报告最后的 100 回合成功率、五个等长区段的成功率与平均距离、最后 20 回合成功率，以及更新和回放计数。
- `learning_curve.csv` 依实际评测顺序记录每个回合的成功、步数、继承更新次数、回放次数、累计成功率和最近 20 回合滚动成功率。比较同一序号范围内不同臂的结果，判断提升是否集中在前期或后期。
- `slot_consolidate` 事件显示当前回合的训练发生在最后一次决策之后。检查第 1 回合做一次新更新、回放为零；第 2 回合首次检索已经继承前一回合，结束后做一次新更新并执行对应遍数的回放。`slot_continual_once` 的历史回放计数应始终为零。

## 本地检查

```bash
OMP_NUM_THREADS=2 python -m pytest -q langgraph_agent/tests
```

本地原生 MiniGrid 用最短动作序列验证了两个不同端点实例的成功判定，并跑通两回合脚本请求和持续回放。MiniWorld 的布局、100 条最短路和 LangGraph 图在本地验证，原生渲染启动尝试遇到当前 macOS 执行环境的 pyglet 无屏幕错误。交接后的 Linux 环境应先做两回合 MiniWorld 原生渲染冒烟。真实 9B 推理和平台任务由后续执行者启动。
