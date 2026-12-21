# Online slot map 与 PPO

DoorKey 试验把 online binder 回放和 actor 的 PPO 更新放在同一个循环。Actor 从当前策略采集真实轨迹，逐轮追加真实观察边。Slot 模式沿用外部内容库和冻结文本 embedding，持续用累计真实边优化 binder，并在每次更新后重绑现有节点。图 rollout 使用更新前的同一个 actor 从记忆根节点重新采样动作，重新计算行为概率和 GAE。

| 模式 | 真实 PPO 输入 | 图上 PPO 输入 | 地图更新 |
|---|---|---|---|
| `real` | 当前 actor 的真实样本 | — | — |
| `graph` | 当前 actor 的真实样本 | 已观察边 | 按布局累计观察图 |
| `slot` | 当前 actor 的真实样本 | 已观察边，相位推断补充少量未知边 | 累计图，在线优化 binder |
| `frontier` | 当前 actor 的真实样本 | 同 `slot` | 第二轮起将 1/4 真实步用于 frontier 和不确定边采样 |

Frontier 从真实初始状态出发。先沿观察图里的路径到达有较多未尝试动作的节点，然后优先探测候选后继距离接近的动作。走到 frontier 的动作也计入真实预算，同一采集块内会记录已经探测的边。探索轨迹进入地图和 binder 回放，PPO 的真实部分使用 actor 策略采集的轨迹。

推断目标只从当前布局已观察状态中选。推断只应用于转向和前进，要求阶段匹配、最近相位弦距不超过 0.65，且至多为第二近距离的 0.7 倍。已观察边允许终止和成功奖励。未知动作在图 rollout 中截断当前段，之前的有效一步仍可 bootstrap。图上的可用边会影响实际进入 PPO 的想象样本分布。训练结束后另行从真实环境重放抽样的推断边，核验精确后继。核验结果只用于诊断。

## 复现

```bash
python -m experiments.slot_memory_map.slot_ppo --mode slot --seed 0 --output /tmp/slot_ppo
python -m experiments.slot_memory_map.test_slot_ppo
```

默认环境是 MiniGrid DoorKey 6×6。每轮四个 64 步真实采集块，最多采样 256 条有效图转移，PPO 固定 16 个 64 样本的 minibatch 更新。混合组每个 minibatch 各取 32 个真实和图样本。两组 slot 模式每轮多做 48 次 binder 更新，优化器状态跨轮保留。报告中的 6,144 是 24 轮的真实训练步数，评测和训练结束后的推断核验单独执行。

Actor 使用同一套结构化观测。输入含当前阶段、当前子目标在 agent 坐标系下的相对位置和前方阻挡标记。训练奖励使用子目标距离和任务阶段的势函数塑形，留出评测按 MiniGrid 的真实成功标记计分。训练从随机策略起步。所有组使用同样的 8 个训练布局与 12 个拓扑留出布局。每次留出评测在每个布局采样三局、贪心执行一局，每局上限 96 步。

运行目录中可读到逐轮指标、actor 参数、binder 参数和记忆快照。`layout_edges.json` 保留布局限定的观察边、终止标记和访问次数。`slot_graph.json` 是跨布局文本记忆索引，便于检查绑定和引用。
