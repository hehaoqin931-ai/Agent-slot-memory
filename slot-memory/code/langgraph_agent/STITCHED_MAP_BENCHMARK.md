# 多段重合 Episode 图拼接与最短路评测方案（Stitched Map Benchmark）

本文档定义 `langgraph_agent` 下一代导航记忆评测协议（**方案 A：`stitched`**），用于替代/升级当前过于简单的 `return` 评测任务，使评测能够真正区分**线性文本记忆（`structured`）**、**无相位观察图（`slot_graph_only`）**与**相位绑定 + Replay 认知地图（`slot_continual_*`）**。

---

## 1. 现状诊断：为什么当前 `return` 任务区分度不足

结合现有实现，当前 `return` 任务存在三处结构性局限：

1. **外出示范本身就是最短路**：`return_navigation.py` 中 `ReturnNavigation.reset()` 直接用 `shortest_actions`（MiniGrid）或 `room_actions`（MiniWorld `bfs_path`）生成外出路径。只要按原路倒推回去就是最优解，不需要合并图节点或搜索捷径。
2. **未在真实评测中收紧步数预算**：`memory_benchmark.py` 仅在 `--scripted` 冒烟模式下设置 `return_decision_limit = 8`，正式运行时沿用 384 步总上限，允许 Agent 靠试错慢慢走回起点。
3. **图读取只是单链 6 步展开，而非图搜索**：`slot_context.py` 中 `SlotContext._routes()` 仅从匹配节点出发，沿着 `SlotBank.outgoing`（键为 `(episode_id, step)`）向后顺序走最多 6 步。它既**不合并不同 episode 中重合的状态节点**，也**不在图上做最短路搜索**。

---

## 2. 方案 A 核心设计：多段重合绑定 + Replay → 跨段最短路推断

### 2.1 实验协议（每条 Trial Stream 3 个 Episode）

在固定布局（MiniGrid FourRooms / MiniWorld，同 `layout_seed=20261119`）上，每个评测样本（`trial`）分配一条**独立的 `memory_stream`**（如 `trial-001`），流内严格按顺序执行 3 个 episode（流之间可完全并发）：

1. **`demo_1`（示范段 1，`navigation_protocol="stitched_demo"`）**
   - 从起点 `A` 出发，经由交叉路口 `J`，到达终点 `D`（`A → ... → J → ... → D`）。
   - 全程由环境 `forced_action` 驱动，不调用 Actor；Writer 按正常窗口写 landmark，Episode 结束后触发 `SlotBank` 训练/整合。
   - **不经过** `B`。
2. **`demo_2`（示范段 2，`navigation_protocol="stitched_demo"`）**
   - 从起点 `E` 出发，经由同一交叉路口 `J`，到达终点 `B`（`E → ... → J → ... → B`）。
   - 同样由 `forced_action` 驱动，结束后触发 `SlotBank.consolidate()`（含 `replay`），让 Binder 把 `demo_1` 与 `demo_2` 中重合状态 `J`（及周边邻域）的相位对齐。
   - **不经过** `A`。
3. **`query`（测试段，`navigation_protocol="stitched_query"`）**
   - 将 Agent 放在 `A`（朝向与 `demo_1` 起点一致），任务目标为到达 `B`（提供目标处的关键观测/landmark 提示，不提供坐标或动作答案）。
   - 无 `forced_action`，全程由冻结 Actor 决策；**步数上限严格卡死**为：
     $$\text{decision\_limit} = \lceil 1.3 \times \text{optimal\_actions}(A, B) \rceil + 2$$
   - 任何单一示范段都未连通 `A` 与 `B`；只有在认知地图中正确对齐交叉节点 `J` 并搜索出 `A → J → B` 的最短路，才能在步数预算内到达 `B`。

### 2.2 为什么能精准检验“学到的图”

- **`window`**：只看 `query` 当前短窗口，无跨段记忆（下界）。
- **`structured`**：即使允许读取同流 `demo_1` / `demo_2` 的文本 landmark，由于文本按 episode 线性记录且视觉描述存在局部歧义，很难在严格步数预算内手动推理出跨段拼接路径。
- **`slot_graph_only`**（`slot_read_phase=False`）：仅靠原始观测相似度（8×8 量化 RGB / 词袋）合并节点。在视觉相似的走廊/路口（aliased states）容易把不同物理位置误合并，导致搜出错误捷径。
- **`slot_continual_once` / `slot_continual_replay_4`**：结合相位余弦相似度与转移预测一致性的节点对齐 + replay，能准确把 `J` 缝合在一起并搜出真实跨段最短路。

---

## 3. 清单（Manifest）与拓扑采样规范

在 `navigation_slot_eval.py` 中新增构建函数 `build_stitched_manifest(layout_seed=20261119, order_seed=20261211)`（或独立模块 `stitched_manifest.py`），生成 `stitched_slot_manifest.json`（含 `manifest_sha256` 校验）。

### 3.1 采样约束（每个 Trial）

在给定连通图 `G`（MiniGrid `floor_graph` 或 MiniWorld `MazeGeometry.adjacency`）上采样五元组 `(A, D, E, B, J)`：

1. **可达与分段最短路**：`demo_1` 路线为 `bfs(A, J) + bfs(J, D)[1:]`，`demo_2` 路线为 `bfs(E, J) + bfs(J, B)[1:]`。
2. **禁止单段直达**：`B not in path(demo_1)` 且 `A not in path(demo_2)`。
3. **非平凡距离与跨段效率**：
   - `d_opt(A, B) > 8`（格点距离，沿用 9B 评测非平凡门槛）；
   - `d_stitch = d(A, J) + d(J, B)` 满足 `d_stitch <= 1.2 * d_opt(A, B)`（保证经由 `J` 确实是一条高质量捷径）；
   - `A, D, E, B, J` 互不相同，且 `demo_1` 与 `demo_2` 长度均 `>= 6` 步。
4. **动作级预算基准**：预先用 `room_actions` / `shortest_actions` 计算 `optimal_actions(A, B)`（含转向步数），写入 manifest 的 `optimal_action_steps` 和 `decision_limit`。
5. **规模与分组**：每个域（`minigrid`、`miniworld`）采样 60~100 个 trial，按 `optimal_action_steps` 分组（如 `short` / `medium` / `long`）。

### 3.2 Manifest JSON Schema 示例

```json
{
  "schema_version": 1,
  "protocol": "stitched_v1",
  "layout_seed": 20261119,
  "order_seed": 20261211,
  "trials_per_domain": 60,
  "domains": {
    "minigrid": {
      "layout_sha256": "...",
      "env_config": {"layout_seed": 20261119},
      "trials": [
        {
          "trial_id": "minigrid-stitched-001",
          "junction": [9, 7],
          "demo_1": {"start": [2, 3], "via": [9, 7], "goal": [15, 2], "heading": 0},
          "demo_2": {"start": [3, 15], "via": [9, 7], "goal": [16, 14], "heading": 1},
          "query": {
            "start": [2, 3],
            "goal": [16, 14],
            "heading": 0,
            "optimal_cell_distance": 18,
            "optimal_action_steps": 24,
            "decision_limit": 34
          }
        }
      ]
    }
  }
}
```

---

## 4. 核心模块改动清单

### 4.1 认知地图缝合与图搜索（`code/langgraph_agent/slot_context.py` + 可选 `cognitive_map.py`）

这是让 Actor 真正用上“学到的图”的核心改动，需替换当前 `SlotContext._routes()` 的 6 步单链展开：

1. **目标描述/节点检索**：
   - 新增 `_goal_candidates(goal, step)`：用 `goal` 文本（及 query 传入的目标 landmark 线索）的 embedding `self.bank.embed([goal])[0]` 与 `bank.nodes` 中可访问节点的 `node.content` 计算余弦相似度，选出 top-k（如 `k=3`）高置信度目标节点。
2. **认知地图节点缝合（Graph Stitching）**：
   - 对当前 `bank` 中所有已提交节点 `V`（限定同一 `memory_stream` 且若在当前 episode 则 `index <= step`）构建有向图：
     - **真实转移边**（权重 = 1）：来自 `bank.outgoing` 的 `(u, action, v)`。
     - **等价缝合边**（权重 = 0，或通过 Union-Find 合并簇）：计算节点对 `(u, v)`（通常来自不同 episode 或间隔 `>= 3` 步）的相似度：
       - 若 `self.read_phase` 且 `bank.optimizer_steps > 0`：
         $$s(u, v) = 0.35 \cdot \langle \text{obs}_u, \text{obs}_v \rangle + 0.65 \cdot \frac{1}{D}\sum_{d=1}^{D}\cos(\phi_{u,d} - \phi_{v,d})$$
       - 若 `not self.read_phase`（`slot_graph_only`）：
         $$s(u, v) = \langle \text{obs}_u, \text{obs}_v \rangle$$
       - 当 `s(u, v) >= stitch_threshold`（建议默认 `0.88`，可配置并作为消融超参）时，在 `u` 与 `v` 之间建立等价跳转（注意：在有向动作空间如 MiniGrid/MiniWorld 中，只有当两者朝向一致或后继观测特征兼容时才允许零代价合并；或者将节点近似为 `(cluster_id)` 后允许在簇内接续后续真实边）。
3. **最短路搜索（0-1 BFS）**：
   - 以 `self.previous_matches`（当前所在位置的高分匹配节点）为源点集，以 `_goal_candidates` 为终点集，在缝合图上运行 **0-1 BFS**（真实边代价 1，缝合跳转代价 0）。
   - **解除 6 步上限**（如设最大搜索深度 `max_hops=48`），返回最短路径的：
     - 完整动作序列（截断前 12 步用于提示，同时输出总预估步数 `estimated_steps`）；
     - 跨段缝合点列表（`stitched_via`: 如 `demo_1@step_14 -> demo_2@step_9`）；
     - 终点 landmark 与观测摘要。
   - 若未找到到达目标簇的路径，回退到原有的局部前向展开，确保兼容性。
4. **审计日志（`memory_fetch` 事件）**：
   - 在 `ranking` audit dict 中增加：
     - `stitched_pairs_count`: 缝合的等价节点对数量
     - `planned_route_found`: bool，是否搜到从当前位置到目标的图路径
     - `planned_route_hops`: 最短路跳数（未搜到则为 `None`）
     - `cross_episode_stitch_used`: bool，搜出的最短路是否跨越了多个 episode

### 4.2 示范与测试环境协议（`code/langgraph_agent/stitched_navigation.py` & `environments.py`）

1. **新增 `StitchedNavigation` 包装器**（参考 `return_navigation.py`）：
   - `navigation_protocol == "stitched_demo"`：
     - `reset(spec)` 根据 `options['start']`、`options['via']`、`options['goal']` 生成两段拼接动作序列 `demo_actions = path(start -> via) + path(via -> goal)`。
     - 每步校验 `action == demo_actions[index]` 并返回下一个 `forced_action`；走完最后一步时校验到达 `goal` 并置 `terminated = True`（供 `runtime.py` 正常结束并调用 `session.consolidate()`）。
   - `navigation_protocol == "stitched_query"`：
     - `reset(spec)` 初始化到 `start` 与 `heading`，不设 `forced_action`。
     - `step(action)` 累计 `decision_steps`，当 `decision_steps >= options['decision_limit']` 且未到达 `goal` 时置 `truncated = True`。
2. **`environments.py` 接入**：
   - 在 `create_adapter` 中支持 `navigation_protocol in ('stitched_demo', 'stitched_query')` 时用 `StitchedNavigation` 包装原生 MiniGrid / MiniWorld adapter。

### 4.3 流内调度与基线公平性（`code/langgraph_agent/runtime.py` & `memory_benchmark.py`）

1. **多段共享流 + 跨 trial 隔离**：
   - 在 `memory_benchmark.py` 的 `make_plan` 中，为每个 `trial` 生成 3 个 `Episode`：
     - `{trial_id}__demo1`、`{trial_id}__demo2`、`{trial_id}__query`
     - 三者共享同一个 `memory_stream = trial_id`（不同 trial 之间 `memory_stream` 不同，确保互不污染）。
   - 确保 `runtime.py` 对同一 `memory_stream` 严格按列表顺序串行执行（当前 `runtime.py` 第 470 行按 `('stream', spec.memory_stream)` 分桶串行，已天然满足此需求）。
2. **`slot_episode` 与 `structured` 臂的处理**：
   - **`stitched` 协议要求跨 `demo_1/demo_2` 继承记忆**，因此 `slot_continual_once`、`slot_continual_replay_4`、`slot_graph_only`（需支持 `continual` 继承，仅关闭 `slot_read_phase`）均应保留流内跨 episode 继承。
   - **`structured` 基线公平性**：确认 `runtime.py` 中 `structured` 臂在同 `memory_stream` 下是否将 `demo_1`/`demo_2` 的 `historical_landmarks` 传递给 `query` 回合。如果目前 `structured` 每回合清空，需在 `memory_benchmark.py` / `runtime.py` 中为 `structured` 启用同流 `landmarks` 继承（`structured_continual` 语义），否则基线完全看不到示范信息，对比会失去说服力。
   - **目标提示注入**：`demo_2` 到达 `B` 时，需让 Writer/Node 记录下目标处的观测或显式 landmark（例如环境在到达 `demo_2` 终点时在 `feedback` 中给出固定语义路标，如 `"Reached landmark: target_beacon"`，且 `query` 的 `spec.task` 为 `"Navigate to target_beacon using the learned map."`），这样 `SlotContext._goal_candidates` 和 `structured` 都能通过同一公开信息定位目标，避免信息不对称。
3. **新增 `--navigation stitched` 与评测指标**：
   - `memory_benchmark.py` 的 `--navigation` 增加 `'stitched'` 选项（并可传 `--stitched-manifest`）。
   - `episodes.csv` 过滤或标注 `role in ('demo', 'query')`；`benchmark_summary.json` 仅对 `role == 'query'` 计算主指标：
     - `success_rate`
     - `mean_spl`：$\frac{1}{N}\sum \text{success}_i \cdot \frac{\text{optimal\_action\_steps}_i}{\max(\text{query\_steps}_i, \text{optimal\_action\_steps}_i)}$
     - `median_path_ratio`：`query_steps / optimal_action_steps`
     - `cross_episode_stitch_rate`：`memory_fetch` 中成功搜出跨段路径的回合占比。

---

## 5. 验收与单元测试计划

在 `code/langgraph_agent/tests/test_stitched_navigation.py` 中实现以下本地无 LLM 可运行的回归测试：

1. **`test_stitched_manifest_topology_and_disjoint_demos`**：
   - 验证 MiniGrid 与 MiniWorld 生成的每个 trial 满足 `B not in demo_1`、`A not in demo_2`、`via == J` 确实在两段路径上、`d_stitch <= 1.2 * d_opt` 且 `decision_limit` 严格大于 `optimal_action_steps`。
2. **`test_stitched_demo_and_query_protocol`**：
   - 使用原生 MiniGrid adapter（及 MiniWorld 拓扑校验）跑通 `demo_1 -> demo_2 -> query`，验证 `demo_1/demo_2` 到达各自终点、`query` 超过 `decision_limit` 时正确 `truncated`。
3. **`test_cognitive_map_01bfs_finds_cross_episode_shortcut`**：
   - 构造一个合成或真实特征的 `SlotBank`，写入 `demo_1`（`A -> J -> D`）和 `demo_2`（`E -> J -> B`），调用 `consolidate(replay_passes=4)` 后，验证：
     - `SlotContext.fetch()` 能把 `demo_1` 和 `demo_2` 的 `J` 缝合起来；
     - `_routes()` 搜出的最短路是从 `A` 经 `J` 到 `B`，而不是继续走向 `D`；
     - 审计字段 `cross_episode_stitch_used == True`。
4. **`test_aliased_junction_distinguishes_slot_from_graph_only`**：
   - 构造两个观测特征高度相似但前驱上下文不同的假交叉点 `J_fake` 与真交叉点 `J_real`，验证 `slot_graph_only`（无相位）可能错连，而经过相位绑定与 replay 的 `slot` 能正确区分并搜出通往 `B` 的有效路径。
5. **`test_memory_benchmark_stitched_scripted_smoke`**：
   - 运行 `memory_benchmark.py run --suite minigrid --navigation stitched --arm slot_continual_replay_4 --scripted --limit 2`，验证 `demo` 回合不计入 `scored`、`query` 回合正确输出 `spl` 与 `path_ratio`。

---

## 6. 回迁 `MWM/AgileCode` 注意事项

按照 `AGENTS.md` 规范：
- 保持 `experiments.*` 与 `langgraph_agent.*` 顶层导入结构，在 `code/` 根目录执行测试：
  ```bash
  cd code
  OMP_NUM_THREADS=2 python -m pytest -q langgraph_agent/tests
  ```
- 实现并单测通过后，将新增/修改文件回迁至 `MWM/AgileCode/langgraph_agent/` 对应分支并在原环境补跑 MiniWorld / GPU 冒烟测试，不要反向覆盖本仓库。
