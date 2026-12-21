# LangGraph Slot Memory Agent

ScienceWorld 和 MiniWorld 共用同一套 Slot 写入、绑定与读取。`memory_representation: "slot"` 启用，`slot_scope` 选择单回合隔离（`episode`）或跨回合持续学习（`continual`）。Actor 与 `landmark_v2` Summary LLM 在运行期间保持冻结。在线梯度更新只作用于 CPU 上的相位 Binder。

MiniGrid 与 MiniWorld 的 9B 固定布局实验使用同一套写读机制，另提供按回合结束更新和回放的调度。实验矩阵与启动步骤见 [VISUAL_SLOT_9B_EXPERIMENT.md](VISUAL_SLOT_9B_EXPERIMENT.md)。

## 在线读写

```mermaid
flowchart TD
    O[公开观测与动作回执] --> C[因果观测特征]
    O --> S[窗口 Landmark 摘要]
    C --> W[提交实际动作边]
    S --> W
    W --> B[拟合 Binder 与重绑]
    P[历史回放] --> B
    B --> R[相位定位与路线查询]
    C --> R
    R --> A[Actor]
    A --> O
```

1. `obs:i` 位于 `action:i` 之前，`obs:i+1` 是该动作返回的公开观测。每个原始步节点的稳定审计 ID 为 `(episode_id, i)`，同时按规范化状态相似度（`slot_merge_threshold`，默认 `0.985`）聚合到共享拓扑状态节点 `state_id`（`S0000...`），构成多动作出边多重图 `graph_edges[state_id][action] -> Counter[dst_state]`、`blocked_actions[state_id]` 与可逆转向边 `reversible_edges`。活动回合保留全量已提交节点与逐跳审计溯源。
2. 第 0 步、每 `memory_batch` 步和未提交的终止尾段运行一次 `landmark_v2`。摘要挂到有明确观测证据的节点，`written_at` 记录最早可用时刻。窗口边界共用一个节点。LLM 返回无效摘要时，写入实际已归档的观测和边，并记录摘要错误。未执行的动作和相位推断桥接边绝不写入观察多重图。
3. **路径无关闭环（Loop Closure）与多尺度视觉表征**：纯空间移动（`LEFT`/`RIGHT`/`FORWARD` 且反馈为 `moved`/`blocked`/`turned`）从 `0.9` 指数衰减历史回执中解耦，确保异路径重访同一路口/房间时拥有相同的规范化状态向量与绑定相位；非移动操作命令（如 ScienceWorld 拿起不同杯子）保留归一化回执历史以区分隐状态。文本端使用冻结词项哈希；视觉端使用 `16×16` 全局色度 + `8×8` 中央凹（fovea）细粒度色度 + `8×8` 水平/垂直亮度梯度（门洞边缘对比度）多尺度公开 RGB 描述子，不读取任何私有模拟器坐标或档案路径。
4. Router 学习八维周期相位（8-torus）。转移模型使用当前相位、完整动作文本和首词的冻结向量学习相位增量。`open cupboard`、`pick up glass cup` 等完整自由文本命令保留其参数，并按实际观测后继训练。`slot_actions` 仅用于未尝试动作与 Frontier 探测提示。每批次使用周期距离损失和候选后继对比损失更新 Router 与转移模型。训练后，历史节点通过同一 Router 重新绑定。
5. **双门控重排、跨轨迹多跳规划与原生 `memory` 契约**：
   - **预热与弦距比双门控**：每次 Actor 调用前计算直接相位与动作预测相位，但仅当优化器步数达到 `slot_warmup_steps`（默认 `32`）且 8-torus 最近邻与次近邻弦距比 $d_1 / d_2 \le \text{slot\_phase\_ratio\_gate}$（默认 `0.7`）时才允许相位分数参与重排或作为规划推断桥接；未过门控时自动退化为纯观察多重图 + 原始相似度排序（`slot_graph_only` 下界保护，计入 `phase_gated_reads`）。
   - **多跳拼接与可逆返航规划**：`SlotBank.plan` 在已验证拓扑多重图、可逆转向与过门控推断桥上运行 Dijkstra 多跳最短路，支持跨回合路线拼接（$A \to B$ + $B \to C \implies A \to C$）与 `nearest_frontier` 探索引导；在 90° 离散步进导航（MiniGrid 与 `room_step=True, turn_step_deg=90` 的 MiniWorld）中，`SlotSession` 同时基于公开动作与公开 `moved/blocked/turned` 回执维护内禀可逆位姿图，为 `return` 示范折返提供精确的 `return_to_start` 最短路规划。
   - **原生 `memory` 头部注入**：在视觉导航提示中，`attach_context` 原地替换头部的 `memory = null` 为按优先级裁剪（不超过 `memory_bytes`）的结构化 JSON（含 `recommended_plan`、`current_place`、`untried_in_recorded_matches`、`historical_matches`、`observed_routes` 等），与 `nav_prompts.py` 的 Actor System Prompt 契约严格对齐。

ScienceWorld 中，当前画面可能只包含同一个厨房。实际执行 `pick up glass cup` 和 `pick up metal cup` 后，回执特征及动作预测可以指向不同的历史相位和结果。MiniWorld 与 MiniGrid 中，当前视角可以闭环匹配历史路口节点，拼接不同轨迹走过的走廊段，或在示范折返点直接读取验证过的返航下一步动作。

## 跨 Episode 学习

| 范围 | 继承内容 | 调度 |
|---|---|---|
| `episode` | 每个 episode 从相同初始化开始，批次间回放当前回合的边并维护回合内拓扑多重图/位姿图 | 可并行 |
| `continual` | 同一环境域与 `memory_stream` 内保存 Binder、优化器、跨回合拓扑多重图（`state_vectors` / `graph_edges` / `blocked_actions`）与真实边回放缓存；下一回合第 0 步即可跨轨迹拼接路线 | 同一 stream 内按 manifest 顺序串行，不同 stream 可并行 |

回放默认保留最近 2048 条已提交转移，每批最多抽 32 条，优先从较早 episode 抽样，剩余名额用当前 episode 的旧边。新数据组和回放组各占训练损失的一半，有新边才执行更新。回合结束时清理超出缓存保留范围的节点并重建多重图，原始档案保持完整。`slot_replay_samples: 0` 关闭回放优化，仍保存权重和历史读取。跨 episode 继承限于同一运行进程，进程重启需要重新初始化。

| 文件 | 责任 |
|---|---|
| `slot_binding.py` | 开放词表动作编码、Binder 与预测、拓扑状态合并多重图、多跳 Dijkstra / Frontier 规划器、优化与回放 |
| `slot_context.py` | 多尺度因果特征、路径无关闭环、内禀可逆位姿图、预热+弦距比门控检索、路线拼接与原生 `memory` 头部注入 |
| `config.py` | `slot_warmup_steps`、`slot_phase_ratio_gate`、`slot_merge_threshold` 等运行期配置与校验 |
| `runtime.py` | LangGraph 写入与读取、回合与多 stream 调度、逐回合产物与门控统计汇总 |
| `episodic_summary/landmark_prompt.py` | 抽取带可追溯证据的 landmark |
| `launch_slot_memory_primus.sh` | 评测臂配置、环境预检、推理启动及结构化结果 |

## Primus 工程处理

| 依据 | 处理 |
|---|---|
| `1b28dbd4` 修复 pip 内部镜像可达性 | 保留镜像探测与可达镜像回退 |
| `01b0a100`、`2cf5d841` 补齐 `text_agent` 并同步 ScienceWorld Prompt 接口 | GPU serving 前导入实际代码和写入 prompt 源文件及哈希 |
| `5e410a5f` 补 Java，本地另复现 Py4J 启动阻塞 | Java、jar、构建 manifest、首个 reset 和 `look around` 均在有超时的预检中完成 |
| `c202f649` 给 ScienceWorld vLLM 限制并发序列 | 保留默认 32，支持 `SLOT_VLLM_MAX_NUM_SEQS` 与显存比例调节；进程提前退出时立即输出相应日志 |
| 旧 launcher 从 ScienceWorld 的嵌套 `summary.json` 读取顶层计数，并且 CLI 在基础设施错误后仍返回成功 | 读取 `job_summary.json` 中的运行统计。单独记录 `infra_errors`、Binder 更新与检索计数。基础设施失败使 CLI 返回非零并保留已生成结果 |

`SLOT_EPISODES=2` 可限制两个环境的试跑长度。`SLOT_ARMS` 默认 `structured,slot,slot_continual`，可以显式加 `slot_no_phase`（保留写入、学习与观察路线，关闭决策读取的相位项）和 `slot_continual_no_replay`（保留持续权重和历史读取，关闭回放梯度）。做效用对照时固定 manifest、episode 顺序、Actor、写入窗口和预算，并为各臂使用相同并行度。做跨回合学习评估时同时报告前缀与后缀表现，并分开报告同任务新 variation 和新任务迁移。

## 验收与产物

```bash
OMP_NUM_THREADS=2 python -m pytest -q langgraph_agent/tests
bash -n langgraph_agent/launch_slot_memory_primus.sh
```

- `episodes/<id>/slot_memory.json` 包含所有已归档边、末次重绑后的相位、各窗口 `mean_phase_shift_rad` 和跨回合继承、训练、回放计数。ScienceWorld 的原始运行目录位于 `conditions/<condition>/`。
- `slot_write` 事件显示窗口训练是否发生。`memory_fetch` 事件包含真实动作、预测相位、相位开关、实际匹配和同一候选集上的无相位排序。`phase_reranked_reads` 统计相位是否改变候选顺序。
- 本地测试使用脚本 Actor/Writer 和真实 CPU Binder。覆盖两种环境的图路径、摘要失败时的真实边、相同观测的动作条件检索、前序 episode 可见性、回放消融和基础设施失败汇报。原生 ScienceWorld 本地启动检查止于 Py4J 的 JVM 监听被沙箱拒绝。策略成功率、跨 variation 泛化和视觉重定位质量留待运行真实模型的配对评测。

### T2.6 MiniWorld ablation

Run the offline alignment probe against a labeled frame manifest before setting
the VLM merge threshold. The manifest contains `queries`, an optional `task`,
and `frames` with `image` (relative to the manifest), `room_cell`,
`heading_quadrant`, `visible_landmarks`, and a `split` of `calibration` or
`evaluation`. Split by capture trajectory. Pose labels are used only for
offline evaluation.

```bash
python -m langgraph_agent.vlm_alignment_probe --manifest "$FRAME_MANIFEST" \
  --checkpoint "$NAV_MODEL" --output "$OUT/alignment_probe.json"
```

For the matched benchmark, use `slot_pixel_hash`, `slot_vlm_aligned`, and
`slot_vlm_landmark_episode`. Pass the same manifest, actor checkpoint, and
`--navigation return` to all three arms. The two VLM arms require
`--slot-encoder-model-path "$NAV_MODEL"`, plus the calibrated
`--slot-encoder-layer` and `--slot-merge-threshold`. For the continual
`--navigation seek` test, pass the same `--slot-continual-replay-passes` to each
arm. The actor server and the truncated HF encoder share a checkpoint. The
encoder runs additional forward passes in the benchmark process without
generating tokens.

## 多调用范式 Agent

共享相位内核和 Crafter 运行入口见 [Slot Memory Agent Framework](../crafter_agent/README.md)。
`memory_representation: "slot"` 下显式设置 `slot_invocation_mode` 可选用
`passive_structured`、`nonthinking_inject` 或 `react_tool_call`。
既有评测清单省略该字段时沿用原来记录的调用协议。
