# ScienceWorld 和 MiniGrid 的结构化记忆写入器

运行器使用 LangGraph 编排 `infer → validate → commit`。失败最多修复一次，仍失败则记录未写入区间并保留上次成功的记忆。模型通过可替换的异步接口注入。现有 LangGraph Actor 和 MiniGrid 采样器保留自己的入口。

## 接口

| 接口 | 合约 |
|---|---|
| `adapters.scienceworld` | 读取 LangGraph 的单回合档案，包括 `manifest.json`、`observations/`、`transitions/`。只取公开观测与实际动作。动作菜单需要显式开启。 |
| `adapters.minigrid` | 读取 `vlm_minigrid` P0 的 `env_*.jsonl`，按 episode 及 `obs_ref` 取图。默认看 RGB 和实际动作。 `assisted` 加上局部可见文字、库存及公开反馈。P0 的末次动作有执行记录，但通常没有对应的最后一张结果图。 |
| `SummaryWriter.run` | 对单回合档案写初始状态、显式事件、定期批次和最后一个可用观测。传入 `event_steps` 时，这些步数同时用作触发和候选关键帧。 |
| `SummaryWriter.write_window` | 给在线调用方的单次写入入口。调用方持有 `empty_memory()` 或上次返回的 `memory`，并传入已收到的公开轨迹前缀、批次起点和目标步。调用方保留成功结果并管理游标及事件检测。 |
| `slot_states` 和 `slot_segments` | 确定性渲染的绑定文本与连续单步片段。把片段的 `observations` 和 `actions` 交给 `SlotMemory.record_episode`，调用方先检查 Binder 的注册动作表。跨稀疏端点的原始动作序列仍在 `source_trace` 中。 |

共用的英语 Prompt 与 few-shot 见 [prompts.py](prompts.py)，严格类型定义见 [contracts.py](contracts.py)。原始证据、已知事实和不确定性保留在记忆里。任务相关假设留在 patch 的 `attention`，执行日志和状态节点均由程序组装。绑定文本去掉证据编号，并配有事实总数与开放词汇名额。实体归并目前由模型依据证据提议，稳定性需在真实轨迹上评测。

单回合和批量回放都可选 `--prompt-version landmark_v2`。新版英文 [Prompt 与示例](landmark_prompt.py) 沿用四字段 JSON，用 `obs_N` 锚定逐步 landmark，`uncertainties` 和 `attention` 返回空数组。`state_v1` 是默认对照。评测抽取质量时读取 `writes[].patch` 中的证据级输出。当前 `slot_states` 仍由原有 reducer 生成，逐步 landmark 的 episode 导出需要单独接入。

默认每 8 个转移写一批，图像每批最多 4 张，先取目标帧、显式回查帧、事件帧及边界帧。每个请求只能引用目标步当时已收到的证据。若需要回查，另跑一份输出并用 `--focus` 配合一个或多个 `--evidence`。自动分叉检测、地图迁移和在线 Actor 挂载由后续集成处理。档案的图像引用需保留到回查完成。

## 入口示例

在 AgileCode 根目录下运行。以下示例会在显式提供端点时发送推理请求。MiniGrid 的逐步绑定检查可以用 `--interval 1`。默认稀疏模式只在相邻两个状态都成功写入时导出单步边。

```bash
python -m langgraph_agent.episodic_summary scienceworld /path/to/episodes/sw-demo \
  --endpoint http://localhost:8000/v1 --model MODEL --revision REVISION \
  --output /tmp/episodic-sw.json

python -m langgraph_agent.episodic_summary minigrid /path/to/env_000.jsonl \
  --episode 0 --view rgb --goal "Unlock the door and reach the goal tile." \
  --endpoint http://localhost:8000/v1 --model MODEL --revision REVISION \
  --output /tmp/episodic-minigrid.json
```

CLI 使用现有 `AsyncBatcher` 和冻结会话的模型版本标记。 `--revision` 应填实际部署的模型版本。 `--backend sglang` 切换结构化输出协议。部署环境需要现有 LangGraph 依赖以及 Pydantic 2。

本地轻量检查使用虚构轨迹和模拟生成响应。

```bash
python -m pytest -q langgraph_agent/tests/test_episodic_summary.py
```
