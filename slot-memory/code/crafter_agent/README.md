# Slot Memory Agent Framework

默认入口是 Crafter 的 `passive_structured`。同一个 SlotMemoryBackend 为被动注入、非思考紧凑注入和 ReAct 提供观察边、相位读出和经过核验的规则。Crafter 重新生成地图时保留去坐标的学习权重、经验重放和语义规则。固定布局的连续流可显式保留空间图。

| 模式 | 记忆预算 | Actor 协议 |
| --- | --- | --- |
| `passive_structured` | 600 | 参考 Crafter 方案的五字段 JSON |
| `nonthinking_inject` | 默认 350，最大 450 | 禁用 thinking，三字段 96 token 或 action-only 32 token |
| `react_tool_call` | 首屏最多 80，首屏和工具合计默认 600 | JSON 信封或原生工具，默认最多三次查询和一次最终行动 |
| `legacy_action_hint` | 600 | Crafter 以有观察记录的动作做建议消融。LangGraph 显式选择此模式时走历史实现 |

在 AgileCode 根目录或 GitHub 的 `code/` 目录运行。

```bash
python -m pip install -r crafter_agent/requirements.txt
OMP_NUM_THREADS=2 python -m pytest -q crafter_agent/tests

python -m crafter_agent --mock --seeds 42 43 --steps 30 --output /tmp/crafter-slot-passive
python -m crafter_agent \
  --mock --config crafter_agent/configs/invocation/nonthinking_inject.yaml \
  --seeds 42 43 --steps 30 --output /tmp/crafter-slot-compact
python -m crafter_agent.scripts.run_ablation_suite --smoke --output /tmp/crafter-slot-ablations
```

本地 `--mock` 使用真实 Crafter、CPU 相位学习和脚本 Actor。它用于发现协议和环境问题。各 arm 的 `run.json`、`metrics.json` 和 `episodes/*/trajectory.jsonl` 留存种子、决策和写入数据。配对矩阵的 `contrasts.csv`、`report.md` 使用配对 Bootstrap、符号检验和二值 McNemar 检验，并在比较族内做 Holm 校正。完整矩阵的统计单位是跨局 stream。mock 报告按回合做工程对照。

## Primus 上的冻结模型验证

先启动 vLLM 或 SGLang 服务。相位内核仍用 CPU，冻结模型服务使用 GPU。默认文本嵌入器为 all-MiniLM-L6-v2，部署环境应安装 `sentence-transformers` 并准备模型缓存。OpenAI-compatible 端点密钥通过 `VLM_API_KEY` 读入。本地可用同一个模型与种子清单逐 arm 验证。

```bash
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export VLM_MODEL=served-model-name

python -m crafter_agent \
  --config crafter_agent/configs/vlm_vllm.yaml \
  --config crafter_agent/configs/invocation/react_tool_call.yaml \
  --seeds 42 --steps 30 --output "$PRIMUS_SAVE_CHECKPOINT_DIR/slot-react-smoke"
```

用 `configs/invocation/passive_structured.yaml` 和 `configs/memory/none.yaml` 验证无记忆臂。同一个调用去掉 `none.yaml` 验证 Slot 臂。用 `nonthinking_inject.yaml` 验证紧凑臂。SGLang 通过配置把 `vlm.backend` 改为 `sglang`。切换原生工具时设 `invocation.react_protocol: native_tools` 并启用服务器工具解析。建议从逐步 JSON 合法率、工具参数有效率、`reasoning_only_truncation` 和 `thinking_param_supported` 核对真实服务。

## 现有 LangGraph 入口

配置 `memory_representation: "slot"` 后，通过 `slot_invocation_mode` 显式选择三种新模式之一。ReAct 在 Actor 和 `slot_tool_exec` 节点间循环，只有最终行动推进环境。历史配置省略该字段时复用历史评测链。对同一固定地图的串行流，设 `slot_scope: "continual"`、`slot_layout_persistent: true`，并提供统一的 `memory_stream`。新内核的重放和预热门槛可在 `slot_framework_options` 配置。

## 实现口径

- `SlotMemoryBackend.save/load` 记录嵌入签名、相位权重、优化器、采样状态、图和重放。独立 Crafter CLI 每次从新的实验流开始。
- Mem0、MemoryBank、HippoRAG 和 Reflexion 是基于计划的本地对照实现。真实服务运行时，Mem0 用模型选择 CRUD，MemoryBank 和 Reflexion 用模型选择可引用的已核验回执。工具读出只返回证据，不把推断边写入观察图或回放器。
- S6 单独用 Actor 自述污染语义记忆并标为未核验，转移图和重放继续来自环境回执。
- 备选动作有历史证据时优先使用观察。没有观察时，合取弦距、最近邻间隔和软置信度门槛。局内位置和跨局学习向量分开。

## Unified Crafter v2

Use `python -m crafter_agent.unified` for the shared four-frame, coordinate-free observation contract and the seven-backend experiment. The existing `python -m crafter_agent` commands still run the historical evaluation.

Every decision starts with the same closed-vocabulary visual perception request. The actor then receives automatic evidence or queries it through up to three ReAct tool attempts. Thinking is a separate flag. Both modes share a 600-token evidence cap. The initial frame is left-padded to four images at episode reset. The runner perceives the actual next observation before writing the transition, and accounts for the final perception request even when the environment terminates. Coordinates are written only to each episode's offline audit file. The verifier passes observable action effects and HUD changes into memory.

The default streams run seeds 100–115 in parallel and run five episodes serially within each seed. Memory state, the Slot graph and optimizer persist only within a stream. The optional `cross_seed_continual` protocol rotates distinct layouts, with each stream's last layout matching its anchor seed. Compare final-episode metrics by that anchor for cross-layout transfer. The two-episode suffix is used for the same-layout matrices.

```bash
# Mock VLM, real Crafter and CPU Slot updates. Run from the repository code root.
OMP_NUM_THREADS=2 python -m pytest -q crafter_agent/tests crafter_vlm_memory/tests
python -m crafter_agent.unified --mock --matrix all --seeds 100 101 --episodes 4 --steps 4 --workers 2 --output /tmp/crafter-unified-smoke

# Point to an existing model server and an already-cached tokenizer for that exact model.
export VLM_BASE_URL=http://127.0.0.1:8000/v1
export VLM_MODEL=served-model-name
export VLM_TOKENIZER=/path/to/local/model/tokenizer
OMP_NUM_THREADS=2 python -m crafter_agent.unified --arm slot_memory --mode react --thinking --seeds 100 101 --episodes 3 --output /path/to/new/smoke-directory
```

The real command uses `transformers` and `sentence-transformers` with the matching VLM tokenizer and MiniLM embedding model available locally. Run the real 9B smoke against the serving stack before the confirmation experiment. On Primus choose a fresh subdirectory under `PRIMUS_SAVE_CHECKPOINT_DIR`. The legacy `launch_primus.sh` runs the earlier agent and is not the v2 entry point.

| Matrix | Comparisons |
| --- | --- |
| A | Seven backends with automatic injection. Includes Slot write-only and per-episode reset controls. |
| B | Automatic injection and ReAct crossed with thinking off/on, for no memory, Mem0 and Slot. |
| C | Uniform versus prioritized replay at matched gradient budgets, observed-only versus depths 1–3, and consistency on/off. |

Each arm writes `run.json`, `summary.json`, and per-episode trajectory, metrics and separate audit files. Matrix runs also write `contrasts.json` with seed-paired bootstrap intervals, exact paired sign tests, binary McNemar tests and Holm correction by matrix. The mock matrix reduces the replay budget and uses a conservative byte counter. Real runs count evidence with the configured tokenizer. Slot replay uses fixed gradient budgets by default for matched-compute comparisons; early stopping is configurable. The paired experiment scores use the Crafter achievement success rates across episodes, and the run logs actor and auxiliary writer usage separately.

The existing LangGraph Slot bridge supports Crafter graph reuse with `slot_scope: continual` and `slot_framework_options: {continual_mode: within_seed_continual}`. Its traditional Slot invocation modes use a separate bank per seed. Use the standalone unified entry point for the new seven-backend protocol and `auto_inject`/`react` modes.

## Unified Crafter v3

`python -m crafter_agent.unified_v3` runs the independent Summary and Actor stages. Both receive the four-frame public view. The seven memory backends receive the same coordinate-free state card and verified transition. The memory API exposes text and public HUD metadata and carries no frames. The Summary is called once per observation, including the terminal observation. Invalid cards skip Slot transition writes and are counted in the smoke report.

Slot v3 uses a 16×4 product of unit spheres by default. Whole-state prediction and retrieval both divide **mean slot cosine** by the same temperature. Intermediate rollouts advance in the continuous latent space. Historical actions and model predictions have separate provenance, and weak or sparse factor predictions are omitted. Visual anchors are reserved for the next phase. The two stages can share a frozen service during single-card validation or use distinct services through `SUMMARY_VLM_MODEL` and `SUMMARY_VLM_BASE_URL`.

Run these commands from the repository code root.

```bash
OMP_NUM_THREADS=2 python -m pytest -q crafter_agent/tests crafter_vlm_memory/tests langgraph_agent/tests/test_framework.py
python -m crafter_agent.src.probes.composition --level all --seeds 0 1 2 --updates 128 --output /tmp/crafter-v3-probes
python -m crafter_agent.unified_v3 --mock --matrix all --seeds 100 101 --episodes 4 --steps 4 --workers 2 --output /tmp/crafter-v3-mock
```

A1–A3 write a manifest, per-case predictions and a summary with selective precision, coverage, preservation accuracy and F1. Optional A1 DCI uses scikit-learn. B1–B3 write the paired Crafter reports. `--smoke` reduces replay to exercise the serving and storage paths. Use the default unmodified config for scientific comparisons and record the GPU model revision separately.

### Primus v3 smoke

Use a fresh single-GPU job with a local frozen-model mount and compatible vLLM image, following the project CLI and resource policy. Use the following single-line startup command after pinning the AgileCode commit.

```bash
cd /root/code/AgileCode && bash crafter_agent/launch_unified_v3_primus.sh
```

The launcher uses the current `PRIMUS_SAVE_CHECKPOINT_DIR` and creates only the parents of per-arm runner directories. It runs a small CPU mock, checks the mounted local tokenizer, starts vLLM, and exercises the Summary plus both Actor modes with thinking off/on before the real smoke arms. It also exercises the two ReAct tool schemas explicitly. This infrastructure smoke uses the same frozen VLM checkpoint with the offline `lexical-hash-v1` embedder. It neither installs Sentence Transformers nor downloads MiniLM. `run.json` records the active embedder. Formal `unified_v3` runs still default to MiniLM. Results from the smoke do not validate MiniLM or the scientific thresholds. The phase-specific launcher does not install GL libraries or import MiniWorld, which were failure points in v2 validation. It reads back persistent trajectories, verifies that only the offline audit carries absolute coordinates, checks that Summary was called exactly once per observation, and applies the <2% parse-error criterion independently to Summary and Actor. Writer transport failures and arm exit codes are reported in the final validation receipt. The run emits `launch.log`, `vllm.log`, `requests.json`, and `validation_summary.json` in its current-job output tree. Thinking-enabled vLLM requests enforce a reasoning-token limit and reserve completion tokens for JSON. The request report records finish reasons, token counts and response presence for each mode. Set `CA_INSTALL_DEPS=0` when using a prepared image. Set `CA_LOCAL_MOCK=1` and a temporary `PRIMUS_SAVE_CHECKPOINT_DIR` to check the launcher locally without a model server.

### Full within-seed learning evaluation (v3)

`python -m crafter_agent.full_eval_v3` runs one independent task for every `(memory backend, seed)` pair from `configs/unified_v3_full_eval.yaml`. A task spends `pretrain_episodes` (default 100) episodes on the seed layout with memory writes and learning enabled, then runs `eval_episodes` (default 5) episodes on the same layout with the learned memory retained and frozen. Each episode writes `metrics.json`, `trajectory.jsonl`, and `audit.json`; each task also writes `learning_curve.jsonl` and a `summary.json`. The default task matrix is 7 backends × 5 seeds. Mock/local mode uses the offline embedder and reduced replay budgets; formal runs use the full config and MiniLM by default.

```bash
# Local phased smoke without a model server.
PRIMUS_SAVE_CHECKPOINT_DIR=/tmp/crafter-full-eval-local \
CA_LOCAL_MOCK=1 CA_PRETRAIN_EPISODES=2 CA_EVAL_EPISODES=1 CA_STEPS=4 \
bash crafter_agent/launch_full_eval_v3_primus.sh

# One Primus job with an 8-GPU (or 16-GPU) nodeSpec: one vLLM server and one
# worker per visible GPU, with CA_WORKERS_PER_GPU concurrent tasks per worker.
cd /root/code/AgileCode && bash crafter_agent/launch_full_eval_v3_primus.sh

# Multiple 8-GPU jobs: same config on two jobs, split the 35 tasks by shard.
CA_TASK_SHARD_COUNT=2 CA_TASK_SHARD_INDEX=0 bash crafter_agent/launch_full_eval_v3_primus.sh
CA_TASK_SHARD_COUNT=2 CA_TASK_SHARD_INDEX=1 bash crafter_agent/launch_full_eval_v3_primus.sh

# Merge outputs from multiple jobs after they finish.
python -m crafter_agent.full_eval_v3 aggregate \
  --inputs /path/to/job0 /path/to/job1 --output /path/to/aggregate \
  --seeds 100 101 102 103 104 --arms none incontext_rag mem0 memorybank hipporag reflexion slot_memory
```

Relevant launcher knobs: `CA_SEEDS`, `CA_ARMS`, `CA_PRETRAIN_EPISODES`, `CA_EVAL_EPISODES`, `CA_STEPS`, `CA_WORKERS_PER_GPU`, `CA_GPU_IDS`/`CA_NUM_GPUS`, `CA_MODE`, `CA_THINKING`, `CA_UPDATE_MEMORY_DURING_EVAL`, `CA_EMBEDDER`, `CA_SMOKE`, `CA_HF_HUB_OFFLINE`, and `CA_TASK_SHARD_INDEX`/`CA_TASK_SHARD_COUNT`. The launcher starts one vLLM server per GPU on consecutive ports from `CA_PORT_BASE`, pins workers to CPU-only execution, runs a small mock and request preflight, and aggregates the job output at the end. Each job writes `worker_gpu*.log`, `worker_gpu*.exit`, `vllm_gpu*.log`, and `aggregate/learning_curve.csv`, `learning_curve_aggregate.csv`, `eval_by_seed.csv`, `eval_arm_distribution.csv`, and `full_eval_summary.json`. The aggregate includes per-seed eval means, seed distributions (mean/std/median/min/max/bootstrap CI), per-episode learning curves, and paired contrasts versus `none`. Formal MiniLM runs require `sentence-transformers` and a local/available MiniLM cache; use `CA_HF_HUB_OFFLINE=0` only when the job can fetch it. `CA_EMBEDDER=lexical-hash-v1` is for infrastructure smoke only, not scientific comparisons.
