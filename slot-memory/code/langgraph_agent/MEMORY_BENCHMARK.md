# Slot Memory 分层评测

旧 8 臂实验使用单条 rollout 流，并把多档回放集中放在随机目标搜索上。该任务的终点成功率同时受探索覆盖率、视觉误判、动作执行和记忆影响。新入口先检查能直接定位失败原因的机制，再逐级进入长程原生任务。ScienceWorld 旧结果需按提交版本解读，学习版的结论应来自明确记录 `trained_edges` 和相位读取的运行。

## 任务与主指标

| 层级 | 协议 | 主指标 |
|---|---|---|
| 颜色—动物 | 复用 8×8 原范式的真实训练轨迹、留出边和留出目标。固定全候选目录，预测一次动作后的观测绑定 | 留出转移的 top-1 / top-3，以及随已见 episode 数变化的曲线 |
| 延迟记忆决策 | 先展示目标柜与随机四选一值，再执行 8、16、32 步带干扰项的展示。配对对照在提交前重新显示线索；问题、选项与正确答案相同 | 隐藏线索条件准确率，按延迟分组，并与可见线索对照 |
| MiniGrid、MiniWorld | 固定布局的第一人称 224×224 RGB。`return` 实际执行一段外出示范，Actor 从折返点返航；`seek` 保留原生目标搜索 | 原生成功率，以及 9–16 和 17+ 拓扑距离分组 |
| ALFWorld TextWorld | 每回合只加载清单锁定的游戏，原生文本观察与自然语言命令。默认自由生成命令；`admissible_exact` 是单独的有菜单协议 | 原生 `won`，按任务族、分布内外及经验量分组 |

颜色探针是闭集转移诊断，候选目录包含留出标签，训练边不接触这些标签。输出同时记录实际走过边的精确查表准确率。回放控制比较零额外更新、同一历史批次重播、重复拟合当前新轨迹。后两者的优化器步数匹配，样本量仍可能不同。

延迟任务在各流间交错时延。在同一对试验中，隐藏与可见线索使用完全相同的 seed，分别进独立 bank。示范动作是环境协议的一部分，直接执行并进入档案与实际学习路径。单回合只有最终决定调用 Actor。

返航任务沿用已核对的 100 对起终点及大于 8 的 BFS 最短路距离。MiniGrid 用原生最短动作序列示范，MiniWorld 用固定房间拓扑示范。到折返点后保留原朝向和 Actor 历史，并把原起点设为返航目标。原生目标到达只在返航计分阶段计为成功。提示中不包含地图、动作答案或坐标。每回合 384 次环境转移上限包含示范。`seek` 与 `return` 分开汇报。

ALFWorld 原生资产需要已有安装。入口接受现有 `text_agent.eval.manifests.build_alfworld_manifest` 生成的 JSON，每项 `metadata.game_files` 只放一个 `.tw-pddl` 游戏文件，可在 `metadata.task_family` 标任务族。相对路径以 manifest 所在目录解析。评测端判断文件是否在指定 split 的注册池中，并核对实际 reset 的文件。清单记录游戏文件和配置哈希。配置应选择 `AlfredTWEnv`，设置覆盖目标步数的原生 cap。初始化与批量信息格式参照上游实现。 [ALFWorld 环境实现](https://github.com/alfworld/alfworld/blob/master/alfworld/agents/environment/alfred_tw_env.py)

## 对照与调度

| `--arm` | 对照目的 |
|---|---|
| `window` | 只看当前观测和短窗口 |
| `structured` | 固定 `landmark_v2` Writer，与 Slot 对齐写入时点和历史预算 |
| `slot_graph_only` | 回合内 Slot 写入与训练相同，关闭 Actor 检索的相位与预测项，保留观察边和相似度 |
| `slot_episode` | 回合内学习和读取相位 |
| `slot_continual_once` | 流内持续学习，每个回合评完后更新新轨迹一次 |
| `slot_continual_replay_4` | 同样的新轨迹更新，再回放先前回合的固定采样批次四遍 |

建议先比较短窗口、结构化与回合内 Slot。先看可见线索正对照、隐藏线索以及返航的区分度，再扩展持续与回放臂。持续回放带来的额外训练是否真正来自历史数据，可以先用颜色探针的当前轨迹重训对照诊断。旧随机目标协议可复现历史结论。固定布局的学习曲线报告同图后续经验，ALFWorld 则需要按任务族和 split 解读。

统一调度层为每个 `memory_stream` 顺序处理 episode。不同流各自拥有环境、Binder、优化器、历史图和回放，决策请求由同一个 AsyncBatcher 发往冻结模型副本。各臂使用同样的流划分。默认 8 条流，延迟任务的两种线索条件各有 8 条，共 16 条。有多个 vLLM 副本时重复传 `--endpoint`。`--streams` 决定每条流的经验长度，`--workers` 只控制同时活跃的流数。视觉任务 100 个回合分给 8 条流，相当于每条 12–13 回合。分析以流内经验量为横轴，不能把其它流的回合当作当前 bank 已见经验。

没有显式 `memory_stream` 的旧持续学习任务保留单流语义。原生环境复用既有工作进程。返航与延迟任务的展示不发 Actor 请求，记忆 Writer 依然按同一窗口执行。保存每个副本的请求数、峰值在途请求、客户端批次、排队时间、转移吞吐及 token 数。GPU 利用率和生产吞吐需要在相同集群镜像上实测，尤其可以固定流配置后比较 `--workers 1/4/8/16`。

## 使用

从 AgileCode 根目录运行。原生 MiniGrid/MiniWorld 的依赖与 9B 导航实验相同。模型服务由运行者按镜像与 checkpoint 启动，入口默认上一轮 9B served name 和 checkpoint。更换模型时同时指定 `--model` 和 `--checkpoint`。

```bash
# 无 LLM 的可复现诊断
OMP_NUM_THREADS=2 python -m langgraph_agent.memory_benchmark color-probe \
  --episodes 32 --seeds 11 23 37 --replay-passes 0 4 --output "$OUT/color.json"

# 无模型请求的八回合并发与回放冒烟
OMP_NUM_THREADS=2 python -m langgraph_agent.memory_benchmark run \
  --suite memory_decision --arm slot_continual_replay_4 \
  --scripted --streams 2 --repetitions 2 --workers 4 --output "$OUT/smoke"

# 用冻结 9B 服务做原生返航；对照臂仅改变 --arm 和输出目录
OMP_NUM_THREADS=2 python -m langgraph_agent.memory_benchmark run \
  --suite miniworld --navigation return --arm slot_episode \
  --streams 8 --workers 8 --endpoint http://127.0.0.1:8000/v1 --output "$OUT/mw-return-slot"

# 加载已有固定 ALFWorld 游戏清单
OMP_NUM_THREADS=2 python -m langgraph_agent.memory_benchmark run \
  --suite alfworld --arm structured --alfworld-config "$ALF_CONFIG" \
  --alfworld-manifest "$ALF_MANIFEST" --alfworld-eval eval_out_of_distribution --output "$OUT/alf-summary"

python -m langgraph_agent.memory_benchmark compare \
  --runs "$OUT/mw-return-summary" "$OUT/mw-return-slot" --output "$OUT/mw-return-comparison.json"
```

`benchmark_manifest.json` 保存实际排程和分组。`episodes.csv` 保存每个 episode 的成败、流内经验量和继承/回放计数。`benchmark_summary.json` 给出分组和经验曲线及吞吐。配对汇总要求一致的清单、Actor 协议、模型和 checkpoint，并拒绝脚本冒烟及含基础设施错误的运行。单臂报告里基础设施错误单列，`scored` 给出成功率分母。Actor 输出格式错误仍计入任务结果。各臂可独立在有权限的评测环境运行，然后归集结果文件。

## 本地验收

回归检查覆盖颜色探针留出与步数对照，持续流顺序和相互隔离，MiniWorld 100 条真实房间拓扑的示范动作有效性，原生 MiniGrid 的去程及返航成功规则，ALFWorld 的固定游戏和批量接口。MiniWorld 渲染与 ALFWorld 原生游戏仍需要具备 headless GL 与游戏资产的运行环境。脚本冒烟的成功率仅供验证管线。

### Phase 3 matched runs

Use `prepare-scienceworld --tasks ... --split dev --variations-per-task 16`
to pin the episode manifest. If a split is too small, choose a split explicitly.
Pass the same manifest via `run --suite scienceworld --sw-manifest ...` to every
arm. The default stream is the task family. `slot_graph_continual` retains the
graph with phase fitting and phase reads disabled. In visual runs, pass the
same calibrated encoder flags to `slot_graph_only`, `slot_episode`, and
`slot_graph_continual` when comparing aligned representations.

`python -m langgraph_agent.phase3_sample_frames --environment minigrid --output …`
captures a paired-split probe manifest. Its target-color labels are RGB-mask
proxies. Inspect these labels before choosing a checkpoint layer or threshold.

The `compare` command writes JSON and four CSV sidecars. A positive
`delta_pp` favors arm B, while a negative step difference means B took fewer
steps. Return efficiency excludes the forced demonstration. Loop-closure
counts are computed inside contemporaneous bank snapshots, and oracle action
quality uses oriented shortest paths reconstructed from the pinned layout.

### T2.7 Schema arms

Use `structured`, `slot_schema_graph_only`, `slot_schema_episode`,
`slot_schema_graph_continual`, and `slot_schema_continual` for the primary
comparisons. They share the five-slot writer prompt, four-step write interval,
and four-frame actor window. The continual schema arm defaults to 16 replay
passes. Run `slot_pixel_hash` or a `slot_vlm_*` arm for the legacy
representations. Set `--slot-prompt-version landmark_v2` for a writer ablation,
or `--slot-goal-fixed-across-episodes` only when the goal location is fixed by
the task protocol.

### MiniGrid matched return and shared-summary replay

Run the native MiniGrid environment with a frozen compatible inference server:

```bash
python -m langgraph_agent.return_probe run --episodes 24 --workers 4 \
  --endpoint http://127.0.0.1:8000/v1 --output "$OUT"
```

The campaign runs structured, schema graph-only, and schema with phase updates,
in that order. Each Slot arm reuses the structured arm's validated writer
patches on exact matching windows. The campaign checks equality through the
turnaround. After trajectories diverge a new writer call is allowed. The
closed-loop paired results are separate from `shared_summary_probe/`, which
rebuilds both memories from the structured arm's archive and asks both Actors
for an action on the same fixed return decisions. Decisions are scored against
all distance-reducing actions in the offline oriented maze graph. The probe
reports same-frame conflicts when the sampled trace contains them. It also
reports localization on previously indexed poses, plan provenance, and
Actor adoption. The closed-loop slots retain the normal egocentric return
planner. The fixed-trajectory probe disables that fallback for the Slot Actor
and reports its accuracy separately, isolating the topology-based plan.
The probe sample follows the structured arm's trajectory.

Add `--scripted --episodes 2` for local end-to-end validation without an inference
server. This mode exercises the native environment, cache and replay, and omits
inferential closed-loop comparison. To replay an existing campaign archive use
`python -m langgraph_agent.return_probe replay --reference "$OUT/structured" --output "$REPLAY"`.

### Stitched Map Benchmark

Use [Stitched Map Benchmark](STITCHED_MAP_BENCHMARK.md) to test map reuse across
two demonstrations and a separate, budget-limited query. Each trial has an
isolated memory stream. All memory arms use the same landmark schema.

```bash
python -m langgraph_agent.memory_benchmark prepare-stitched --output /tmp/stitched_slot_manifest.json
python -m langgraph_agent.memory_benchmark run --suite minigrid --navigation stitched \
  --stitched-manifest /tmp/stitched_slot_manifest.json --arm slot_continual_replay_4 \
  --scripted --limit 2 --output /tmp/stitched_smoke
```

For model evaluation remove `--scripted` and use `--endpoint` to select the
inference service. Compare `window`, `structured`, `slot_graph_only`,
`slot_continual_once`, and `slot_continual_replay_4`. The episode CSV includes
demonstrations for audit. Success, SPL, path ratio, paired comparisons, and
stitch usage are reported on queries. A headless topology test can run without
starting MiniWorld render or model inference.

On Primus, `langgraph_agent/launch_stitched_primus.sh` builds the manifest,
runs a scripted preflight, starts one vLLM replica per GPU and runs the arms
sequentially over all replicas:

```bash
ST_ENVS=minigrid ST_ARMS=window,structured,slot_graph_only,slot_continual_replay_4 \
ST_GPUS=8 ST_TRIALS=60 ST_WORKERS=64 ST_PER_ENDPOINT=16 \
ST_RUN_STAMP=stitched-four-arm bash langgraph_agent/launch_stitched_primus.sh
```

Outputs land in `$PRIMUS_SAVE_CHECKPOINT_DIR/stitched_nav_9b/<model>-<stamp>/`;
each `env/arm` folder keeps `benchmark_summary.json`, `episodes.csv` and
`arm_result.json`, plus a top-level `arms_summary.json`. Set
`ST_MW_WORKERS` separately for MiniWorld because rendering limits concurrency.
