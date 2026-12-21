# Crafter Slot Map PPO

入口为 `experiments.slot_memory_map.crafter_slot_ppo`，支持单进程和 `torchrun` 多卡数据并行。训练核心在 `ppo_core.py`，不依赖 MiniGrid/Gymnasium；Crafter 适配层只依赖原版 `crafter` 包。

## 观测与模式

观测接入 Crafter 的 **9×9 局部语义视野、位置、物品栏、已解锁成就和粗粒度时间**。内容库存文本，actor 使用冻结的哈希文本 embedding。Crafter 旧版 reset 只返回 RGB，适配器用已安装 Crafter 的内部观测接口读取首帧同一组字段。

`real`、`graph`、`slot`、`frontier` 分别对应纯真实 PPO、观察图回放、相位推断边、加入局部探索：

- 图按世界种子分区，保留同一状态动作的多个已观察后继及奖励分布。
- 相位推断只作用于 `move_*` 动作，要求物品栏和成就字段不变、距离筛选通过，推断转移记零奖励。
- `frontier` 在当前真实位置对未尝试动作做局部探测，探索轨迹同样写图。

奖励使用 Crafter 原生奖励；终止只认 `done and discount == 0`，即角色死亡，时间截断不当作 terminal。

## 4 卡 A800 启动

服务器镜像需要 `torch`、`numpy`、`crafter`（见 `requirements.txt`）。代码在 `/root/code/AgileCode` 下时，单行启动命令：

```bash
cd /root/code/AgileCode && torchrun --standalone --nproc_per_node=4 -m experiments.slot_memory_map.crafter_slot_ppo --mode frontier --rounds 24 --chunk-steps 64 --episode-horizon 512 --ppo-updates 16 --binder-updates 48 --imagined-horizon 8 --eval-every 6 --eval-count 8 --eval-horizon 512 --device cuda --output "$PRIMUS_SAVE_CHECKPOINT_DIR/crafter_slot_ppo_frontier"
```

数据并行语义：

- 每个 rank 独立跑 4 个 64 步 chunk，世界种子为 `(round * 4 + chunk + rank) % world_count`；4 卡每轮共 1,024 步真实交互。
- PPO 的每个 minibatch 在反向之后对 actor 梯度做 NCCL all-reduce；各 rank actor 初始种子相同，因此更新后参数逐位一致。
- binder 参数每轮本地训练后经 gloo 子组做参数平均，再重建相位地址；各 rank 的观察图、内容库和推断边仍是本地的。
- 留出世界 `eval_start .. eval_start + eval_count - 1` 按 rank 分片评测，gather 到 rank0 合并；`held_return`、`held_unlocked` 是这些世界的均值。
- 搜索式探索（`frontier`）只发生在每轮第 4 个 chunk，与单进程语义一致。

PPO 全局 batch 随卡数增大：每 rank 每 minibatch 采 32 真实 + 32 想象，4 卡合计 256。默认学习率仍为 `1e-3`；正式训练时可先用默认值，若 KL 或熵异常再单独调整，不要和卡数同时改。

## 输出

每个 rank 写自己的 `actor_rank{k}.pt`、`slot_graph_rank{k}.json`、`content_rank{k}.json`、`world_rewards_rank{k}.json`。rank0 额外写 `actor.pt`、`binder.pt`、`content.json`、`world_rewards.json` 和：

- `metrics.json`：`rounds` 是 rank0 的逐轮指标，`rank_rounds` 是各 rank 的逐轮指标，`evaluations` 是每轮合并后的留出评测，`held` 是最后一次评测。
- `binder.pt`：平均后的 binder checkpoint；`content.json` 与图文件默认是 rank0 的本地记忆，不是四卡并集。

`--checkpoint-every N` 每 N 轮保存一次各 rank actor；0 表示只在结束时保存。

## 接口验证与本地联调

```bash
PYTHONPATH=/Users/hehaoqin/.venvs/world-model-benchmarks/lib/python3.11/site-packages \
  /Users/hehaoqin/miniforge3/envs/hehao/bin/python \
  -m experiments.slot_memory_map.crafter_slot_ppo --check
```

`--check` 只做固定预算的环境采样、图写入和 PPO batch 构建，不初始化进程组。

本机 macOS 的 `torchrun` gloo 会卡在反向 DNS/IPv6 解析，可用 file rendezvous 做 4 进程 CPU 联调：设置 `SLOT_PPO_INIT_METHOD=file:///tmp/slot_ppo_rendezvous`，由 `torch.multiprocessing.spawn` 设置 `RANK/WORLD_SIZE/LOCAL_RANK` 后调用同一入口。A800 上保持默认 `env://` 即可。
