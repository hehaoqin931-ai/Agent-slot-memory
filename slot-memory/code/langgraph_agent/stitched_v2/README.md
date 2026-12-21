# Stitched v2 开发验收

工作基线为 AgileCode `b9cec1853cd6806488936c232ccb048c78564085`。新入口为 `python -m langgraph_agent.stitched_v2`。原 `memory_benchmark --navigation stitched`、`stitched_v1` 清单和输出继续使用原路径。共用的 `SlotBank` 新增了一个缺省仍为 0 的 seed 参数。

## 本地 CPU 命令

在 AgileCode 根目录执行。Python 3.11，验收使用 MiniGrid 3.1.0、torch 2.10.0、PyYAML 6.0.3。先校验交接包 SHA256SUMS，保持 `dev_private` 与 `protocol.yaml` 在同级目录。将路径赋给相应变量。

```bash
export PYTHONDONTWRITEBYTECODE=1
py=/Users/hehaoqin/miniforge3/envs/hehao/bin/python
dev=/absolute/path/to/extracted/dev_private
out=/absolute/path/to/new/run
"$py" -m langgraph_agent.stitched_v2 p0 --dev-private "$dev" --output "$out"
"$py" -m langgraph_agent.stitched_v2 export --dev-private "$dev" --output "$out" --smoke
"$py" -m langgraph_agent.stitched_v2 p1 --dev-private "$dev" --output "$out"
"$py" -m langgraph_agent.stitched_v2 p2 --dev-private "$dev" --output "$out" --updates 0 4 16 64
"$py" -m langgraph_agent.stitched_v2 p3 --dev-private "$dev" --output "$out" --pilot --closed-loop
"$py" -m langgraph_agent.stitched_v2 analyze --output "$out"
"$py" -m langgraph_agent.stitched_v2_analysis "$out" --output "$out/figures"
STITCHED_V2_DEV_PRIVATE="$dev" "$py" -m pytest -q \
    langgraph_agent/tests/test_stitched_v2.py langgraph_agent/tests/test_stitched_navigation.py
```

- P2、P3 各自从原生环境采集公开演示，复用同一数据的 P0 验收记录。P2 可以在没有 P1 产物时运行，P3 也可以在没有 P2 产物时运行。P3 默认只跑固定前缀，`--closed-loop` 加上闭环。
- `--smoke` 选首图每层前两条，共 6 条。`--pilot` 选四图每层前两条，共 24 条。完整 P0 是 P2、P3 的前置验收。
- 恢复时重用原命令和输出目录。已完成的 trial 校验内容摘要后复用，中断的 trial 从各臂的同一初始状态重算。Writer 单独按已经提交的窗口恢复。参数变更、不同切片、不同采样器或不同 Writer 模式各用新输出目录。
- `--sampler fixed|resample|recent|none` 设重放方式。`none` 配合 `--updates 0`。`--match-recent` 用最新 demo 大小限制所有对照的批大小。固定批与重采样配对命令如下。

```bash
fixed=/absolute/path/to/new/fixed-replay-run
"$py" -m langgraph_agent.stitched_v2 p0 --dev-private "$dev" --output "$fixed"
"$py" -m langgraph_agent.stitched_v2 p2 --dev-private "$dev" --output "$fixed" --sampler fixed
"$py" -m langgraph_agent.stitched_v2_analysis "$out" --compare "$fixed" \
    --output "$out/p2/analysis/resample_vs_fixed.csv"
```

## 查看结果

| 阶段 | 入口产物 | 可以核对的内容 |
|---|---|---|
| P0 | `p0/scored/regression.csv` | 每条候选数、真位姿对、四臂执行、指定接点执行 |
| P1 | `p1/scored/evidence.csv` | 输入碰撞、候选保留、旧 gate 每层及首个拒绝、beacon 可见性 |
| P2 | `p2/scored/trials.csv`、`p2/scored/probes.csv` | 接点和变换及首动作改变、脚本执行、独立留出转移、定位和 OOV |
| P2 | `p2/public/{candidates,updates,snapshots,plans}.jsonl` | 完整候选排序、重放边流、训练与冻结摘要、完整动作 |
| P2 | `p2/analysis/{paired.csv,failures.jsonl}` | 配对四格表、布局区间、可重放失败 |
| P3 | `p3/scored/{fixed,actor,decisions}.csv` | 相同前缀的最终请求、建议是否送达、采用与最优性、闭环偏离与恢复 |

`G_weak` 给公开弱标签直接打分，`G_context` 将相同额外权重给公开历史一致性。未执行正式验证与预设检验家族，调整后的 p 值留空。U 曲线固定 N=2。本轮没有 P4 的 N 轴。O+、O− 属于评估端干预。它们只将指定建议动作写入 Actor 的记忆字段。

## GPU / 已有端点

启动器只运行实验进程。它要求已有兼容 HTTP 服务，固定 checkpoint 为 `ea2bd8b1e741402c9c5c4f39f367c385`。部署方须核对服务实际权重。客户端从 `/models` 核对服务 ID，命令行记录预期 checkpoint。真实服务和 CUDA 路径待验收。HTTP 序列化、Writer 的证据校验与缓存命中已在 CPU 用模拟响应测试。

```bash
export STITCHED_V2_DEV_PRIVATE="$dev"
export STITCHED_V2_OUTPUT=/absolute/path/to/persistent/gpu-run
export STITCHED_V2_ENDPOINT_URL=http://127.0.0.1:8000/v1
export STITCHED_V2_ENDPOINT_MODEL=YOUR_SERVED_MODEL_ID
bash langgraph_agent/launch_stitched_v2_gpu.sh p3
```

启动器默认做 24 条混合证据试点。P1 只调用 Writer，P2 使用 Writer 并在指定设备训练，P3 调用 Writer 与冻结 Actor。Writer 独立缓存，探针和 demo 使用不同角色键。已填满的缓存可用 `--writer-cache` 与 `--writer-model` 在 CPU 离线读取。跨臂所有模型请求使用固定 seed、窗口和模板。根据 24 条试点估计吞吐后再扩展。
