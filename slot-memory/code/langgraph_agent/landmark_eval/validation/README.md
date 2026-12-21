# Slot Memory v3 验证交接

基于 AgileCode 73b26691b554363414b65799f389396a4f19c135。先读 RESULTS.md，再读 AGENT_SLOT_V3.md。压缩包中 langgraph_agent 下仅含新增模块和测试，放在对应仓库根目录。qoder_tables 是九组既有导出表的副本。仅本地 CPU 分析，不要求端点、Primus 或在线模型。

在仓库根目录使用 Python 3.11 和已有 torch、numpy、Pillow、pytest 依赖。修改配置后使用全新输出目录。以下命令不覆盖既有实验。

~~~bash
M=langgraph_agent.landmark_eval.validation
OUT=$(mktemp -d)
python -m "$M.audit" qoder_tables "$OUT"
python -m "$M.pilot" "$OUT/dev"
python -m "$M.pilot" "$OUT/new" --new 24
python -m "$M.pilot" "$OUT/noise" --new 24 --noise .05
python -m "$M.controls.run" "$OUT/new" "$OUT/noise"
python -m "$M.tunnel.preflight" "$OUT"
python -m "$M.tunnel.phase" "$OUT"
python -m pytest -q langgraph_agent/tests/test_landmark_registration.py
~~~

在原工作区可将 qoder_tables 替换为 ../../artifacts/landmark_modality_20261213。校准复核如有原始 cal1 和 cal2 子目录可运行 python -m "$M.controls.calibration_check" "$CAL_ROOT" "$OUT/scores.csv"。压缩包已提供校准请求键、分数、阈值和预测的精简表，无需原始请求即可用零阈值和冻结阈值复查。

## 结果索引

- results/paired.csv、writer_counts.csv、actor.csv 全部来自 Qoder 九组 CSV，a−b 以比例计。Actor 的 follow 仅在 oracle、wrong 可确定。
- results/dev、new、noise 各含 config、逐世界记录、layout、contrasts。new 和 noise 另含容错与无地标对照。level 内比较，success 是走完整条路线，correct 是第一步。推断仅拿到公开支持、前缀和目标出现索引。
- results/tunnel.csv、tunnel_summary.csv 是置换世界的非学习对照。phase.csv、phase_summary.csv 是相位读出。mean_a 为所列方法，mean_b 为多数表。continuous 与 projected 共享终点相似度，free_match 与 snap_match 共享终点身份匹配。one_step 是对干净单步表的评分，state_acc 是最后决策前真实状态恢复率，both 是同历史对均选对。分数平局固定第一项。
- results/tests.txt 包括本次测试的合并结果。另含既有 landmark_eval、merge、modal、world 和 stitched_navigation、stitched_v2 回归。图形测试在本机临时离屏 OpenGL 环境执行，复现新增 CPU 测试无此要求。
- 代码只覆盖诊断、规则和纯文本原型。尚未部署 v3 持久化与融合 Agent，未测新 9B 闭环。开发结果不作为预注册确认样本。
