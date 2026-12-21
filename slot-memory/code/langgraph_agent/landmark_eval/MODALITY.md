# 地标 Writer、纯文本与动作偏置实验交接

起点为 AgileCode 的 `81233a17`。本次改动保留原来的参数和结果指标。没有新增自动提交逻辑。只有用户另行安排的执行者负责远端实验。下列命令在 AgileCode 根目录执行，OUT 指向新目录。修改代码或协议后另选目录，独立保留历史结果。

## 先用相同的 9B 分离视觉和文本

旧版 `--actors text` 仅表示记忆序列化为文本，Actor 仍然收到三张图。新版的 `--actor-input text` 会去掉全部图像。Actor 接口与 Writer 来源可以分别控制。四方向开口、已执行动作和历史 SUN/MOON 事件作为公开任务条件保留。纯文本 Writer 的输入是一句对颜色和形状的描述，不含位置、地图、下一步或目标方向。该臂只检验文本属性提取与决策，不承担 RGB 感知。

| 试验 | Writer | Actor | 需要保持一致的条件 |
|---|---|---|---|
| A0 / A1 | sensor | text / rgb | 比较同一结构化记忆下有无图像的差异，先看 oracle、wrong 和 none |
| B0 / B1 | text | text | 纯文本任务，分别用 free / choice 检验输出格式 |
| C0 / C1 | full | text | Writer 看整帧，Actor 只有文字，比较 free / choice |
| D0 / D1 | crop | text | Writer 看中心地砖，比较 free / choice |
| E | hybrid | text | 地砖颜色从像素提取，形状由模型判断，保留原始回答 |
| F | pixel | text | 独立校准集的形状模板和颜色估计，检验固定相机视觉上限 |
| G | verified | text | 裁剪后的 LLM 输出由可靠像素结果校验，显式报告纠正率，不能计作模型独立识别 |

同一实验先固定 `--objective base`、`--readout direct` 和相同 seed。B、C、D 在模态描述上有简短提示差异，比较的是完整提取方案。需要更严格的裁剪效应时可追加完全相同提示词的整帧/裁剪试验。旧版 `vlm` 保持原有 prompt 与严格解析。新提示的 free 只规范大小写、空格、分隔符与外层标点，不猜测缺失值。choice 约束 64 个合法组合及 none，保留 strict、raw、finish 和真实正确率。约束合法不代表识别正确。

```bash
# 本地像素上限，无服务
python -m langgraph_agent.landmark_eval maze --writer pixel --levels L1 L2 --updates 0 64 --out "$OUT/pixel"

# 连接已有服务。先设置 LANDMARK_URL（含 /v1）、LANDMARK_MODEL 和 LANDMARK_CHECKPOINT
LANDMARK_OUT="$OUT/text" bash langgraph_agent/launch_landmark_eval.sh --writer text --actor-input text --writer-format choice
LANDMARK_OUT="$OUT/hybrid" bash langgraph_agent/launch_landmark_eval.sh --writer hybrid --actor-input text
```

若由其他执行者使用现有服务器启动器，可以指定以空格分隔的 `LM_CASES`，每项为 `writer:actor_input:readout:writer_format`。未指定时保留原先两臂。示例仅为环境变量，不创建任务。

```bash
export LM_CASES="sensor:text:direct:free sensor:rgb:direct:free text:text:direct:free text:text:direct:choice full:text:direct:choice crop:text:direct:choice hybrid:text:direct:free pixel:text:direct:free"
export LM_OBJECTIVE=base
export LM_SEEDS="41001"
export LM_PAIRS=2
export LM_SHARDS=1
```

预检关注纯文本缓存 `frames=[]`、输出合法率与正确率、原始回复、左右条件正确率、同一对 none 的请求一致性。全量按既有 12 图和每图 20 对扩展，报告布局级配对差和 95% 区间。不要按帧数当独立样本。不要把来源不同的 Writer 请求放进同一输出目录。服务器脚本依赖端点实际支持约束解码和首 token logprobs。若不支持应保留报错并单独跑 direct，禁止静默替换读出方式。

## Actor 的偏置测量

- direct 保持旧版自由输出。balanced 在两个请求中反转 A/B 的方向映射，用两次 A−B 对数概率差之差选方向。保留两次 margin 和映射一致性。这个对照也变动了提示措辞。
- scores 保持直接提示，约束 LEFT/RIGHT 并读取首 token 的对数概率差。需要两个标签各自为单 token，且 API 同时返回两个候选。接口会在缺少任一分数时停止。不要将单 token 诊断当作自由生成。精确平局记无效。
- 校准只用独立布局的正确建议任务。对固定模型、模板、Writer 和输入模态，计算 LEFT 建议和 RIGHT 建议下原始分数的组均值中点。冻结后用于另一组布局。比较校准前后的左右命中和反事实配对全对率，保留错误建议作为负控。若提高正确建议采用率也提高错误建议采用率，仅能说明执行更一致。
- 服务端 CLI 可用下列命令。不可把 0.8B 的阈值移用到 9B。一次校准只用一个地标级别，正式测试须排除校准 seed。

```bash
LANDMARK_OUT="$OUT/cal_text" bash langgraph_agent/launch_landmark_eval.sh --writer sensor --actor-input text --levels L2 --actors oracle --seeds 41001 41008 --pairs 20 --readout scores
bias=$(python -m langgraph_agent.landmark_eval.calibration "$OUT/cal_text")
LANDMARK_OUT="$OUT/test_text" bash langgraph_agent/launch_landmark_eval.sh --writer sensor --actor-input text --levels L2 --seeds 41010 41019 --pairs 20 --readout scores --actor-bias "$bias"
```

## 本地真实模型与 Slot 消融

本地用 Qwen/Qwen3.5-0.8B 版本 2fc06364715b967f1860aea9cf38778875588b17，Transformers 5.23、PyTorch CPU float32、greedy，无 thinking，不从网络加载代码。MODEL 为已下载的权重目录。原始结果每批校验保存。图像实验需可用 OpenGL。本机用临时 CGL 离屏上下文，保留实际渲染器和相机。输入为 224 方图，裁剪行 172–223、列 74–149，补边后缩放为 256 方图。pixel 使用 90731 独立校准场景里的蓝色模板，测试时只读取图像。仅适用于当前固定相机、调色板和图案。

```bash
python -m langgraph_agent.landmark_eval.local_probe writer --model "$MODEL" --out "$OUT/writer" --count 16 --batch 8
python -m langgraph_agent.landmark_eval.local_probe writer --model "$MODEL" --out "$OUT/check" --seed 41008 --offset 16 --count 16 --batch 8 --modes crop --free-only
python -m langgraph_agent.landmark_eval.local_probe actor --model "$MODEL" --out "$OUT/actor" --count 4 --batch 4 --threads 2
python -m langgraph_agent.landmark_eval.calibration "$OUT/actor" --local-split 2

for variant in base contrast matrix matrix_contrast; do
  python -m langgraph_agent.landmark_eval symbolic --objective "$variant" --out "$OUT/sym_$variant" --seeds {51001..51012} --updates 0 16 64 128 256
done
# RAW 指向 Qoder 的 landmark_12layout_20261213/raw，传入其中一个 Writer 的分片目录
python -m langgraph_agent.landmark_eval.offline --root "$RAW/vlm_writer" --objective matrix --out "$OUT/replay_matrix"
python -m langgraph_agent.landmark_eval.offline --root "$RAW/vlm_writer" --objective base --out "$OUT/replay_base"
```

无图环境可分别用 `--modes text` 和 `--actor-modes text`。原始符号实验每个实例 192 条训练、64 条未见有向边，所有状态都出现，正逆边一同留出。base 为原有残差转移。matrix 将动作向量投影为 8×8 矩阵，左乘当前相位正弦向量再缩放和回绕，取消默认的当前位置加法。contrast 额外区分动作与自环，仅用于本任务已知移动成功且不同动作指向不同后继的样本。matrix_contrast 同时启用。四组训练经历、重放批量和更新次数相同，模型参数化不同。offline 仅重放公开轨迹，逐单元校验摘要、几何、开口和动作，不复用旧规划答案或调用新 Actor。

## 方法参考

- [vLLM Structured Outputs](https://docs.vllm.ai/en/latest/features/structured_outputs/) 与 [SGLang Structured Outputs](https://docs.sglang.io/docs/advanced_features/structured_outputs) 提供候选或正则约束。
- [OpenCV Template Matching](https://docs.opencv.org/3.4.1/d4/dc6/tutorial_py_template_matching.html) 说明模板匹配。本实现使用固定区域的白色掩码 IoU，无 OpenCV 依赖。
- [V*，CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_V_Guided_Visual_Search_as_a_Core_Mechanism_in_Multimodal_CVPR_2024_paper.pdf) 讨论视觉细节搜索。这里用固定裁剪作为诊断。
- [选项顺序敏感性](https://aclanthology.org/2024.findings-naacl.130/) 与 [上下文校准](https://proceedings.mlr.press/v139/zhao21c.html) 支持开展偏置对照。本项目的监督式分数中点是独立设计。
