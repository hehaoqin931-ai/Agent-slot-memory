# Slot Memory

每个状态有一个稳定的 memory ID。文本记忆库保存原文及冻结的文本 embedding。Slot 索引用同一个 ID 保存相位坐标，动作图保存这些 ID 之间的有向边和观察次数。检索结果通过 ID 读取原文。

在真实轨迹、地图回放和 actor 更新之间交替的试验见 [SLOT_PPO.md](SLOT_PPO.md)。

## 输入、绑定和转移

1. **写入。** `TextMemory.add` 接收任意长度的文本。批次大小和文本 token 数可以变化。`FixedEmbedding` 接收每条文本的一个向量，归一化并补零到配置宽度。它接受本地模型或服务的批量 callable。试验使用同一个确定性的字符/词特征后端，宽度为 512。
2. **绑定。** `SlotBinder` 只读取固定宽度向量。Router 学习输出一组环形相位。模型以已观察边为监督，让动作后的相位靠近真实后继、远离批次里的其他候选。动作相位变化有稀疏约束。原文始终保存在内容库中，训练目标只涉及地址和后继 ID。
3. **查询。** `TextMemory.rank` 返回 embedding 余弦近邻。`SlotMemory.address` 将查询映射到相位，`SlotMemory.rank` 返回弦距近邻。已绑定的状态可以直接按 ID 访问；一个地址也可以返回多个候选。
4. **转移。** `SlotMemory.observe` 写入真实边。`transition_candidates` 优先返回已观察后继。图里缺少该动作的记录时，模型预测一个相位，并从候选记忆中找近邻。近邻距离是相位误差量，候选转移带 `inferred` 标签。
5. **规划。** `SlotMemory.plan` 默认计算已观察图中的最短动作序列。可给定节点展开预算，相同路径长度时可以用目标相位距离决定优先展开哪个节点。可选的推断路径同时要求距离上限和搜索预算，规划优先减少推断边，再减少路径长度。执行时可以验证推断边，并在取得真实观测后写入。

同一 embedding 后端可复用于不同任务。试验分别训练各自的 router 和动作接口。更换 embedding 模型也会改变空间几何，补零只处理接口宽度，需重新建立索引并训练相应绑定。后端的模型名和宽度保存在 checkpoint 中。

## 运行

```bash
python -m experiments.slot_memory_map.slot_memory_pilot grid --seed 0 --output /tmp/slot_grid
python -m experiments.slot_memory_map.slot_memory_pilot doorkey --seed 0 --output /tmp/slot_door
python -m unittest experiments.slot_memory_map.test_slot_memory
```

输出包含 `content.json`、`slot_graph.json`、`binder.pt` 和 `metrics.json`。可用 `SlotMemory.load(Path(...), local_embedding())` 载入这些产物。实际系统可以把 `TextMemory` 的 ID、写入、读取和搜索接口接到持久向量库或已有记忆库。

网格试验从训练中留出边和完整节点。评测给出全网格的候选文本，比较模型能否找回正确的后继 ID。DoorKey 沿用按拓扑留出的状态描述，用独立的同场景候选库做排名。候选库来自测试轨迹中的文本观测，测试动作和后继边没有进入训练。该结果衡量**候选检索**，它要求检索对象已经存在于内容库，性能受候选池影响。

DoorKey 规划试验在每条留出轨迹内先写入已观察到的开门前经历，再在该布局的有向图中规划并重放到开门。它衡量经验复用，测试输入含模拟器提供的结构化状态。路径长度按图上的动作数计算。相位距离用于排序，它没有被标定成物理距离或动作步数。
