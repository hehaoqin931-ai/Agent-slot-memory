# LangGraph 多环境Agent框架

独立编排包，直接复用MiniWorld与ScienceWorld现有prompt builder。现有prompt文件未改动；框架不保证旧模型决策问题随迁移自动消失。

## 实际数据流

`reset → memory_check → [memory_write] → actor → validate → [repair → validate] → execute → memory_check / finish`

这里使用真实`langgraph.graph.StateGraph`，每个episode一个thread_id。多个图共享`AsyncBatcher`，由vLLM/SGLang HTTP服务执行模型。只有合法最终动作进入execute节点；一次格式修复不增加环境步。当前框架不把截断输出静默替换成FORWARD。

完整历史和RGB写在episode档案，图状态保存引用和有限记忆。环境进程与模型句柄不塞进checkpoint。MiniWorld窗口以帧数计，ScienceWorld窗口沿用旧renderer以transition数计；配置必须记录该差别。

## 本地环境

已验证Python环境：`/Users/hehaoqin/Documents/mmllm/.venvs/langgraph-agent/bin/python`。

在AgileCode目录运行：

```bash
python -m pip install -r langgraph_agent/requirements.txt
python -m pytest langgraph_agent/tests -q
python -m langgraph_agent.cli smoke --output /absolute/path/to/new-run
python -m langgraph_agent.cli smoke --real-environments --output /absolute/path/to/new-real-run
```

real-environments smoke复用本机既有ScienceWorld bundle、Java和MiniWorld附加依赖。其他机器用`--asset-dir`及`--miniworld-dependencies`指定真实位置；正式episode的options可指定`java_bin`、`jar`、`env_config`、`dependency_path`。不下载模型。

## 连接vLLM/SGLang

`examples/runtime.json`配置副本HTTP地址、served model名称、policy_version、并发和记忆设置；`examples/episodes.json`配置两种任务。

```bash
python -m langgraph_agent.cli run --config langgraph_agent/examples/runtime.json --episodes langgraph_agent/examples/episodes.json --output /absolute/path/to/new-run
```

服务必须已经运行，框架先检查各endpoint的`/models`和model名称。该检查只说明HTTP服务就绪，不说明GPU kernels完成预热。

生成服务命令（只打印argv和环境变量，不启动）：

```bash
python -m langgraph_agent.cli server-command --backend vllm --model-path /existing/Qwen3.5-9B --gpu-ids 0 --port 8000
python -m langgraph_agent.cli server-command --backend vllm --model-path /existing/Qwen3.5-9B --gpu-ids 1 --port 8001
python -m langgraph_agent.cli server-command --backend sglang --model-path /existing/Qwen3.5-9B --gpu-ids 0,1 --tensor-parallel 2
```

vLLM配置保留此前验证的`--gdn-prefill-backend triton`、`VLLM_GDN_PREFILL_BACKEND=triton`和`MAX_JOBS=4`。Triton仍可能有首次编译，服务就绪后应以真实prompt进行小并发预热，再扩大并发。SGLang不使用vLLM专有GDN参数；其Qwen模型/linear-attention实现须在实际版本和GPU上验收。

### 批处理含义

客户端用`max_batch_size`和`max_batch_wait_ms`收集microbatch，并并发发送独立chat请求。OpenAI-compatible接口的一个chat请求通常不代表一组episode；真正GPU合批发生在vLLM/SGLang服务端。`max_inflight_batches × max_batch_size`限制客户端在途调度量，每副本另有限制；请求完成即释放容量，长摘要不会等整组结束才允许后续actor请求。

小模型可每卡一个副本，大模型每副本TP/PP。每个episode固定副本和版本，actor/记忆写入默认同模型。增加独立episode和CPU环境供给才能充分batch；同一episode不能同时采样两个互相依赖的动作。ScienceWorld大量JVM可能先成为CPU/内存瓶颈，workers先4/8再测32；MiniWorld需测renderer实际后端。框架指标不足以证明GPU已用满，正式验收还需GPU利用率/显存、有效tokens/s和transition/s。

## 记忆与prompt

- ScienceWorld调用`text_agent.agent.prompts`原始函数；MiniWorld调用`vlm_miniworld_lora_ppo.nav_prompts`原始函数。运行manifest记录源文件和SHA256。图像仅适配为PNG data URL，文本不改。
- MiniWorld复用typed patch与MemoryStore验证；ScienceWorld复用snapshot schema。这里完整JSON/引用验证失败时不提交，也不会补成空记忆。
- `memory_failure_policy=retain`保留旧快照和游标，按冷却间隔重试；`skip`显式记录跳过区间。Actor窗口仍按既有合同，批量写入存在滞后，日志记录cursor与batch范围。
- 无记忆条件设`memory_enabled=false`。Actor和writer各自的生成设置可配置，默认不启用thinking/few-shot或额外执行状态。
- 旧MiniWorldthinking prompt含“强制FORWARD”文本，当前新框架的执行策略为修复后失败结束；若启用该旧thinking prompt，需要明确记录此行为差异，不能把旧fallback生成的位移算成模型正常输出。

## ScienceWorld 冻结 agent 迁移（prompt v2）

原有 `text_agent` 冻结 agent 现在可以直接跑在LangGraph graph上，输入仍是同一份text_agent manifest：

```bash
TEXT_AGENT_PATH=/path/to/checkout python -m langgraph_agent.cli scienceworld \
  --output /absolute/path/to/new-run --manifest /path/to/manifest_dev.json \
  --config langgraph_agent/examples/runtime.json \
  --asset-dir /path/to/scienceworld_t5_assets --java-bin /path/to/java/bin \
  --prompt-version v2 --action-mode free_form --window 8 --recovery-retries 1 \
  --conditions off,on
```

未给`--manifest`时用`--tasks/--variations-per-task/--step-limit/--split`现场构建。`--text-agent-path`（或环境变量`TEXT_AGENT_PATH`）决定复用哪份`text_agent`；若该包已被其他路径提前导入，框架会直接报错而不是静默使用旧prompt。未提供时走仓库内旧bundle（只支持v1调用形状），依赖v2/menu的逐字节对齐测试会自动跳过。`--scripted`不需要模型服务，用于管道冒烟。

对齐范围：actor和rescue消息直接调用`text_agent.agent.prompts`（v2的固定scene、memory块、recent窗口、admissible/菜单块），菜单由`text_agent.agent.menu`选择；解析调用`text_agent.agent.parsing.parse_action`并启用v2的`strip_fence/reject_placeholder/normalize_admissible`；失败按`recovery_retries`重试，耗尽后为`format_failure`，配置`fallback_action`时执行该动作并记`fallback_used`。condition名沿用`<thinking>__<action_mode>__<memory_mode>[__v2]`。

输出`episodes.jsonl`的字段与旧runner一致（condition/task/success/score/steps/end_reason/protocol/generation/transitions），`summary.json/md`直接由`text_agent.eval.metrics.write_summary`生成，因此旧的汇总脚本可直接复用。每个condition在`conditions/<condition>/`下有独立的run目录；LangGraph会拒绝复用已有run目录，重跑请换`--output`。完整prompt保存在每episode的`events.jsonl`，不再另写`requests/`镜像。

当前框架默认`memory_enabled=false`（等价旧`short_window`）；要启用`text_memory`需`--memory`并提供summarizer设置。内建serving仍只输出命令；模型服务需先启动，采样参数（max_tokens/temperature/top_p）与old job一致时用`--max-tokens/--temperature/--top-p`覆盖。

Primus 单行启动（1×GPU，脚本内先起 vLLM 再跑整套）：

```bash
bash /root/code/AgileCode/langgraph_agent/launch_primus.sh
```

默认 `v2 + free_form + short_window`、dev 60 episode/臂、`off,on`、`max_tokens=8192`、`recovery_retries=2`、`concurrency=6`，与已发表 9B free_form 作业同参数；模型路径取 `PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR`/`SCIENCEWORLD_MODEL_PATH`，资源目录取 `SCIENCEWORLD_ASSET_ROOT`。输出写到 `$PRIMUS_SAVE_CHECKPOINT_DIR/langgraph_agent/langgraph-<UTC时间>/`，vLLM 日志在同目录 `vllm.log`。追加 CLI 参数可覆盖默认值。

## 日志与checkpoints

输出目录：run.json、servers.json（真实HTTP）、summary.json，以及`episodes/<id>/manifest.json、observations/、frames/、transitions/、events.jsonl、result.json`。

每次请求保存完整文字、图像路径/哈希、采样设置、模型lease；保存final/reasoning、停止原因、token用量及logprobs/token IDs（服务实际返回才有）。audit单独保存，不送入prompt。summary墙钟按整套并发运行计，不累加episode耗时冒充吞吐。

`checkpoint_sqlite`启用LangGraph AsyncSqliteSaver。它保存图状态，不是环境物理快照。本机环境worker缓存最近32个step收据，旧ID过期会拒绝重做；因此不能靠SQLite跨worker死亡恢复环境。重启后的精确重放/快照恢复尚未提供。

## 扩展环境、奖励与训练采样

自定义环境：episode.environment使用新名称，options.factory指定`module:factory`。工厂在spawn进程内构建适配器，需实现reset(spec)、step(action)、close；返回public、audit、reward、terminated、truncated。自定义prompt通过RuntimeConfig.prompt_bindings设置`environment: module:factory`，实现PromptBinding相同方法，不必修改图核心。

RewardHook返回命名的附加奖励分量；原生奖励独立保留。它可使用audit计算奖励，但不会把audit加入Actor输入。TrajectorySink以episode_id/index幂等写入；提供JsonlTrajectorySink例子。

AgentRuntime.update_weights在本控制器所有episode结束且请求排空后调用WeightUpdateHook，hook负责实际后端加载、cache失效及版本回读。多采样控制器共享一个endpoint时，外部trainer还必须建立全局barrier；本地lease表不能证明其他进程已停止。未实现PPO trainer、全局分布式协调或后端专用热更新API。

通用chat的logprobs/token IDs不一定满足PPO概率/response-mask合同；当前结果明确标记`training_logprobs_available=false`，需要后续训练集成验收。

## 当前验证边界

本地测试覆盖真实LangGraph循环、批处理/背压、慢记忆请求隔离、两个环境的公开信息权限、动作幂等、严格记忆写入、失败恢复、SQLite checkpoint和模型版本barrier；ScienceWorld迁移另有prompt/菜单/rescue逐字节对齐、两次修复、fallback、end_reason与suite输出测试（共24项）。真实环境用脚本回复检查执行和日志，不是VLM成功率评测。尚未实测GPU模型推理、多卡扩展率或训练加速。
