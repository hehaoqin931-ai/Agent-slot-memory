# text_agent — frozen text-agent harness (ScienceWorld / ALFWorld)

Implements the frozen-agent spec: one parsed JSON action per environment step,
N=8 recent transitions, optional K=4 text-memory snapshot, thinking on/off via
vLLM `chat_template_kwargs`, and a replayable per-episode log. No learning code.

## Layout

- `envs/` — ScienceWorld adapter (score==100 success rule, per-spec step budget),
  ALFWorld adapter (guarded), `FakeEnv` for tests.
- `agent/` — prompts (v1 verbatim from the spec, opt-in v2), strict parser,
  window renderer, memory scheduler/writer, policy, episode runner
  (`run_episode`, `run_suite`).
- `inference/` — OpenAI-compatible client, backend profiles (vLLM/SGLang-ready).
- `eval/` — manifest build/load (`episode_sha256`), metrics aggregation.
- `cli.py` — `build-manifest`, `run`, `smoke`.
- `run_primus.py` — serve model with vLLM, probe thinking modes, run conditions.
- `launch_primus.sh` — Java + py4j bootstrap, then `run_primus`.

## Local checks

```bash
python -m text_agent.tests.run_all                      # 19 contract tests, no model
PATH=<ScienceWorld/.conda/bin>:$PATH PYTHONPATH=$PWD \
  <ScienceWorld/.conda/bin/python> -m text_agent.cli smoke \
  --asset-dir <bundle>/scienceworld_t5_assets           # real JVM round-trip
```

The smoke accepts the bundle root containing `scienceworld/environment/`
(adapter inserts it on `sys.path`; the jar is located automatically).

## Primus job (single physical line)

```bash
bash /root/code/AgileCode/text_agent/launch_primus.sh --tasks boil --variations-per-task 1 --step-limit 10 --conditions off --concurrency 2
```

Defaults: served model `/primus_actor_source_checkpoint/Qwen3.5-0.8B`,
ScienceWorld dev split (2 variations/task, 100 steps), `free_form`,
`short_window`, thinking `off,on`, reasoning parser `qwen3`.

## Outputs (under `$PRIMUS_SAVE_CHECKPOINT_DIR/text_agent/<run>/`)

- `manifest.json` + `episode_sha256`
- `episodes.jsonl` and `episodes/<condition>/<episode>.json` (public obs, commands,
  next obs, reward, score, terminated/truncated, protocol counters, memory state)
- `requests/<condition>/<episode>.jsonl` (final, reasoning if enabled, tokens,
  finish_reason, latency, parse errors, recovery)
- `summary.{json,md}`, `job_summary.json`, `vllm.log`

## Prompt v2 (opt-in)

`--prompt-version v2` switches the actor prompt and adds parser guards; v1 stays
the default and is byte-identical to the spec, so old runs remain reproducible.
Condition names get a `__v2` suffix, so v1/v2 outputs never overwrite each other.

- system prompt: ScienceWorld command grammar, the literal rejection message,
  format examples marked "do not copy", three one-decision examples, and the
  instruction to keep reasoning in the reasoning channel.
- user prompt: `Task` / fixed `Scene` (the reset observation stays visible) /
  recent transitions / admissible list (bare lines when enabled) / contract.
- parser guards: strip one surrounding markdown fence, reject echoed
  placeholders (`placeholder` error kind), and accept an admissible command that
  differs only in case, spacing or a trailing period.
- recovery: `--recovery-retries N` (default 1) with the previous reply and the
  error kind quoted back; optional `--fallback-action` (default off) is executed
  and counted in `protocol.fallbacks` when every attempt fails.
- `--record-prompts` stores the exact messages per request for auditing.

## Rules kept from the spec

- Success is `score >= 100`; `done` also fires on step limit and `score < 0`.
- One parsed action → exactly one `env.step`; transport retries never replay a step.
- v1: one format-recovery request per decision with the same public observation.
  v2: up to `--recovery-retries` requests, same observation plus the error.
- `free_form` requests never contain candidate commands or private fields.
- Memory: N=8/K=4 → first write before the decision after 12, then after 16.
