#!/usr/bin/env bash
# Primus entry for structured, isolated and continual memory arms.
# Arms share inference replicas. Each arm owns its own memory bank.
set -Eeuo pipefail

SM_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
SM_SAVE="/${SM_SAVE#/}"
SM_MODEL="$(SLOT_MODEL="${SLOT_MODEL:-}" python - <<'PY'
import os
from pathlib import Path
explicit = os.environ.get('SLOT_MODEL', '').strip()
if explicit:
    print(explicit)
    raise SystemExit
mount = os.environ.get('PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR')
if mount:
    root = Path(mount)
    iteration = os.environ.get('PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME')
    if iteration and (root / iteration).exists():
        print(root / iteration)
        raise SystemExit
    if (root / 'config.json').exists():
        print(root)
        raise SystemExit
    candidates = sorted(p for p in root.iterdir() if (p / 'config.json').exists())
    if len(candidates) == 1:
        print(candidates[0])
        raise SystemExit
    raise SystemExit(f'cannot pick one model under {root}: {candidates}')
print('/primus_actor_source_checkpoint/Qwen3.5-0.8B')
PY
)"
SM_ENV="${SLOT_ENV:-scienceworld}"
SM_ARMS="${SLOT_ARMS:-structured,slot,slot_continual}"
SM_GPUS="${SLOT_GPUS:-1}"
SM_ASSET="${SCIENCEWORLD_ASSET_ROOT:-/primus_datasets/external_data/edu/mllm/hippocampus_hehao/data/scienceworld_t5_assets}"
SM_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SM_TAG="${SLOT_MODEL_TAG:-$(basename "$SM_MODEL")}"
SM_STAMP="${SLOT_RUN_STAMP:-$(date -u +%Y%m%d-%H%M%S)}"
SM_OUT="$SM_SAVE/slot_memory/$SM_ENV/$SM_TAG-$SM_STAMP"
SM_EPISODES="${SLOT_EPISODES:-0}"
SM_SW_WORKERS="${SLOT_SW_WORKERS:-6}"
SM_MW_WORKERS="${SLOT_MW_WORKERS:-16}"
SM_MW_STEPS="${SLOT_MW_MAX_STEPS:-1024}"
SM_GPU_MEM="${SLOT_GPU_MEM:-0.55}"
SM_SW_GPU_MEM="${SLOT_SW_GPU_MEM:-0.60}"
SM_MAX_NUM_SEQS="${SLOT_VLLM_MAX_NUM_SEQS:-32}"
SM_REPLAY_CAPACITY="${SLOT_REPLAY_CAPACITY:-2048}"
SM_REPLAY_SAMPLES="${SLOT_REPLAY_SAMPLES:-32}"
SM_PIDS=""

mkdir -p "$SM_OUT"
exec > >(tee -a "$SM_OUT/launch.log") 2>&1
trap 'status=$?; printf "FATAL: slot launcher failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'for p in $SM_PIDS; do kill "$p" 2>/dev/null || true; done' EXIT

printf '[slot] env=%s model=%s arms=%s gpus=%s out=%s code=%s\n' \
  "$SM_ENV" "$SM_MODEL" "$SM_ARMS" "$SM_GPUS" "$SM_OUT" "$SM_CODE"
case "$SM_ENV" in scienceworld|miniworld) ;; *) printf 'FATAL: bad SLOT_ENV=%s\n' "$SM_ENV"; exit 2;; esac
for arm in ${SM_ARMS//,/ }; do
  case "$arm" in structured|slot|slot_no_phase|slot_continual|slot_continual_no_replay) ;;
    *) printf 'FATAL: bad slot arm %s\n' "$arm"; exit 2;; esac
done
test -s "$SM_MODEL/config.json" || { printf 'FATAL: model config missing: %s\n' "$SM_MODEL"; exit 2; }
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

for SM_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [[ -f "$SM_LIST" ]] && sed -i 's|mirrors\.cloud\.aliyuncs\.com|mirrors.aliyun.com|g' "$SM_LIST"
done
# The BJ H20 pool cannot reach the internal mirror; a wrong index silently
# falls back to pypi.org at tens of KB/s. Default to the public mirror and
# only prefer the internal one when this pod can actually reach it.
SM_INDEX="https://mirrors.aliyun.com/pypi/simple/"
if curl -fsI --max-time 8 https://mirrors.cloud.aliyuncs.com/pypi/simple/ >/dev/null 2>&1; then
  SM_INDEX="https://mirrors.cloud.aliyuncs.com/pypi/simple/"
fi
printf '[slot] pip index=%s\n' "$SM_INDEX"
if [[ "$SM_ENV" == miniworld ]]; then
  (apt-get update -qq && apt-get install -y -qq libglu1-mesa libegl1 libgl1-mesa-dri) >/dev/null 2>&1 || true
  python -m pip install --disable-pip-version-check -q -i "$SM_INDEX" \
    miniworld==2.1.0 pyglet==1.5.31 gymnasium==1.2.1
else
  if ! command -v java >/dev/null 2>&1; then
    for SM_JAVA in /usr/lib/jvm/*/bin/java; do
      if [[ -x "$SM_JAVA" ]]; then export PATH="$(dirname "$SM_JAVA"):$PATH"; break; fi
    done
  fi
  if ! command -v java >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    apt-get update -y && DEBIAN_FRONTEND=noninteractive \
      apt-get install -y --no-install-recommends openjdk-17-jre-headless
  fi
  command -v java >/dev/null 2>&1 || { printf 'FATAL: java runtime unavailable\n'; exit 2; }
  java -version
  python -m pip install --disable-pip-version-check -q -i "$SM_INDEX" py4j
fi
python -m pip install --disable-pip-version-check -q -i "$SM_INDEX" jsonschema pillow \
  'langgraph==1.2.24' 'langgraph-checkpoint==4.3.2' 'langgraph-checkpoint-sqlite==3.1.3' \
  'langgraph-prebuilt==1.1.3' 'langgraph-sdk==0.4.14' 'langchain-core==1.8.5'

export PYTHONUNBUFFERED=1 EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 \
  TOKENIZERS_PARALLELISM=false VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$SM_CODE"

SM_PORTS=""
for i in $(seq 0 $((SM_GPUS - 1))); do
  SM_PORTS="$SM_PORTS $((8000 + i))"
done

printf '[slot] validating Python imports, arm configs and environment manifest\n'
timeout --kill-after=10s "${SLOT_PREFLIGHT_TIMEOUT_S:-300}" \
  python - "$SM_OUT" "$SM_PORTS" "$SM_ENV" "$SM_ARMS" "$SM_ASSET" "$SM_CODE" \
  "$SM_SW_WORKERS" "$SM_MW_WORKERS" "$SM_MW_STEPS" "$SM_EPISODES" \
  "$SM_REPLAY_CAPACITY" "$SM_REPLAY_SAMPLES" <<'PY'
import json, sys
from pathlib import Path
from langgraph_agent.bindings import PromptBinding
from langgraph_agent.config import RuntimeConfig
from langgraph_agent.runtime import AgentRuntime
out, ports, env, arms, asset, code, sw_workers, mw_workers, mw_steps, episodes, capacity, samples = sys.argv[1:]
out, code = Path(out), str(code)
ports = [int(p) for p in ports.split()]
arms = [a for a in arms.split(',') if a]
if not arms or len(set(arms)) != len(arms) or not ports or int(episodes) < 0:
    raise SystemExit('expected unique arms, one or more replicas and SLOT_EPISODES >= 0')
if any(arm.startswith('slot') for arm in arms):
    from langgraph_agent.slot_binding import SlotBank
    from langgraph_agent.episodic_summary.writer import SummaryWriter
endpoints = [{'name': f'gpu{i}', 'base_url': f'http://127.0.0.1:{p}/v1', 'model': 'qwen3p5',
              'backend': 'vllm', 'policy_version': 'frozen-checkpoint', 'max_concurrency': 16}
             for i, p in enumerate(ports)]

def write_config(arm):
    is_slot = arm.startswith('slot')
    continual = arm.startswith('slot_continual')
    if env == 'scienceworld':
        cfg = {
            'endpoints': endpoints,
            'actor': {'max_tokens': 8192, 'temperature': 0.6, 'top_p': 0.95, 'thinking': False},
            'summarizer': {'max_tokens': 2048 if is_slot else 1536,
                           'temperature': 0.0, 'top_p': 1.0, 'thinking': False},
            'environment_workers': int(sw_workers), 'max_batch_size': 8,
            'max_batch_wait_ms': 8, 'max_inflight_batches': 4, 'window': 8,
            'memory_batch': 4, 'memory_failure_policy': 'retain', 'request_timeout_s': 180.0,
            'action_mode': 'free_form', 'prompt_version': 'v2', 'recovery_retries': 2,
            'text_agent_path': code, 'memory_enabled': True,
        }
    else:
        cfg = {
            'endpoints': endpoints,
            'actor': {'max_tokens': 32, 'temperature': 1.0, 'top_p': 1.0, 'thinking': False},
            'actor_mode': 'json_line',
            'summarizer': {'max_tokens': 1024, 'temperature': 0.0, 'top_p': 1.0, 'thinking': False},
            'environment_workers': int(mw_workers), 'max_batch_size': 8,
            'max_batch_wait_ms': 8, 'max_inflight_batches': 4, 'window': 4,
            'memory_batch': 8, 'memory_failure_policy': 'retain', 'request_timeout_s': 180.0,
            'memory_enabled': True,
        }
        if not is_slot:
            from vlm_miniworld_lora_ppo.nav_prompts import PATCH_SCHEMA
            cfg['summarizer']['extra_body'] = {'response_format': {
                'type': 'json_schema',
                'json_schema': {'name': 'memory_patch', 'schema': PATCH_SCHEMA}}}
    cfg.update(memory_representation='slot' if is_slot else 'structured',
               slot_scope='continual' if continual else 'episode',
               slot_read_phase=arm != 'slot_no_phase', slot_replay_capacity=int(capacity),
               slot_replay_samples=0 if arm.endswith('_no_replay') else int(samples))
    if continual:
        cfg['environment_workers'] = 1
    runtime = RuntimeConfig.from_dict(cfg)
    binding = PromptBinding(env, runtime)
    print(f'[slot] arm={arm} prompt={binding.source_path} sha={binding.source_sha256}', flush=True)
    (out / f'runtime_{arm}.json').write_text(json.dumps(runtime.to_dict(), indent=2))

for arm in arms:
    write_config(arm)

if env == 'scienceworld':
    from text_agent.envs.scienceworld_env import ScienceWorldAdapter
    from text_agent.eval.manifests import build_scienceworld_manifest, manifest_specs, save_manifest
    adapter = ScienceWorldAdapter(asset_dir=asset or None)
    try:
        print(f'[slot] scienceworld preflight source={sys.modules[ScienceWorldAdapter.__module__].__file__} '
              f'jar={adapter.jar}', flush=True)
        manifest = build_scienceworld_manifest(adapter, split='dev', tasks=None,
                                               variations_per_task=2, step_limit=100)
        first, = manifest_specs(manifest, limit=1)
        adapter.reset(first)
        adapter.step('look around')
    finally:
        adapter.close()
    path = out / 'manifest_dev.json'
    save_manifest(manifest, path)
    print(f'[slot] scienceworld manifest episodes={len(manifest["episodes"])} '
          f'sha={manifest.get("episode_sha256")}', flush=True)
else:
    import subprocess
    manifest_path = out / 'manifest_confirmation.json'
    subprocess.run([sys.executable, '-m', 'vlm_miniworld_lora_ppo.generate_summary_ppo_manifest',
                    '--out', str(manifest_path)], check=True, cwd=code)
    manifest = json.loads(manifest_path.read_text())
    from langgraph_agent.miniworld import suite_from_manifest
    specs = suite_from_manifest(manifest, max_steps=int(mw_steps))
    if int(episodes) > 0:
        specs = specs[: int(episodes)]
    (out / 'episodes.json').write_text(json.dumps(specs))
    print(f'[slot] miniworld episodes={len(specs)} '
          f'layout={manifest["layout_sha256"][:16]}', flush=True)
PY

printf '[slot] starting vLLM max_num_seqs=%s\n' "$SM_MAX_NUM_SEQS"
for port in $SM_PORTS; do
  i=$((port - 8000))
  if [[ "$SM_ENV" == scienceworld ]]; then
    serve_args=(--max-model-len 32768 --gpu-memory-utilization "$SM_SW_GPU_MEM" --reasoning-parser qwen3)
  else
    serve_args=(--max-model-len 8192 --gpu-memory-utilization "$SM_GPU_MEM" --limit-mm-per-prompt '{"image": 16}')
  fi
  CUDA_VISIBLE_DEVICES="$i" vllm serve "$SM_MODEL" \
    --served-model-name qwen3p5 --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --max-num-seqs "$SM_MAX_NUM_SEQS" --enable-prefix-caching \
    --trust-remote-code --gdn-prefill-backend triton "${serve_args[@]}" \
    > "$SM_OUT/vllm-$i.log" 2>&1 &
  SM_PIDS="$SM_PIDS $!"
  printf '[slot] vllm pid=%s gpu=%s port=%s\n' "$!" "$i" "$port"
done

read -r -a serving_pids <<< "$SM_PIDS"
for port in $SM_PORTS; do
  i=$((port - 8000))
  ready=0
  for _ in $(seq 1 360); do
    kill -0 "${serving_pids[$i]}" 2>/dev/null || break
    if curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 5
  done
  if [[ "$ready" != 1 ]]; then
    printf 'FATAL: vllm on port %s exited or failed readiness\n' "$port"
    tail -n 80 "$SM_OUT/vllm-$i.log" || true
    exit 3
  fi
done
printf '[slot] all %s vllm replicas ready\n' "$SM_GPUS"

SM_OK=1
for arm in ${SM_ARMS//,/ }; do
  printf '[slot] === arm %s ===\n' "$arm"
  if [[ "$SM_ENV" == scienceworld ]]; then
    extra=()
    if [[ "$arm" == slot* ]]; then extra=(--memory-representation slot); else extra=(--memory); fi
    workers="$SM_SW_WORKERS"
    if [[ "$arm" == slot_continual* ]]; then workers=1; fi
    python -u -m langgraph_agent.cli scienceworld --output "$SM_OUT/$arm" \
      --manifest "$SM_OUT/manifest_dev.json" --config "$SM_OUT/runtime_$arm.json" \
      --text-agent-path "$SM_CODE" --asset-dir "$SM_ASSET" \
      --prompt-version v2 --action-mode free_form --window 8 --recovery-retries 2 \
      --memory-batch 4 --max-tokens 8192 --temperature 0.6 --top-p 0.95 \
      --concurrency "$workers" --limit "$SM_EPISODES" --conditions off "${extra[@]}" || SM_OK=0
  else
    python -u -m langgraph_agent.cli run --config "$SM_OUT/runtime_$arm.json" \
      --episodes "$SM_OUT/episodes.json" --output "$SM_OUT/$arm" || SM_OK=0
  fi
  # Keep the per-arm numbers on one early line: the runner's verbose summary can
  # push the final report out of the platform log window on large runs.
  python - "$SM_OUT" "$SM_ENV" "$arm" <<'PY' || SM_OK=0
import json, sys
from pathlib import Path
out, env, arm = sys.argv[1:]
folder = Path(out) / arm
if env == 'scienceworld':
    data = json.loads((folder / 'job_summary.json').read_text())
    run, = data['arms'].values()
    run = {**run, 'actual_wall_seconds': run['wall_sec']}
else:
    run = json.loads((folder / 'summary.json').read_text())
keys = ('episodes', 'successes', 'transitions', 'actual_wall_seconds', 'infra_errors',
        'environment_workers', 'slot_binding')
row = {'arm': arm, **{key: run[key] for key in keys if key in run}}
(folder / 'arm_result.json').write_text(json.dumps(row, indent=2))
print('SLOT_ARM_RESULT ' + json.dumps(row), flush=True)
PY
done

python - "$SM_OUT" "$SM_ARMS" <<'PY'
import json, sys
from pathlib import Path
out, arms = Path(sys.argv[1]), [a for a in sys.argv[2].split(',') if a]
rows = []
for arm in arms:
    f = out / arm / 'arm_result.json'
    if not f.exists():
        rows.append({'arm': arm, 'error': 'missing arm_result.json'})
        continue
    s = json.loads(f.read_text())
    rows.append({**s, 'success_rate': s['successes'] / s['episodes'] if s['episodes'] else None})
(out / 'arms_summary.json').write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
PY

printf '[slot] done out=%s ok=%s\n' "$SM_OUT" "$SM_OK"
exit $((1 - SM_OK))
