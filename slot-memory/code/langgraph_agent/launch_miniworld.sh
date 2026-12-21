#!/usr/bin/env bash
# Primus entry: junction-mode MiniWorld (45 deg turns, 1 m forward, landmark
# nodes) evaluated through the LangGraph agent on 4 single-GPU vLLM replicas.
# One job = one model; arms run back to back on the same replicas.
set -Eeuo pipefail

MW_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
MW_SAVE="/${MW_SAVE#/}"
MW_MODEL="$(MINIWORLD_MODEL="${MINIWORLD_MODEL:-}" python - <<'PY'
import os
from pathlib import Path
explicit = os.environ.get('MINIWORLD_MODEL', '').strip()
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
MW_ROWS="${MINIWORLD_ROWS:-8}"
MW_COLS="${MINIWORLD_COLS:-${MINIWORLD_ROWS:-8}}"
MW_TAG="${MINIWORLD_RUN_TAG:-mw-junction-${MW_ROWS}x${MW_COLS}-$(basename "$MW_MODEL")-$(date -u +%Y%m%d-%H%M%S)}"
MW_OUT="$MW_SAVE/$MW_TAG"
MW_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MW_GPUS="${MINIWORLD_GPUS:-4}"
MW_EPISODES="${MINIWORLD_EPISODES:-100}"
MW_MAX_STEPS="${MINIWORLD_MAX_STEPS:-1024}"
MW_WORKERS="${MINIWORLD_WORKERS:-16}"
MW_WINDOW="${MINIWORLD_WINDOW:-4}"
MW_MEM_BATCH="${MINIWORLD_MEMORY_BATCH:-8}"
MW_SUMM_TOKENS="${MINIWORLD_SUMMARIZER_TOKENS:-1024}"
MW_SUMM_SCHEMA="${MINIWORLD_SUMMARIZER_SCHEMA:-json_schema}"
MW_ARMS="${MINIWORLD_ARMS:-nomem,memory}"
MW_GPU_MEM="${MINIWORLD_GPU_MEM:-0.55}"
MW_MAX_LEN="${MINIWORLD_MAX_MODEL_LEN:-8192}"
MW_MAX_IMAGES="${MINIWORLD_MAX_IMAGES:-16}"
MW_MAX_SEQS="${MINIWORLD_MAX_SEQS:-32}"
MW_CONCURRENCY="${MINIWORLD_ENDPOINT_CONCURRENCY:-16}"
MW_REQ_TIMEOUT="${MINIWORLD_REQUEST_TIMEOUT:-120}"
MW_PIDS=""

mkdir -p "$MW_OUT"
exec > >(tee -a "$MW_OUT/launch.log") 2>&1
trap 'status=$?; printf "FATAL: miniworld launcher failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'for p in $MW_PIDS; do kill "$p" 2>/dev/null || true; done' EXIT

printf '[mw] model=%s gpus=%s arms=%s episodes=%s max_steps=%s maze=%sx%s window=%s max_len=%s max_images=%s concurrency=%s out=%s code=%s\n' \
  "$MW_MODEL" "$MW_GPUS" "$MW_ARMS" "$MW_EPISODES" "$MW_MAX_STEPS" "$MW_ROWS" "$MW_COLS" \
  "$MW_WINDOW" "$MW_MAX_LEN" "$MW_MAX_IMAGES" "$MW_CONCURRENCY" "$MW_OUT" "$MW_CODE"
test -s "$MW_MODEL/config.json" || { printf 'FATAL: model config missing: %s\n' "$MW_MODEL"; exit 2; }
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

for MW_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list; do
  [[ -f "$MW_LIST" ]] && sed -i 's|mirrors\.aliyun\.com|mirrors.cloud.aliyuncs.com|g' "$MW_LIST"
done
(apt-get update -qq && apt-get install -y -qq libglu1-mesa libegl1 libgl1-mesa-dri) >/dev/null 2>&1 || true
python -m pip install --disable-pip-version-check -q -i https://mirrors.cloud.aliyuncs.com/pypi/simple \
  miniworld==2.1.0 pyglet==1.5.31 gymnasium==1.2.1 jsonschema pillow \
  'langgraph==1.2.24' 'langgraph-checkpoint==4.3.2' 'langgraph-checkpoint-sqlite==3.1.3' \
  'langgraph-prebuilt==1.1.3' 'langgraph-sdk==0.4.14' 'langchain-core==1.8.5'

export PYTHONUNBUFFERED=1 EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 \
  TOKENIZERS_PARALLELISM=false VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$MW_CODE"
python -c "import vlm_miniworld_lora_ppo, miniworld, langgraph; from vlm_miniworld_lora_ppo.env import make_env; from vlm_miniworld_lora_ppo.junction_env import junction_config; make_env(junction_config(rows=int('$MW_ROWS'), cols=int('$MW_COLS'))).close(); print('[mw] junction env', '$MW_ROWS', 'x', '$MW_COLS', 'ok', flush=True)"

MW_PORTS=""
for i in $(seq 0 $((MW_GPUS - 1))); do
  port=$((8000 + i))
  MW_PORTS="$MW_PORTS $port"
  CUDA_VISIBLE_DEVICES="$i" vllm serve "$MW_MODEL" \
    --served-model-name qwen3p5 --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --max-model-len "$MW_MAX_LEN" \
    --gpu-memory-utilization "$MW_GPU_MEM" --max-num-seqs "$MW_MAX_SEQS" \
    --enable-prefix-caching --trust-remote-code \
    --limit-mm-per-prompt "{\"image\": $MW_MAX_IMAGES}" \
    --gdn-prefill-backend triton \
    > "$MW_OUT/vllm-$i.log" 2>&1 &
  MW_PIDS="$MW_PIDS $!"
  printf '[mw] vllm pid=%s gpu=%s port=%s\n' "$!" "$i" "$port"
done

for port in $MW_PORTS; do
  ready=0
  for _ in $(seq 1 360); do
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$port/v1/models', timeout=5)" 2>/dev/null; then
      ready=1
      break
    fi
    sleep 5
  done
  if [[ "$ready" != 1 ]]; then
    printf 'FATAL: vllm on port %s not ready\n' "$port"
    tail -n 80 "$MW_OUT/vllm-$((port - 8000)).log" || true
    exit 3
  fi
done
printf '[mw] all %s vllm replicas ready\n' "$MW_GPUS"

python - "$MW_OUT" "$MW_PORTS" "$MW_EPISODES" "$MW_MAX_STEPS" "$MW_WORKERS" "$MW_WINDOW" "$MW_MEM_BATCH" "$MW_SUMM_TOKENS" "$MW_SUMM_SCHEMA" "$MW_ROWS" "$MW_COLS" "$MW_CONCURRENCY" "$MW_REQ_TIMEOUT" <<'PY'
import json, sys
from pathlib import Path
from langgraph_agent.miniworld import build_suite
from vlm_miniworld_lora_ppo.nav_prompts import PATCH_SCHEMA
(out, ports, episodes, max_steps, workers, window, mem_batch, summ_tokens,
 summ_schema, rows, cols, concurrency, req_timeout) = sys.argv[1:]
out = Path(out)
ports = [int(p) for p in ports.split()]
suite = build_suite(total=int(episodes), max_steps=int(max_steps),
                    rows=int(rows), cols=int(cols), skip_invalid=True)
(out / 'episodes.json').write_text(json.dumps(suite))
base = {
    'endpoints': [{'name': f'gpu{i}', 'base_url': f'http://127.0.0.1:{p}/v1', 'model': 'qwen3p5',
                   'backend': 'vllm', 'policy_version': 'frozen-checkpoint', 'max_concurrency': int(concurrency)}
                  for i, p in enumerate(ports)],
    'actor': {'max_tokens': 32, 'temperature': 0.0, 'top_p': 1.0, 'thinking': False},
    'actor_mode': 'json_line',
    'summarizer': {'max_tokens': int(summ_tokens), 'temperature': 0.0, 'top_p': 1.0, 'thinking': False},
    'environment_workers': int(workers), 'max_batch_size': 8, 'max_batch_wait_ms': 8,
    'max_inflight_batches': 4, 'window': int(window), 'memory_batch': int(mem_batch),
    'memory_failure_policy': 'retain', 'request_timeout_s': float(req_timeout),
}
if summ_schema == 'json_schema':
    base['summarizer']['extra_body'] = {'response_format': {
        'type': 'json_schema',
        'json_schema': {'name': 'memory_patch', 'schema': PATCH_SCHEMA}}}
for arm, memory in (('nomem', False), ('memory', True), ('egocentric_map', True)):
    cfg = dict(base, memory_enabled=memory,
               memory_representation='egocentric_map' if arm == 'egocentric_map' else 'structured')
    (out / f'runtime_{arm}.json').write_text(json.dumps(cfg, indent=2))
print(f'[mw] suite episodes={len(suite)} summarizer max_tokens={summ_tokens} schema={summ_schema}')
PY

MW_OK=1
for arm in ${MW_ARMS//,/ }; do
  arm_out="$MW_OUT/$arm"
  printf '[mw] === arm %s ===\n' "$arm"
  if ! python -u -m langgraph_agent.cli run --config "$MW_OUT/runtime_$arm.json" \
      --episodes "$MW_OUT/episodes.json" --output "$arm_out"; then
    printf '[mw] arm %s failed\n' "$arm"
    MW_OK=0
  fi
done

python - "$MW_OUT" "$MW_ARMS" <<'PY'
import json, sys
from pathlib import Path
out, arms = Path(sys.argv[1]), sys.argv[2].split(',')
rows = []
for arm in arms:
    f = out / arm / 'summary.json'
    if not f.exists():
        rows.append({'arm': arm, 'error': 'missing summary.json'})
        continue
    s = json.loads(f.read_text())
    rows.append({'arm': arm, 'episodes': s['episodes'], 'successes': s['successes'],
                 'wall_seconds': round(s['actual_wall_seconds'], 1),
                 'transitions': s['transitions']})
(out / 'arms_summary.json').write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
PY

printf '[mw] done out=%s ok=%s\n' "$MW_OUT" "$MW_OK"
exit $((1 - MW_OK))
