#!/usr/bin/env bash
# Primus entry for the 9B fixed-layout navigation suite (MiniGrid + MiniWorld).
# One frozen 9B VL checkpoint is served per replica; navigation_slot_eval arms
# are distributed across replicas and run in parallel. Each arm owns its memory.
set -Eeuo pipefail

NAV_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
NAV_SAVE="/${NAV_SAVE#/}"
NAV_MODEL="$(NAV_MODEL_PATH="${NAV_MODEL_PATH:-}" python - <<'PY'
import os
from pathlib import Path
explicit = os.environ.get('NAV_MODEL_PATH', '').strip()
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
print('/primus_actor_source_checkpoint/Qwen3.5-VL-9B')
PY
)"
NAV_SERVED="${NAV_SERVED_MODEL_NAME:-qwen3p5-vl-multimodal-geometry_xml_sft_9b}"
NAV_ENV="${NAV_ENV:?set NAV_ENV=minigrid|miniworld}"
NAV_ARMS="${NAV_ARMS:-structured}"
NAV_GPUS="${NAV_GPUS:-1}"
NAV_REPLICAS="${NAV_REPLICAS:-$NAV_GPUS}"
NAV_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
NAV_TAG="${NAV_MODEL_TAG:-$(basename "$NAV_MODEL")}"
NAV_STAMP="${NAV_RUN_STAMP:-$(date -u +%Y%m%d-%H%M%S)}"
NAV_OUT="$NAV_SAVE/navigation_slot_9b/$NAV_ENV/$NAV_TAG-$NAV_STAMP"
NAV_GPU_MEM="${NAV_GPU_MEM:-0.55}"
NAV_MAX_MODEL_LEN="${NAV_MAX_MODEL_LEN:-8192}"
NAV_MAX_NUM_SEQS="${NAV_MAX_NUM_SEQS:-32}"
NAV_PIDS=""

mkdir -p "$NAV_OUT"
exec > >(tee -a "$NAV_OUT/launch.log") 2>&1
trap 'status=$?; printf "FATAL: navigation launcher failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'for p in $NAV_PIDS; do kill "$p" 2>/dev/null || true; done' EXIT

printf '[nav] env=%s model=%s served=%s arms=%s gpus=%s replicas=%s out=%s code=%s\n' \
  "$NAV_ENV" "$NAV_MODEL" "$NAV_SERVED" "$NAV_ARMS" "$NAV_GPUS" "$NAV_REPLICAS" "$NAV_OUT" "$NAV_CODE"
case "$NAV_ENV" in minigrid|miniworld) ;; *) printf 'FATAL: bad NAV_ENV=%s\n' "$NAV_ENV"; exit 2;; esac
for arm in ${NAV_ARMS//,/ }; do
  case "$arm" in
    structured|slot_episode|slot_continual_once|slot_continual_replay_2|slot_continual_replay_4|slot_continual_replay_6|slot_continual_replay_8|slot_continual_replay_10) ;;
    *) printf 'FATAL: bad navigation arm %s\n' "$arm"; exit 2;; esac
done
if (( NAV_REPLICAS < 1 || NAV_REPLICAS > NAV_GPUS )); then
  printf 'FATAL: NAV_REPLICAS=%s must be within 1..NAV_GPUS=%s\n' "$NAV_REPLICAS" "$NAV_GPUS"; exit 2
fi
test -s "$NAV_MODEL/config.json" || { printf 'FATAL: model config missing: %s\n' "$NAV_MODEL"; exit 2; }
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

for NAV_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [[ -f "$NAV_LIST" ]] && sed -i 's|mirrors\.cloud\.aliyuncs\.com|mirrors.aliyun.com|g' "$NAV_LIST"
done
NAV_INDEX="https://mirrors.aliyun.com/pypi/simple/"
if curl -fsI --max-time 8 https://mirrors.cloud.aliyuncs.com/pypi/simple/ >/dev/null 2>&1; then
  NAV_INDEX="https://mirrors.cloud.aliyuncs.com/pypi/simple/"
fi
printf '[nav] pip index=%s\n' "$NAV_INDEX"
if [[ "$NAV_ENV" == miniworld ]]; then
  (apt-get update -qq && apt-get install -y -qq libglu1-mesa libegl1 libgl1-mesa-dri) >/dev/null 2>&1 || true
  python -m pip install --disable-pip-version-check -q -i "$NAV_INDEX" \
    miniworld==2.1.0 pyglet==1.5.31 gymnasium==1.2.1
else
  # bindings.py reuses vlm_miniworld_lora_ppo nav prompts for mini envs, and that
  # package's Linux __init__ imports pyglet before setting headless mode.
  python -m pip install --disable-pip-version-check -q -i "$NAV_INDEX" \
    minigrid==3.1.0 gymnasium==1.3.0 pyglet==1.5.31
fi
python -m pip install --disable-pip-version-check -q -i "$NAV_INDEX" jsonschema pillow httpx \
  'langgraph==1.2.24' 'langgraph-checkpoint==4.3.2' 'langgraph-checkpoint-sqlite==3.1.3' \
  'langgraph-prebuilt==1.1.3' 'langgraph-sdk==0.4.14' 'langchain-core==1.8.5'

export PYTHONUNBUFFERED=1 EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 \
  TOKENIZERS_PARALLELISM=false VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$NAV_CODE"

printf '[nav] validating imports and running scripted smoke for env=%s\n' "$NAV_ENV"
NAV_ENV_PKG="vlm_minigrid"
[[ "$NAV_ENV" == miniworld ]] && NAV_ENV_PKG="vlm_miniworld_lora_ppo"
timeout --kill-after=10s "${NAV_PREFLIGHT_TIMEOUT_S:-420}" python -c \
  "import langgraph_agent, $NAV_ENV_PKG; from langgraph_agent import navigation_slot_eval as n; m=n.load_manifest(n.DEFAULT_MANIFEST, domains=('$NAV_ENV',)); print('[nav] manifest sha', m['manifest_sha256'][:16], 'domain', '$NAV_ENV', 'eps', len(m['domains']['$NAV_ENV']['episodes']))"
rm -rf "$NAV_OUT/_smoke"
# Use the module entry (not stdin) so multiprocessing env workers can spawn.
if ! timeout --kill-after=10s "${NAV_PREFLIGHT_TIMEOUT_S:-420}" \
  python -m langgraph_agent.navigation_slot_eval run --environment "$NAV_ENV" \
  --arm structured --scripted --limit 2 --output-root "$NAV_OUT/_smoke"; then
  printf '[nav] scripted smoke failed; dumping per-episode errors\n'
  find "$NAV_OUT/_smoke" -name result.json -path '*episodes*' -print -exec cat {} \; 2>/dev/null | head -80 || true
  printf 'FATAL: scripted smoke produced infra errors for env=%s\n' "$NAV_ENV"
  exit 1
fi

NAV_PORTS=""
for i in $(seq 0 $((NAV_REPLICAS - 1))); do
  NAV_PORTS="$NAV_PORTS $((8000 + i))"
done

printf '[nav] starting %s vllm replica(s) max_num_seqs=%s\n' "$NAV_REPLICAS" "$NAV_MAX_NUM_SEQS"
for i in $(seq 0 $((NAV_REPLICAS - 1))); do
  port=$((8000 + i))
  CUDA_VISIBLE_DEVICES="$i" vllm serve "$NAV_MODEL" \
    --served-model-name "$NAV_SERVED" --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --max-model-len "$NAV_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$NAV_GPU_MEM" --max-num-seqs "$NAV_MAX_NUM_SEQS" \
    --limit-mm-per-prompt '{"image": 16}' --enable-prefix-caching --trust-remote-code \
    --gdn-prefill-backend triton \
    > "$NAV_OUT/vllm-$i.log" 2>&1 &
  NAV_PIDS="$NAV_PIDS $!"
  printf '[nav] vllm pid=%s gpu=%s port=%s\n' "$!" "$i" "$port"
done

read -r -a serving_pids <<< "$NAV_PIDS"
for port in $NAV_PORTS; do
  i=$((port - 8000))
  ready=0
  for _ in $(seq 1 360); do
    kill -0 "${serving_pids[$i]}" 2>/dev/null || break
    if curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
      ready=1; break
    fi
    sleep 5
  done
  if [[ "$ready" != 1 ]]; then
    printf 'FATAL: vllm on port %s exited or failed readiness\n' "$port"
    tail -n 80 "$NAV_OUT/vllm-$i.log" || true
    exit 3
  fi
done
printf '[nav] all %s vllm replica(s) ready\n' "$NAV_REPLICAS"

# Distribute arms round-robin across replicas; each replica runs its arms serially.
NAV_OK=1
pids=""
for r in $(seq 0 $((NAV_REPLICAS - 1))); do
  port=$((8000 + r))
  (
    idx=0
    for arm in ${NAV_ARMS//,/ }; do
      if (( idx % NAV_REPLICAS != r )); then idx=$((idx + 1)); continue; fi
      idx=$((idx + 1))
      printf '[nav] replica=%s port=%s === arm %s ===\n' "$r" "$port" "$arm"
      if ! python -u -m langgraph_agent.navigation_slot_eval run \
          --environment "$NAV_ENV" --arm "$arm" \
          --base-url "http://127.0.0.1:$port/v1" --output-root "$NAV_OUT"; then
        printf '[nav] replica=%s arm=%s returned non-zero\n' "$r" "$arm"
      fi
      python - "$NAV_OUT" "$NAV_ENV" "$arm" <<'PY' || true
import json, sys
from pathlib import Path
out, env, arm = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
f = out / env / arm / 'experiment_result.json'
if not f.exists():
    print('NAV_ARM_RESULT ' + json.dumps({'arm': arm, 'error': 'missing experiment_result.json'}))
else:
    r = json.loads(f.read_text())
    row = {k: r.get(k) for k in ('environment', 'arm', 'episodes', 'infra_errors',
                                 'successes', 'success_rate', 'last_20_success_rate')}
    print('NAV_ARM_RESULT ' + json.dumps(row), flush=True)
PY
    done
  ) &
  pids="$pids $!"
done
for p in $pids; do
  if ! wait "$p"; then NAV_OK=0; fi
done

python - "$NAV_OUT" "$NAV_ENV" "$NAV_ARMS" <<'PY'
import json, sys
from pathlib import Path
out, env, arms = Path(sys.argv[1]), sys.argv[2], [a for a in sys.argv[3].split(',') if a]
rows = []
for arm in arms:
    f = out / env / arm / 'experiment_result.json'
    if not f.exists():
        rows.append({'arm': arm, 'error': 'missing experiment_result.json'}); continue
    r = json.loads(f.read_text())
    rows.append({k: r.get(k) for k in ('environment', 'arm', 'episodes', 'infra_errors',
                                       'successes', 'success_rate', 'last_20_success_rate')})
(out / 'arms_summary.json').write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
PY

printf '[nav] done out=%s ok=%s\n' "$NAV_OUT" "$NAV_OK"
exit $((1 - NAV_OK))
