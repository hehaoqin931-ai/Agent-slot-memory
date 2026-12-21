#!/usr/bin/env bash
# Primus entry for the stitched two-demonstration navigation benchmark.
# One manifest is shared by every arm; arms run sequentially over all replicas.
set -Eeuo pipefail

ST_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
ST_SAVE="/${ST_SAVE#/}"
ST_MODEL="$(ST_MODEL_PATH="${ST_MODEL_PATH:-}" python - <<'PY'
import os
from pathlib import Path
explicit = os.environ.get('ST_MODEL_PATH', '').strip()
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
ST_SERVED="${ST_SERVED_MODEL_NAME:-qwen3p5-vl-multimodal-geometry_xml_sft_9b}"
ST_ENVS="${ST_ENVS:-minigrid}"
ST_ARMS="${ST_ARMS:-window,structured,slot_graph_only,slot_continual_replay_4}"
ST_GPUS="${ST_GPUS:-8}"
ST_TRIALS="${ST_TRIALS:-60}"
ST_WORKERS="${ST_WORKERS:-64}"
ST_MW_WORKERS="${ST_MW_WORKERS:-32}"
ST_PER_ENDPOINT="${ST_PER_ENDPOINT:-16}"
ST_SEED="${ST_SEED:-20261210}"
ST_THRESHOLD="${ST_STITCH_THRESHOLD:-0.88}"
ST_CHECKPOINT="${ST_CHECKPOINT:-ea2bd8b1e741402c9c5c4f39f367c385}"
ST_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ST_TAG="${ST_MODEL_TAG:-$(basename "$ST_MODEL")}"
ST_STAMP="${ST_RUN_STAMP:-$(date -u +%Y%m%d-%H%M%S)}"
ST_OUT="$ST_SAVE/stitched_nav_9b/$ST_TAG-$ST_STAMP"
ST_MANIFEST="${ST_MANIFEST:-$ST_OUT/stitched_manifest.json}"
ST_GPU_MEM="${ST_GPU_MEM:-0.55}"
ST_MAX_MODEL_LEN="${ST_MAX_MODEL_LEN:-8192}"
ST_MAX_NUM_SEQS="${ST_MAX_NUM_SEQS:-32}"
ST_PIDS=""

mkdir -p "$ST_OUT"
exec > >(tee -a "$ST_OUT/launch.log") 2>&1
trap 'status=$?; printf "FATAL: stitched launcher failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'for p in $ST_PIDS; do kill "$p" 2>/dev/null || true; done' EXIT

printf '[stitched] envs=%s model=%s served=%s arms=%s gpus=%s trials=%s workers=%s out=%s code=%s\n' \
  "$ST_ENVS" "$ST_MODEL" "$ST_SERVED" "$ST_ARMS" "$ST_GPUS" "$ST_TRIALS" "$ST_WORKERS" "$ST_OUT" "$ST_CODE"
for env in ${ST_ENVS//,/ }; do
  case "$env" in minigrid|miniworld) ;; *) printf 'FATAL: bad ST_ENVS entry %s\n' "$env"; exit 2;; esac
done
for arm in ${ST_ARMS//,/ }; do
  case "$arm" in
    window|structured|slot_graph_only|slot_graph_continual|slot_schema_graph_only|slot_schema_graph_continual|slot_continual_once|slot_continual_replay_4|slot_schema_continual) ;;
    *) printf 'FATAL: bad stitched arm %s\n' "$arm"; exit 2;; esac
done
if (( ST_GPUS < 1 || ST_GPUS > 8 || ST_TRIALS < 1 || ST_WORKERS < 1 || ST_PER_ENDPOINT < 1 )); then
  printf 'FATAL: invalid gpu/trial/worker/per-endpoint settings\n'; exit 2
fi
test -s "$ST_MODEL/config.json" || { printf 'FATAL: model config missing: %s\n' "$ST_MODEL"; exit 2; }
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

for ST_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [[ -f "$ST_LIST" ]] && sed -i 's|mirrors\.cloud\.aliyuncs\.com|mirrors.aliyun.com|g' "$ST_LIST"
done
ST_INDEX="https://mirrors.aliyun.com/pypi/simple/"
if curl -fsI --max-time 8 https://mirrors.cloud.aliyuncs.com/pypi/simple/ >/dev/null 2>&1; then
  ST_INDEX="https://mirrors.cloud.aliyuncs.com/pypi/simple/"
fi
printf '[stitched] pip index=%s\n' "$ST_INDEX"
if [[ ",${ST_ENVS}," == *",miniworld,"* ]]; then
  (apt-get update -qq && apt-get install -y -qq libglu1-mesa libegl1 libgl1-mesa-dri) >/dev/null 2>&1 || true
  python -m pip install --disable-pip-version-check -q -i "$ST_INDEX" \
    miniworld==2.1.0 pyglet==1.5.31 gymnasium==1.2.1
fi
if [[ ",${ST_ENVS}," == *",minigrid,"* ]]; then
  python -m pip install --disable-pip-version-check -q -i "$ST_INDEX" \
    minigrid==3.1.0 gymnasium==1.3.0 pyglet==1.5.31
fi
python -m pip install --disable-pip-version-check -q -i "$ST_INDEX" jsonschema pillow httpx \
  'langgraph==1.2.24' 'langgraph-checkpoint==4.3.2' 'langgraph-checkpoint-sqlite==3.1.3' \
  'langgraph-prebuilt==1.1.3' 'langgraph-sdk==0.4.14' 'langchain-core==1.8.5'

export PYTHONUNBUFFERED=1 EGL_PLATFORM=surfaceless PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 \
  TOKENIZERS_PARALLELISM=false VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ST_CODE"

printf '[stitched] validating imports and building the pinned manifest\n'
timeout --kill-after=10s "${ST_PREFLIGHT_TIMEOUT_S:-600}" python - <<'PY'
import langgraph_agent, vlm_minigrid, vlm_miniworld_lora_ppo
from langgraph_agent import memory_benchmark
print('[stitched] arms', ','.join(memory_benchmark.ARMS))
PY
python -m langgraph_agent.memory_benchmark prepare-stitched --output "$ST_MANIFEST" \
  --trials-per-domain "$ST_TRIALS"

for env in ${ST_ENVS//,/ }; do
  for arm in structured slot_continual_replay_4; do
    rm -rf "$ST_OUT/_smoke/$env-$arm"
    printf '[stitched] scripted smoke env=%s arm=%s\n' "$env" "$arm"
    if ! timeout --kill-after=10s "${ST_PREFLIGHT_TIMEOUT_S:-600}" \
      python -m langgraph_agent.memory_benchmark run --suite "$env" --navigation stitched \
      --stitched-manifest "$ST_MANIFEST" --arm "$arm" --scripted --limit 2 --workers 8 \
      --output "$ST_OUT/_smoke/$env-$arm"; then
      find "$ST_OUT/_smoke/$env-$arm" -name result.json -path '*episodes*' -print -exec cat {} \; 2>/dev/null | head -80 || true
      printf 'FATAL: scripted smoke failed env=%s arm=%s\n' "$env" "$arm"
      exit 1
    fi
  done
done

ST_PORTS=""
for i in $(seq 0 $((ST_GPUS - 1))); do
  ST_PORTS="$ST_PORTS $((8000 + i))"
done
printf '[stitched] starting %s vllm replica(s)\n' "$ST_GPUS"
for port in $ST_PORTS; do
  i=$((port - 8000))
  CUDA_VISIBLE_DEVICES="$i" vllm serve "$ST_MODEL" \
    --served-model-name "$ST_SERVED" --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --max-model-len "$ST_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$ST_GPU_MEM" --max-num-seqs "$ST_MAX_NUM_SEQS" \
    --limit-mm-per-prompt '{"image": 16}' --enable-prefix-caching --trust-remote-code \
    --gdn-prefill-backend triton \
    > "$ST_OUT/vllm-$i.log" 2>&1 &
  ST_PIDS="$ST_PIDS $!"
  printf '[stitched] vllm pid=%s gpu=%s port=%s\n' "$!" "$i" "$port"
done

read -r -a serving_pids <<< "$ST_PIDS"
for port in $ST_PORTS; do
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
    tail -n 80 "$ST_OUT/vllm-$i.log" || true
    exit 3
  fi
done
printf '[stitched] all %s vllm replica(s) ready\n' "$ST_GPUS"

ST_OK=1
endpoints=()
for port in $ST_PORTS; do endpoints+=(--endpoint "http://127.0.0.1:$port/v1"); done
for env in ${ST_ENVS//,/ }; do
  workers="$ST_WORKERS"
  [[ "$env" == miniworld ]] && workers="$ST_MW_WORKERS"
  for arm in ${ST_ARMS//,/ }; do
    folder="$ST_OUT/$env/$arm"
    printf '[stitched] === env=%s arm=%s workers=%s ===\n' "$env" "$arm" "$workers"
    if ! python -u -m langgraph_agent.memory_benchmark run --suite "$env" --navigation stitched \
        --stitched-manifest "$ST_MANIFEST" --arm "$arm" --output "$folder" \
        --served-model "$ST_SERVED" --checkpoint "$ST_CHECKPOINT" \
        --seed "$ST_SEED" --stitch-threshold "$ST_THRESHOLD" \
        --limit "$ST_TRIALS" --workers "$workers" --per-endpoint "$ST_PER_ENDPOINT" \
        "${endpoints[@]}"; then
      printf '[stitched] env=%s arm=%s returned non-zero\n' "$env" "$arm"
      ST_OK=0
    fi
    python - "$folder" "$env" "$arm" <<'PY' || ST_OK=0
import json, sys
from pathlib import Path
folder, env, arm = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
path = folder / 'benchmark_summary.json'
if not path.exists():
    print('STITCHED_ARM_RESULT ' + json.dumps({'env': env, 'arm': arm,
                                               'error': 'missing benchmark_summary.json'}), flush=True)
    raise SystemExit(1)
s = json.loads(path.read_text())
row = {'env': env, 'arm': arm,
       'trials': s['success']['n'], 'successes': s['success']['success_rate'],
       'success_count': round(s['success']['n'] * (s['success']['success_rate'] or 0)),
       'mean_spl': s.get('mean_spl'), 'median_path_ratio': s.get('median_path_ratio'),
       'cross_episode_stitch_rate': s.get('cross_episode_stitch_rate'),
       'demonstration_success': s.get('demonstrations', {}).get('success_rate'),
       'infra_errors': s['infra_errors'], 'wall_seconds': s['throughput']['wall_seconds'],
       'end_reasons': s.get('end_reasons')}
(folder / 'arm_result.json').write_text(json.dumps(row, indent=2))
print('STITCHED_ARM_RESULT ' + json.dumps(row), flush=True)
PY
  done
done

python - "$ST_OUT" "$ST_ENVS" "$ST_ARMS" <<'PY'
import json, sys
from pathlib import Path
out, envs, arms = Path(sys.argv[1]), sys.argv[2].split(','), sys.argv[3].split(',')
rows = []
for env in (e for e in envs if e):
    for arm in (a for a in arms if a):
        f = out / env / arm / 'arm_result.json'
        rows.append(json.loads(f.read_text()) if f.exists() else {'env': env, 'arm': arm, 'error': 'missing'})
(out / 'arms_summary.json').write_text(json.dumps(rows, indent=2))
print(json.dumps(rows, indent=2))
PY

printf '[stitched] done out=%s ok=%s\n' "$ST_OUT" "$ST_OK"
exit $((1 - ST_OK))
