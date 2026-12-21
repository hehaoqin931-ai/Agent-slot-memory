#!/usr/bin/env bash
# Primus entry for the full Crafter VLM memory benchmark.
# Serves one frozen VLM with vLLM on CVM_GPU_COUNT local GPUs and runs the
# 9 memory groups in parallel (each group is sequential across episodes).
set -Eeuo pipefail

CVM_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
CVM_SAVE="/${CVM_SAVE#/}"
CVM_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CVM_MODEL_TAG="${CVM_MODEL_TAG:-qwen35-9b}"
CVM_MODEL_PATH="${CVM_MODEL_PATH:-}"
if [[ -z "$CVM_MODEL_PATH" ]]; then
  CVM_MODEL_PATH="$(python - <<'PY'
import os
from pathlib import Path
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
raise SystemExit('neither CVM_MODEL_PATH nor PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR is set')
PY
)"
fi
CVM_SERVED_MODEL_NAME="${CVM_SERVED_MODEL_NAME:-qwen3p5-vl-multimodal-geometry_xml_sft_9b}"
CVM_CHECKPOINT="${CVM_CHECKPOINT:-ea2bd8b1e741402c9c5c4f39f367c385}"
CVM_RUN_STAMP="${CVM_RUN_STAMP:-$(date -u +%Y%m%d-%H%M%S)}"
CVM_EXPERIMENT="${CVM_EXPERIMENT:-crafter_vlm_memory}"
CVM_OUT="$CVM_SAVE/$CVM_EXPERIMENT/$CVM_MODEL_TAG-$CVM_RUN_STAMP"
CVM_GPU_COUNT="${CVM_GPU_COUNT:-1}"
CVM_TP_SIZE="${CVM_TP_SIZE:-1}"
CVM_GPU_MEM="${CVM_GPU_MEM:-0.9}"
CVM_MAX_MODEL_LEN="${CVM_MAX_MODEL_LEN:-8192}"
CVM_MAX_NUM_SEQS="${CVM_MAX_NUM_SEQS:-16}"
CVM_ENFORCE_EAGER="${CVM_ENFORCE_EAGER:-1}"
CVM_VLLM_WAIT_ITERS="${CVM_VLLM_WAIT_ITERS:-180}"
CVM_VLLM_LOG_TAIL="${CVM_VLLM_LOG_TAIL:-300}"
CVM_SMOKE_MAX_PARSE_ERRORS="${CVM_SMOKE_MAX_PARSE_ERRORS:-1}"
CVM_SEED_START="${CVM_SEED_START:-100}"
CVM_SEED_COUNT="${CVM_SEED_COUNT:-100}"
CVM_EPISODE_WORKERS="${CVM_EPISODE_WORKERS:-4}"
CVM_MAX_STEPS="${CVM_MAX_STEPS:-200}"
CVM_TEMPERATURE="${CVM_TEMPERATURE:-0.2}"
CVM_MAX_TOKENS="${CVM_MAX_TOKENS:-160}"
CVM_TIMEOUT_S="${CVM_TIMEOUT_S:-240}"
CVM_GROUPS="${CVM_GROUPS:-}"
CVM_GROUPS_ARG=()
if [[ -n "$CVM_GROUPS" ]]; then
  CVM_GROUPS_ARG=(--groups "$CVM_GROUPS")
fi
CVM_EAGER_ARG=()
if [[ "$CVM_ENFORCE_EAGER" != "0" ]]; then
  CVM_EAGER_ARG=(--enforce-eager)
fi

if (( CVM_SEED_COUNT < 1 || CVM_MAX_STEPS < 1 || CVM_GPU_COUNT < 1 || CVM_TP_SIZE < 1 )); then
  printf 'FATAL: seed_count, max_steps, gpu_count and tp_size must be positive\n'
  exit 2
fi
if (( CVM_GPU_COUNT % CVM_TP_SIZE != 0 )); then
  printf 'FATAL: gpu_count=%s must be divisible by tp_size=%s\n' "$CVM_GPU_COUNT" "$CVM_TP_SIZE"
  exit 2
fi
CVM_REPLICA_COUNT=$((CVM_GPU_COUNT / CVM_TP_SIZE))
CVM_VLLM_PIDS=()
CVM_BASE_URLS=()
CVM_BASE_URL_CSV=""

mkdir -p "$CVM_OUT"
exec > >(tee -a "$CVM_OUT/launch.log") 2>&1
trap 'status=$?; for pid in ${CVM_VLLM_PIDS[@]+"${CVM_VLLM_PIDS[@]}"}; do kill "$pid" 2>/dev/null || true; done; printf "FATAL: crafter memory launcher failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'for pid in ${CVM_VLLM_PIDS[@]+"${CVM_VLLM_PIDS[@]}"}; do kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; done' EXIT

printf '[cvm] model_tag=%s model=%s served=%s checkpoint=%s seeds=%s..%s count=%s max_steps=%s gpus=%s tp=%s replicas=%s episode_workers=%s out=%s code=%s\n' \
  "$CVM_MODEL_TAG" "$CVM_MODEL_PATH" "$CVM_SERVED_MODEL_NAME" "$CVM_CHECKPOINT" \
  "$CVM_SEED_START" "$((CVM_SEED_START + CVM_SEED_COUNT - 1))" "$CVM_SEED_COUNT" \
  "$CVM_MAX_STEPS" "$CVM_GPU_COUNT" "$CVM_TP_SIZE" "$CVM_REPLICA_COUNT" "$CVM_EPISODE_WORKERS" "$CVM_OUT" "$CVM_CODE"
test -s "$CVM_MODEL_PATH/config.json" || { printf 'FATAL: model config missing: %s\n' "$CVM_MODEL_PATH"; exit 2; }
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

for CVM_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [[ -f "$CVM_LIST" ]] && sed -i 's|mirrors\.cloud\.aliyuncs\.com|mirrors.aliyun.com|g' "$CVM_LIST"
done
CVM_INDEX="https://mirrors.aliyun.com/pypi/simple/"
if curl -fsI --max-time 8 https://mirrors.cloud.aliyuncs.com/pypi/simple/ >/dev/null 2>&1; then
  CVM_INDEX="https://mirrors.cloud.aliyuncs.com/pypi/simple/"
fi
printf '[cvm] pip index=%s\n' "$CVM_INDEX"
python -m pip install --disable-pip-version-check -q -i "$CVM_INDEX" \
  'crafter==1.8.3' 'pydantic>=2.0' 'PyYAML>=6.0' 'networkx>=3.0' 'pillow>=10.0' jsonschema

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 EGL_PLATFORM=surfaceless \
  PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
  VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$CVM_CODE"

printf '[cvm] validating imports\n'
timeout --kill-after=10s "${CVM_PREFLIGHT_TIMEOUT_S:-420}" \
  python -c "import crafter, pydantic, yaml, networkx, PIL, numpy; from crafter_vlm_memory.vlm.client import OpenAICompatibleClient; print('[cvm] imports ok', crafter.__file__)"

printf '[cvm] running real-crafter + mock-VLM pipeline preflight\n'
rm -rf "$CVM_OUT/_smoke_mock"
if ! timeout --kill-after=10s "${CVM_PREFLIGHT_TIMEOUT_S:-420}" \
  python -u -m crafter_vlm_memory.scripts.run_experiment \
  --group M2_mem0 --output-dir "$CVM_OUT/_smoke_mock" \
  --seeds 100 --episodes 1 --max-steps 4 --mock \
  --embedder-backend hashing --no-progress --run-name smoke_mock; then
  printf 'FATAL: mock pipeline preflight failed\n'
  exit 1
fi
test -s "$CVM_OUT/_smoke_mock/results.json" || { printf 'FATAL: mock preflight results missing\n'; exit 1; }

for ((CVM_REP=0; CVM_REP<CVM_REPLICA_COUNT; CVM_REP++)); do
  CVM_PORT=$((8000 + CVM_REP))
  CVM_GPU_START=$((CVM_REP * CVM_TP_SIZE))
  CVM_GPU_END=$((CVM_GPU_START + CVM_TP_SIZE - 1))
  CVM_GPU_LIST="$(seq -s, "$CVM_GPU_START" "$CVM_GPU_END")"
  printf '[cvm] starting vllm replica=%s tp=%s gpus=%s port=%s max_num_seqs=%s max_model_len=%s mem=%s eager=%s\n' \
    "$CVM_REP" "$CVM_TP_SIZE" "$CVM_GPU_LIST" "$CVM_PORT" "$CVM_MAX_NUM_SEQS" "$CVM_MAX_MODEL_LEN" "$CVM_GPU_MEM" "$CVM_ENFORCE_EAGER"
  CUDA_VISIBLE_DEVICES="$CVM_GPU_LIST" vllm serve "$CVM_MODEL_PATH" \
    --tensor-parallel-size "$CVM_TP_SIZE" \
    --served-model-name "$CVM_SERVED_MODEL_NAME" --host 127.0.0.1 --port "$CVM_PORT" \
    --dtype bfloat16 --max-model-len "$CVM_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$CVM_GPU_MEM" --max-num-seqs "$CVM_MAX_NUM_SEQS" \
    --limit-mm-per-prompt '{"image": 4}' --enable-prefix-caching --trust-remote-code \
    --gdn-prefill-backend triton \
    ${CVM_EAGER_ARG[@]+"${CVM_EAGER_ARG[@]}"} \
    > "$CVM_OUT/vllm-$CVM_REP.log" 2>&1 &
  CVM_VLLM_PIDS+=($!)
  CVM_BASE_URLS+=("http://127.0.0.1:$CVM_PORT/v1")
  printf '[cvm] vllm replica=%s pid=%s port=%s\n' "$CVM_REP" "$!" "$CVM_PORT"
done
CVM_BASE_URL_CSV="$(IFS=,; echo "${CVM_BASE_URLS[*]}")"

CVM_READY=0
for _ in $(seq 1 "$CVM_VLLM_WAIT_ITERS"); do
  CVM_ALIVE=1
  CVM_READY_N=0
  for ((CVM_REP=0; CVM_REP<CVM_REPLICA_COUNT; CVM_REP++)); do
    CVM_PID="${CVM_VLLM_PIDS[$CVM_REP]}"
    if ! kill -0 "$CVM_PID" 2>/dev/null; then
      printf '[cvm] vllm replica=%s pid=%s exited\n' "$CVM_REP" "$CVM_PID"
      CVM_ALIVE=0
      break
    fi
    CVM_PORT=$((8000 + CVM_REP))
    if curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$CVM_PORT/v1/models" >/dev/null 2>&1; then
      CVM_READY_N=$((CVM_READY_N + 1))
    fi
  done
  if [[ "$CVM_ALIVE" != 1 ]]; then
    break
  fi
  if (( CVM_READY_N == CVM_REPLICA_COUNT )); then
    CVM_READY=1
    break
  fi
  sleep 5
done
if [[ "$CVM_READY" != 1 ]]; then
  printf 'FATAL: vllm exited or failed readiness\n'
  for ((CVM_REP=0; CVM_REP<CVM_REPLICA_COUNT; CVM_REP++)); do
    printf '[cvm] tail vllm-%s.log\n' "$CVM_REP"
    tail -n "$CVM_VLLM_LOG_TAIL" "$CVM_OUT/vllm-$CVM_REP.log" || true
  done
  exit 3
fi
printf '[cvm] vllm ready replicas=%s base_urls=%s\n' "$CVM_REPLICA_COUNT" "$CVM_BASE_URL_CSV"

printf '[cvm] running real VLM smoke (1 episode x 3 steps)\n'
rm -rf "$CVM_OUT/_smoke_vlm"
if ! timeout --kill-after=10s "${CVM_SMOKE_TIMEOUT_S:-900}" \
  python -u -m crafter_vlm_memory.scripts.run_experiment \
  --group B0_no_memory --output-dir "$CVM_OUT/_smoke_vlm" \
  --base-url "${CVM_BASE_URLS[0]}" --model "$CVM_SERVED_MODEL_NAME" \
  --seeds 100 --episodes 1 --max-steps 3 --temperature 0.0 --max-tokens "$CVM_MAX_TOKENS" \
  --timeout-s "$CVM_TIMEOUT_S" --embedder-backend hashing --no-progress --run-name smoke_vlm; then
  printf 'FATAL: real VLM smoke failed\n'
  exit 4
fi
python - "$CVM_OUT/_smoke_vlm/results.json" "$CVM_OUT/_smoke_vlm/episodes/episode_0.jsonl" "$CVM_SMOKE_MAX_PARSE_ERRORS" <<'PY'
import json, sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text())
max_parse_errors = int(sys.argv[3])
steps = []
ep_path = Path(sys.argv[2])
if ep_path.exists():
    for line in ep_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        decision = record.get('decision') or {}
        steps.append({
            'step': record.get('step_id'),
            'action': decision.get('action_name'),
            'parse_error': decision.get('parse_error'),
            'completion_tokens': decision.get('completion_tokens'),
            'latency_ms': round(float(decision.get('latency_ms') or 0.0), 1),
            'raw': str(decision.get('raw_response') or '')[:240],
        })
summary = {
    'episodes': r.get('episodes'),
    'mean_steps': r.get('mean_steps'),
    'parse_errors_total': r.get('parse_errors_total'),
    'total_requests': r.get('total_requests'),
    'avg_decision_latency_ms': r.get('avg_decision_latency_ms'),
    'total_prompt_tokens': r.get('total_prompt_tokens'),
    'total_completion_tokens': r.get('total_completion_tokens'),
}
print('CVM_SMOKE ' + json.dumps(summary, ensure_ascii=False), flush=True)
print('CVM_SMOKE_STEPS ' + json.dumps(steps, ensure_ascii=False), flush=True)
parse_errors = int(r.get('parse_errors_total') or 0)
if (r.get('episodes') != 1 or int(r.get('total_requests') or 0) < 1
        or parse_errors > max_parse_errors):
    raise SystemExit(
        f'FATAL: real VLM smoke failed: episodes/parse_errors mismatch '
        f'(parse_errors={parse_errors}, limit={max_parse_errors})'
    )
if parse_errors:
    print(f'[cvm] WARNING: smoke allowed {parse_errors} parse error(s)', flush=True)
PY

printf '[cvm] launching full 9-group evaluation\n'
CVM_RC=0
if ! python -u -m crafter_vlm_memory.scripts.run_full_eval \
  --config crafter_vlm_memory/configs/base.yaml \
  --output-dir "$CVM_OUT" \
  --base-url "$CVM_BASE_URL_CSV" \
  --model "$CVM_SERVED_MODEL_NAME" \
  --model-tag "$CVM_MODEL_TAG" \
  --seed-start "$CVM_SEED_START" --seed-count "$CVM_SEED_COUNT" \
  --episodes "$CVM_SEED_COUNT" --max-steps "$CVM_MAX_STEPS" \
  --temperature "$CVM_TEMPERATURE" --max-tokens "$CVM_MAX_TOKENS" \
  --timeout-s "$CVM_TIMEOUT_S" --embedder-backend hashing \
  --episode-workers "$CVM_EPISODE_WORKERS" \
  ${CVM_GROUPS_ARG[@]+"${CVM_GROUPS_ARG[@]}"}; then
  CVM_RC=1
fi

printf '[cvm] done out=%s rc=%s checkpoint=%s\n' "$CVM_OUT" "$CVM_RC" "$CVM_CHECKPOINT"
exit "$CVM_RC"
