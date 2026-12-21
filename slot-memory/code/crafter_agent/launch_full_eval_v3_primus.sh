#!/usr/bin/env bash
# Full within-seed learning/evaluation for unified Crafter v3.
# Supports one vLLM server + one worker process per visible GPU, concurrent
# (arm, seed) tasks per worker, and multi-job sharding across separate GPUs.
set -Eeuo pipefail

CA_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CA_CODE"
CA_ROOT="${PRIMUS_SAVE_CHECKPOINT_DIR:?Set PRIMUS_SAVE_CHECKPOINT_DIR or a temporary local directory}"
CA_ROOT="/${CA_ROOT#/}"
export PRIMUS_SAVE_CHECKPOINT_DIR="$CA_ROOT"
CA_STAMP="${CA_RUN_STAMP:-$(date -u +%Y%m%d-%H%M%S)-$$}"
CA_OUT="$CA_ROOT/crafter_full_eval_v3/$CA_STAMP"
CA_MOCK="${CA_LOCAL_MOCK:-0}"
read -r -a CA_SEEDS_LIST <<< "${CA_SEEDS:-100 101 102 103 104}"
read -r -a CA_ARMS_LIST <<< "${CA_ARMS:-none incontext_rag mem0 memorybank hipporag reflexion slot_memory}"
CA_PRETRAIN="${CA_PRETRAIN_EPISODES:-100}"
CA_EVAL="${CA_EVAL_EPISODES:-5}"
CA_STEPS="${CA_STEPS:-200}"
CA_WORKERS_PER_GPU="${CA_WORKERS_PER_GPU:-4}"
CA_MODE="${CA_MODE:-auto_inject}"
CA_THINKING="${CA_THINKING:-0}"
CA_UPDATE_MEMORY_DURING_EVAL="${CA_UPDATE_MEMORY_DURING_EVAL:-0}"
CA_EMBEDDER="${CA_EMBEDDER:-}"
if [[ -z "$CA_EMBEDDER" ]]; then
  if [[ "$CA_MOCK" == 1 ]]; then CA_EMBEDDER="lexical-hash-v1"; else CA_EMBEDDER="all-MiniLM-L6-v2"; fi
fi
CA_TASK_SHARD_INDEX="${CA_TASK_SHARD_INDEX:-0}"
CA_TASK_SHARD_COUNT="${CA_TASK_SHARD_COUNT:-1}"
CA_PORT_BASE="${CA_PORT_BASE:-8000}"
CA_TIMEOUT="${CA_TIMEOUT_COMMAND:-timeout}"
CA_VLLM_PIDS=()
CA_WORKER_PIDS=()
CA_STAGE="validate_configuration"

mkdir -p "$CA_ROOT/crafter_full_eval_v3"
mkdir "$CA_OUT"

run_job() {
  cleanup() {
    local rc=$?
    for pid in "${CA_WORKER_PIDS[@]:-}"; do
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    done
    for pid in "${CA_VLLM_PIDS[@]:-}"; do
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    done
    if [[ "$rc" != 0 ]]; then
      printf 'FATAL: full-eval launcher stage=%s line=%s exit=%s\n' "$CA_STAGE" "$LINENO" "$rc"
    fi
    exit "$rc"
  }
  trap cleanup EXIT

  for value in "$CA_PRETRAIN" "$CA_EVAL" "$CA_STEPS" "$CA_WORKERS_PER_GPU" \
               "$CA_TASK_SHARD_INDEX" "$CA_TASK_SHARD_COUNT" "$CA_PORT_BASE" \
               "${CA_SEEDS_LIST[@]}"; do
    [[ "$value" =~ ^[0-9]+$ ]] || { printf 'Invalid numeric launch argument: %s\n' "$value"; exit 2; }
  done
  [[ "$CA_MOCK" == 0 || "$CA_MOCK" == 1 ]]
  [[ "$CA_THINKING" == 0 || "$CA_THINKING" == 1 ]]
  [[ "$CA_UPDATE_MEMORY_DURING_EVAL" == 0 || "$CA_UPDATE_MEMORY_DURING_EVAL" == 1 ]]
  [[ "$CA_PRETRAIN" -ge 1 && "$CA_EVAL" -ge 1 && "$CA_STEPS" -ge 1 ]]
  [[ "$CA_WORKERS_PER_GPU" -ge 1 && "$CA_TASK_SHARD_COUNT" -ge 1 ]]
  [[ "$CA_TASK_SHARD_INDEX" -lt "$CA_TASK_SHARD_COUNT" ]]
  [[ "$CA_PORT_BASE" -ge 1 && "$CA_PORT_BASE" -le 65535 ]]
  [[ "$CA_MODE" == "auto_inject" || "$CA_MODE" == "react" ]]
  [[ "$CA_EMBEDDER" == "all-MiniLM-L6-v2" || "$CA_EMBEDDER" == "lexical-hash-v1" ]]

  CA_SEEN=" "
  for seed in "${CA_SEEDS_LIST[@]}"; do
    [[ "$CA_SEEN" == *" seed:$seed "* ]] && { printf 'Duplicate seed %s\n' "$seed"; exit 2; }
    CA_SEEN+="seed:$seed "
  done
  CA_SEEN=" "
  for arm in "${CA_ARMS_LIST[@]}"; do
    [[ "$CA_SEEN" == *" arm:$arm "* ]] && { printf 'Duplicate arm %s\n' "$arm"; exit 2; }
    CA_SEEN+="arm:$arm "
    case "$arm" in
      none|incontext_rag|mem0|memorybank|hipporag|reflexion|slot_memory) ;;
      *) printf 'Unknown arm %s\n' "$arm"; exit 2 ;;
    esac
  done

  if [[ -n "${CA_GPU_IDS:-}" ]]; then
    read -r -a CA_GPUS <<< "$CA_GPU_IDS"
  elif [[ -n "${CA_NUM_GPUS:-}" ]]; then
    CA_GPUS=()
    for ((i=0; i<CA_NUM_GPUS; i++)); do CA_GPUS+=("$i"); done
  elif [[ "$CA_MOCK" == 1 ]]; then
    CA_GPUS=(0)
  else
    CA_GPU_COUNT="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
    [[ "$CA_GPU_COUNT" =~ ^[0-9]+$ && "$CA_GPU_COUNT" -ge 1 ]] || {
      printf 'Could not detect GPUs; set CA_GPU_IDS or CA_NUM_GPUS\n'; exit 2;
    }
    CA_GPUS=()
    for ((i=0; i<CA_GPU_COUNT; i++)); do CA_GPUS+=("$i"); done
  fi
  [[ "${#CA_GPUS[@]}" -ge 1 ]] || { printf 'At least one GPU id is required\n'; exit 2; }
  CA_GPUS_SEEN=" "
  for gpu in "${CA_GPUS[@]}"; do
    [[ "$gpu" =~ ^[0-9]+$ ]] || { printf 'Invalid GPU id %s\n' "$gpu"; exit 2; }
    [[ "$CA_GPUS_SEEN" == *" gpu:$gpu "* ]] && { printf 'Duplicate GPU id %s\n' "$gpu"; exit 2; }
    CA_GPUS_SEEN+="gpu:$gpu "
  done
  CA_LAST_PORT=$((CA_PORT_BASE + ${#CA_GPUS[@]} - 1))
  [[ "$CA_LAST_PORT" -le 65535 ]] || { printf 'Port range exceeds 65535\n'; exit 2; }

  export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
  export TOKENIZERS_PARALLELISM=false
  export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
  printf 'CA_FULL_EVAL_PLAN out=%s mock=%s gpus=%s tasks_shard=%s/%s pretrain=%s eval=%s steps=%s workers_per_gpu=%s embedder=%s mode=%s thinking=%s\n' \
    "$CA_OUT" "$CA_MOCK" "${CA_GPUS[*]}" "$CA_TASK_SHARD_INDEX" "$CA_TASK_SHARD_COUNT" \
    "$CA_PRETRAIN" "$CA_EVAL" "$CA_STEPS" "$CA_WORKERS_PER_GPU" "$CA_EMBEDDER" \
    "$CA_MODE" "$CA_THINKING"

  if [[ "$CA_MOCK" == 0 ]]; then
    CA_STAGE="resolve_model"
    command -v "$CA_TIMEOUT" >/dev/null
    command -v vllm >/dev/null
    nvidia-smi -L
    CA_MODEL="${CA_MODEL_PATH:-$(python - <<'PY'
import os
from pathlib import Path
keys = ("PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR", "PRIMUS_SOURCE_CHECKPOINT_DIR")
paths = [Path(os.environ[key]) for key in keys if os.environ.get(key)]
paths.append(Path("/primus_actor_source_checkpoint/Qwen3.5-9B"))
iteration = os.environ.get("PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME") or os.environ.get(
    "PRIMUS_SOURCE_CHECKPOINT_ITERATION_DIRNAME")
for path in paths:
    candidates = ([path / iteration] if iteration else []) + [path]
    for candidate in candidates:
        if (candidate / "config.json").is_file():
            print(candidate)
            raise SystemExit
    if path.is_dir():
        valid = [item for item in path.iterdir() if (item / "config.json").is_file()]
        if len(valid) == 1:
            print(valid[0])
            raise SystemExit
raise SystemExit("Could not resolve a unique HF actor model. Specify CA_MODEL_PATH.")
PY
)}"
    test -s "$CA_MODEL/config.json"
    export VLM_TOKENIZER="$CA_MODEL" VLM_MODEL="${CA_SERVED_MODEL_NAME:-qwen3p5-vl-multimodal-geometry_xml_sft_9b}"
    export VLM_BASE_URL="http://127.0.0.1:${CA_PORT_BASE}/v1" VLM_API_KEY="${VLM_API_KEY:-EMPTY}"
    HF_HUB_OFFLINE="${CA_HF_HUB_OFFLINE:-1}"
    export HF_HUB_OFFLINE TRANSFORMERS_OFFLINE="${CA_TRANSFORMERS_OFFLINE:-$HF_HUB_OFFLINE}"
    export HF_ENDPOINT="${CA_HF_ENDPOINT:-https://hf-mirror.com}" HF_HOME="${CA_HF_HOME:-/tmp/hf_cache}"
    export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-60}" HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-10}"
    export VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    CA_STAGE="install_dependencies"
    if [[ "${CA_INSTALL_DEPS:-1}" == 1 ]] && ! python -c '
from importlib.metadata import version
import crafter, httpx, networkx, numpy, PIL, pydantic, scipy, yaml
assert version("crafter") == "1.8.3" and pydantic.__version__.startswith("2.")
'; then
      CA_INDEX="${CA_PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
      if [[ -z "${CA_PIP_INDEX_URL:-}" ]] && curl -fsI --max-time 8 https://mirrors.cloud.aliyuncs.com/pypi/simple/ >/dev/null 2>&1; then
        CA_INDEX=https://mirrors.cloud.aliyuncs.com/pypi/simple/
      fi
      "$CA_TIMEOUT" --kill-after=10s "${CA_INSTALL_TIMEOUT_S:-300}" \
        python -m pip install --disable-pip-version-check -q --timeout 15 --retries 2 -i "$CA_INDEX" \
        'crafter==1.8.3' 'httpx>=0.27' 'networkx>=3.2' 'numpy>=1.26' 'Pillow>=10' \
        'pydantic>=2.7,<3' 'PyYAML>=6' 'scipy>=1.12'
    fi
    if [[ "$CA_EMBEDDER" == "all-MiniLM-L6-v2" ]] && ! python -c 'import sentence_transformers' 2>/dev/null; then
      CA_INDEX="${CA_PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
      if [[ -z "${CA_PIP_INDEX_URL:-}" ]] && curl -fsI --max-time 8 https://mirrors.cloud.aliyuncs.com/pypi/simple/ >/dev/null 2>&1; then
        CA_INDEX=https://mirrors.cloud.aliyuncs.com/pypi/simple/
      fi
      "$CA_TIMEOUT" --kill-after=10s "${CA_INSTALL_TIMEOUT_S:-600}" \
        python -m pip install --disable-pip-version-check -q --timeout 15 --retries 2 -i "$CA_INDEX" \
        'sentence-transformers>=3' || true
    fi
  fi

  # CPU mock check always uses the offline embedder so it exercises the new
  # phased runner without waiting for MiniLM.
  CA_PREFLIGHT="$CA_OUT/_cpu_mock"
  CA_STAGE="cpu_mock"
  "$CA_TIMEOUT" --kill-after=10s "${CA_PREFLIGHT_TIMEOUT_S:-300}" \
    python -m crafter_agent.full_eval_v3 worker --mock --smoke \
    --arms slot_memory none --seeds 100 --pretrain-episodes 2 --eval-episodes 1 --steps 2 \
    --workers 1 --embedder lexical-hash-v1 --no-thinking --no-update-memory-during-eval \
    --output "$CA_PREFLIGHT"

  if [[ "$CA_MOCK" == 0 ]]; then
    CA_STAGE="check_local_assets"
    export CA_PREFLIGHT_PORT="$CA_PORT_BASE" CA_PREFLIGHT_EMBEDDER="$CA_EMBEDDER"
    "$CA_TIMEOUT" --kill-after=10s "${CA_PREFLIGHT_TIMEOUT_S:-300}" python - <<'PY'
import os
import socket
from importlib.metadata import PackageNotFoundError, version
from transformers import AutoTokenizer
from crafter_agent.src.memory.embedder import build_embedder
AutoTokenizer.from_pretrained(os.environ["VLM_TOKENIZER"], local_files_only=True)
embedder_name = os.environ["CA_PREFLIGHT_EMBEDDER"]
try:
    embedder = build_embedder(embedder_name)
except Exception as error:
    if embedder_name == "all-MiniLM-L6-v2":
        raise SystemExit(
            "CA_FULL_EVAL_EMBEDDER_UNAVAILABLE all-MiniLM-L6-v2 could not be loaded. "
            "Pre-cache MiniLM and keep CA_HF_HUB_OFFLINE=1, or set CA_HF_HUB_OFFLINE=0 "
            "when the job has network access; use CA_EMBEDDER=lexical-hash-v1 only for "
            f"infrastructure smoke. cause={type(error).__name__}: {error}"
        )
    raise
assert embedder(["readiness probe"]).shape[-1] == embedder.width
with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", int(os.environ["CA_PREFLIGHT_PORT"])))
print(f"CA_FULL_EVAL_ASSETS embedder={os.environ['CA_PREFLIGHT_EMBEDDER']} offline={os.environ.get('HF_HUB_OFFLINE')}", flush=True)
try:
    xgrammar_version = version("xgrammar")
except PackageNotFoundError:
    xgrammar_version = "unavailable"
try:
    vllm_version = version("vllm")
except PackageNotFoundError:
    vllm_version = "unavailable"
print(f"CA_FULL_EVAL_DECODER vllm={vllm_version} xgrammar={xgrammar_version}", flush=True)
PY
    if [[ "${CA_PREFLIGHT_ONLY:-0}" == 1 ]]; then
      printf 'CA_FULL_EVAL_PREFLIGHT_ONLY_OK embedder=%s\n' "$CA_EMBEDDER"
      return 0
    fi
    CA_EAGER=()
    if [[ "${CA_ENFORCE_EAGER:-1}" != 0 ]]; then
      CA_EAGER=(--enforce-eager)
    fi
    CA_STAGE="start_vllm"
    for ((idx=0; idx<${#CA_GPUS[@]}; idx++)); do
      gpu="${CA_GPUS[$idx]}"
      port=$((CA_PORT_BASE + idx))
      log="$CA_OUT/vllm_gpu${idx}.log"
      CA_PORT_BASE_ENV="$port" python - <<'PY'
import os, socket
with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        listener.bind(("127.0.0.1", int(os.environ["CA_PORT_BASE_ENV"])))
    except OSError as error:
        raise SystemExit(f"Port {os.environ['CA_PORT_BASE_ENV']} is unavailable: {error}")
PY
      CUDA_VISIBLE_DEVICES="$gpu" vllm serve "$CA_MODEL" \
        --served-model-name "$VLM_MODEL" --host 127.0.0.1 --port "$port" \
        --dtype bfloat16 --max-model-len "${CA_MAX_MODEL_LEN:-8192}" \
        --gpu-memory-utilization "${CA_GPU_MEM:-0.70}" --max-num-seqs "${CA_MAX_NUM_SEQS:-8}" \
        --limit-mm-per-prompt '{"image": 4}' --enable-prefix-caching --trust-remote-code \
        --gdn-prefill-backend triton --reasoning-parser qwen3 \
        --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}' \
        ${CA_EAGER[@]+"${CA_EAGER[@]}"} > "$log" 2>&1 &
      CA_VLLM_PIDS+=("$!")
    done

    CA_STAGE="wait_vllm"
    for ((idx=0; idx<${#CA_GPUS[@]}; idx++)); do
      pid="${CA_VLLM_PIDS[$idx]}"
      port=$((CA_PORT_BASE + idx))
      url="http://127.0.0.1:$port/v1"
      log="$CA_OUT/vllm_gpu${idx}.log"
      ready=0
      for ((attempt=0; attempt<${CA_WAIT_ITERS:-360}; attempt++)); do
        kill -0 "$pid" 2>/dev/null || break
        if curl --noproxy '*' -fsS --max-time 5 "$url/models" 2>/dev/null | \
          CA_CHECK_MODEL="$VLM_MODEL" python -c 'import json, os, sys; sys.exit(not any(
              row["id"] == os.environ["CA_CHECK_MODEL"] for row in json.load(sys.stdin)["data"]))' 2>/dev/null; then
          ready=1
          break
        fi
        sleep 5
      done
      if [[ "$ready" != 1 ]]; then
        printf 'CA_FULL_EVAL_SERVER_FAILED gpu_index=%s port=%s\n' "$idx" "$port"
        tail -n 80 "$log"
        exit 3
      fi
      printf 'CA_FULL_EVAL_SERVER_READY gpu_index=%s gpu=%s port=%s\n' "$idx" "${CA_GPUS[$idx]}" "$port"
    done

    CA_STAGE="request_preflight"
    if [[ "${CA_RUN_REQUEST_PREFLIGHT:-1}" == 1 ]]; then
      if ! "$CA_TIMEOUT" --kill-after=10s "${CA_PREFLIGHT_TIMEOUT_S:-300}" \
        python -m crafter_agent.scripts.primus_v3_preflight requests --output "$CA_OUT/requests.json"; then
        printf 'CA_FULL_EVAL_REQUEST_PREFLIGHT_FAILED\n'
        tail -n 60 "$CA_OUT/vllm_gpu0.log"
        exit 4
      fi
    fi
  fi

  CA_STAGE="start_workers"
  for ((idx=0; idx<${#CA_GPUS[@]}; idx++)); do
    port=$((CA_PORT_BASE + idx))
    worker_args=(python -m crafter_agent.full_eval_v3 worker
      --seeds "${CA_SEEDS_LIST[@]}" --arms "${CA_ARMS_LIST[@]}"
      --pretrain-episodes "$CA_PRETRAIN" --eval-episodes "$CA_EVAL" --steps "$CA_STEPS"
      --workers "$CA_WORKERS_PER_GPU" --embedder "$CA_EMBEDDER" --mode "$CA_MODE"
      --task-shard-index "$CA_TASK_SHARD_INDEX" --task-shard-count "$CA_TASK_SHARD_COUNT"
      --local-shard-index "$idx" --local-shard-count "${#CA_GPUS[@]}"
      --output "$CA_OUT")
    if [[ "$CA_THINKING" == 1 ]]; then worker_args+=(--thinking); else worker_args+=(--no-thinking); fi
    if [[ "$CA_UPDATE_MEMORY_DURING_EVAL" == 1 ]]; then
      worker_args+=(--update-memory-during-eval)
    else
      worker_args+=(--no-update-memory-during-eval)
    fi
    if [[ "$CA_MOCK" == 1 || "${CA_SMOKE:-0}" == 1 ]]; then worker_args+=(--smoke); fi
    if [[ "${CA_TASK_TIMEOUT_S:-0}" != 0 ]]; then
      worker_args+=(--task-timeout-s "${CA_TASK_TIMEOUT_S}")
    fi
    if [[ "$CA_MOCK" == 1 ]]; then
      worker_args+=(--mock)
    else
      worker_args+=(--base-url "http://127.0.0.1:$port/v1"
                    --summary-base-url "${SUMMARY_VLM_BASE_URL:-http://127.0.0.1:$port/v1}")
    fi
    # Worker processes only run CPU memory updates; keep them off the serving GPUs.
    CUDA_VISIBLE_DEVICES="" "${worker_args[@]}" \
      > >(tee "$CA_OUT/worker_gpu${idx}.log") 2>&1 &
    CA_WORKER_PIDS+=("$!")
  done

  CA_STAGE="wait_workers"
  CA_FAILED=0
  for ((idx=0; idx<${#CA_GPUS[@]}; idx++)); do
    pid="${CA_WORKER_PIDS[$idx]}"
    rc=0
    if wait "$pid"; then rc=0; else rc=$?; fi
    printf '%s\n' "$rc" > "$CA_OUT/worker_gpu${idx}.exit"
    printf 'CA_FULL_EVAL_WORKER_EXIT gpu_index=%s gpu=%s rc=%s\n' "$idx" "${CA_GPUS[$idx]}" "$rc"
    if [[ "$rc" != 0 ]]; then CA_FAILED=1; fi
  done
  CA_WORKER_PIDS=()

  CA_STAGE="aggregate"
  aggregate_args=(--inputs "$CA_OUT" --output "$CA_OUT/aggregate")
  if [[ "$CA_TASK_SHARD_COUNT" == 1 ]]; then
    aggregate_args+=(--seeds "${CA_SEEDS_LIST[@]}" --arms "${CA_ARMS_LIST[@]}")
  fi
  python -m crafter_agent.full_eval_v3 aggregate "${aggregate_args[@]}"
  printf 'CA_FULL_EVAL_AGGREGATE out=%s\n' "$CA_OUT/aggregate"
  python - "$CA_OUT/aggregate" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
summary = json.loads((root / "full_eval_summary.json").read_text(encoding="utf-8"))
base = {key: summary[key] for key in ("expected", "missing_tasks", "available_tasks")}
print("CA_FULL_EVAL_SUMMARY " + json.dumps(base, ensure_ascii=False, separators=(",", ":")), flush=True)
for arm, entry in summary["by_arm"].items():
    curve = entry.get("pretrain_learning_curve", {})
    detail = {key: value for key, value in entry.items() if key != "pretrain_learning_curve"}
    print(f"CA_FULL_EVAL_ARM arm={arm} " + json.dumps(detail, ensure_ascii=False, separators=(",", ":")), flush=True)
    print(f"CA_FULL_EVAL_CURVE arm={arm} " + json.dumps(curve, ensure_ascii=False, separators=(",", ":")), flush=True)
PY
  if [[ "$CA_FAILED" != 0 ]]; then
    printf 'CA_FULL_EVAL_FAILED some worker tasks failed; inspect errors/ and worker logs\n'
    exit 5
  fi
}

run_job 2>&1 | tee -a "$CA_OUT/launch.log"
