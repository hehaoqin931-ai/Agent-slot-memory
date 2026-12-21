#!/usr/bin/env bash
# Reuse the documented single-GPU vLLM serving settings from the v2 validation branch.
set -Eeuo pipefail

CA_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CA_CODE"
CA_ROOT="${PRIMUS_SAVE_CHECKPOINT_DIR:?Set the current job save_checkpoint}"
CA_ROOT="/${CA_ROOT#/}"
export PRIMUS_SAVE_CHECKPOINT_DIR="$CA_ROOT"
CA_STAMP="${CA_RUN_STAMP:-$(date -u +%Y%m%d-%H%M%S)-$$}"
CA_OUT="$CA_ROOT/crafter_unified_v3/$CA_STAMP"
CA_MOCK="${CA_LOCAL_MOCK:-0}"
CA_PID=""
CA_STAGE="validate_configuration"
CA_TIMEOUT="${CA_TIMEOUT_COMMAND:-timeout}"
read -r -a CA_SEEDS_LIST <<< "${CA_SEEDS:-100 101}"
read -r -a CA_ARMS_LIST <<< "${CA_ARMS:-none_auto slot_auto slot_auto_think slot_react slot_react_think mem0_auto}"
CA_STEPS="${CA_STEPS:-6}"
CA_EPISODES="${CA_EPISODES:-3}"
CA_PORT="${CA_PORT:-8000}"

mkdir -p "$CA_ROOT/crafter_unified_v3"
mkdir "$CA_OUT"
mkdir "$CA_OUT/arms"
run_job() {
trap 'rc=$?; printf "FATAL: v3 launcher stage=%s line=%s exit=%s\n" "$CA_STAGE" "$LINENO" "$rc"; exit "$rc"' ERR
trap 'if [[ -n "$CA_PID" ]]; then kill "$CA_PID" 2>/dev/null || true; wait "$CA_PID" 2>/dev/null || true; fi' EXIT

for value in "$CA_STEPS" "$CA_EPISODES" "$CA_PORT" "${CA_SEEDS_LIST[@]}"; do
  [[ "$value" =~ ^[0-9]+$ ]] || { printf 'Invalid numeric launch argument\n'; exit 2; }
done
[[ "$CA_STEPS" -ge 1 && "$CA_EPISODES" -ge 1 && "$CA_PORT" -ge 1 && "$CA_PORT" -le 65535 ]]
[[ "$CA_MOCK" == 0 || "$CA_MOCK" == 1 ]]
CA_SEEN=" "
for arm in "${CA_ARMS_LIST[@]}"; do
  if [[ "$CA_SEEN" == *" $arm "* ]]; then
    printf 'Duplicate arm %s\n' "$arm"
    exit 2
  fi
  CA_SEEN+="$arm "
  case "$arm" in
    none_auto|slot_auto|slot_auto_think|slot_react|slot_react_think|mem0_auto|incontext_rag_auto|memorybank_auto|hipporag_auto|reflexion_auto) ;;
    *) printf 'Unknown arm %s\n' "$arm"; exit 2 ;;
  esac
  [[ ! -e "$CA_OUT/arms/$arm" ]]
done
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export TOKENIZERS_PARALLELISM=false
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
CA_FLAGS=()
if [[ "$CA_MOCK" == 1 ]]; then
  CA_FLAGS=(--mock)
else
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
  export VLM_BASE_URL="http://127.0.0.1:$CA_PORT/v1" VLM_API_KEY="${VLM_API_KEY:-EMPTY}"
  # All inference assets come from the mounted checkpoint in this smoke job.
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  export VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  CA_STAGE="install_dependencies"
  # The GPU image supplies vLLM, torch and transformers. A prepared image
  # with the actor dependencies already installed skips all package downloads.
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
fi

# Exercise the actual package on the target filesystem. No OpenGL/MiniWorld
# initialization and no pre-created runner child paths.
CA_PREFLIGHT="$CA_OUT/_cpu_mock"
if [[ "$CA_MOCK" == 0 ]]; then
  CA_STAGE="cpu_mock"
  "$CA_TIMEOUT" --kill-after=10s "${CA_PREFLIGHT_TIMEOUT_S:-300}" \
    python -m crafter_agent.unified_v3 --mock --arm slot_memory --mode react \
    --seeds 100 --episodes 2 --steps 3 --workers 1 --output "$CA_PREFLIGHT"
  CA_STAGE="check_local_assets"
  export CA_PREFLIGHT_PORT="$CA_PORT"
  "$CA_TIMEOUT" --kill-after=10s "${CA_PREFLIGHT_TIMEOUT_S:-300}" python - <<'PY'
import os
import socket
from importlib.metadata import PackageNotFoundError, version
from transformers import AutoTokenizer
from crafter_agent.src.memory.embedder import build_embedder
AutoTokenizer.from_pretrained(os.environ["VLM_TOKENIZER"], local_files_only=True)
embedder = build_embedder("lexical-hash-v1")
assert embedder(["readiness probe"]).shape[-1] == embedder.width
with socket.socket() as listener:
    listener.bind(("127.0.0.1", int(os.environ["CA_PREFLIGHT_PORT"])))
print(f"CA_V3_ASSETS embedder={embedder.name} offline=True", flush=True)
try:
    xgrammar_version = version("xgrammar")
except PackageNotFoundError:
    xgrammar_version = "unavailable"
try:
    vllm_version = version("vllm")
except PackageNotFoundError:
    vllm_version = "unavailable"
print(f"CA_V3_DECODER vllm={vllm_version} xgrammar={xgrammar_version}", flush=True)
PY
  CA_EAGER=()
  if [[ "${CA_ENFORCE_EAGER:-1}" != 0 ]]; then
    CA_EAGER=(--enforce-eager)
  fi
  CA_STAGE="start_vllm"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" vllm serve "$CA_MODEL" \
    --served-model-name "$VLM_MODEL" --host 127.0.0.1 --port "$CA_PORT" \
    --dtype bfloat16 --max-model-len "${CA_MAX_MODEL_LEN:-8192}" \
    --gpu-memory-utilization "${CA_GPU_MEM:-0.70}" --max-num-seqs "${CA_MAX_NUM_SEQS:-8}" \
    --limit-mm-per-prompt '{"image": 4}' --enable-prefix-caching --trust-remote-code \
    --gdn-prefill-backend triton --reasoning-parser qwen3 \
    --reasoning-config '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}' \
    ${CA_EAGER[@]+"${CA_EAGER[@]}"} > "$CA_OUT/vllm.log" 2>&1 &
  CA_PID=$!
  CA_READY=0
  for ((i=0; i<${CA_WAIT_ITERS:-360}; i++)); do
    kill -0 "$CA_PID" 2>/dev/null || break
    if curl --noproxy '*' -fsS --max-time 5 "$VLM_BASE_URL/models" 2>/dev/null | \
      python -c 'import json, os, sys; sys.exit(not any(
          row["id"] == os.environ["VLM_MODEL"] for row in json.load(sys.stdin)["data"]))' 2>/dev/null; then
      CA_READY=1
      break
    fi
    sleep 5
  done
  if [[ "$CA_READY" != 1 ]]; then
    tail -n 80 "$CA_OUT/vllm.log"
    exit 3
  fi
  printf 'CA_V3_SERVER_READY port=%s\n' "$CA_PORT"
  CA_STAGE="request_preflight"
  if ! "$CA_TIMEOUT" --kill-after=10s "${CA_PREFLIGHT_TIMEOUT_S:-300}" \
    python -m crafter_agent.scripts.primus_v3_preflight requests --output "$CA_OUT/requests.json"; then
    printf 'CA_V3_REQUEST_PREFLIGHT_FAILED\n'
    tail -n 60 "$CA_OUT/vllm.log"
    exit 4
  fi
fi

for arm in "${CA_ARMS_LIST[@]}"; do
  case "$arm" in
    none_auto) args=(--arm none --mode auto_inject --no-thinking) ;;
    slot_auto) args=(--arm slot_memory --mode auto_inject --no-thinking) ;;
    slot_auto_think) args=(--arm slot_memory --mode auto_inject --thinking) ;;
    slot_react) args=(--arm slot_memory --mode react --no-thinking) ;;
    slot_react_think) args=(--arm slot_memory --mode react --thinking) ;;
    *) args=(--arm "${arm%_auto}" --mode auto_inject --no-thinking) ;;
  esac
  printf 'CA_V3_ARM %s\n' "$arm"
  CA_STAGE="arm_$arm"
  launch=(python -m crafter_agent.unified_v3 --smoke --embedder lexical-hash-v1 "${args[@]}" ${CA_FLAGS[@]+"${CA_FLAGS[@]}"}
          --seeds "${CA_SEEDS_LIST[@]}" --episodes "$CA_EPISODES" --steps "$CA_STEPS"
          --workers "${CA_WORKERS:-2}" --output "$CA_OUT/arms/$arm")
  rc=0
  if [[ "$CA_MOCK" == 1 ]]; then
    "${launch[@]}" || rc=$?
  else
    arm_timeout=1800
    if [[ "$arm" == *_think ]]; then
      arm_timeout=3600
    fi
    "$CA_TIMEOUT" --kill-after=10s "${CA_ARM_TIMEOUT_S:-$arm_timeout}" "${launch[@]}" || rc=$?
  fi
  printf '%s\n' "$rc" > "$CA_OUT/arms/$arm.exit"
  printf 'CA_V3_ARM_EXIT %s rc=%s\n' "$arm" "$rc"
done
CA_STAGE="validate_artifacts"
python -m crafter_agent.scripts.primus_v3_preflight artifacts \
  --root "$CA_OUT" --arms "${CA_ARMS_LIST[@]}" ${CA_FLAGS[@]+"${CA_FLAGS[@]}"}
}

run_job 2>&1 | tee -a "$CA_OUT/launch.log"
