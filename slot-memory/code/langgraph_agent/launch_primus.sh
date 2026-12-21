#!/usr/bin/env bash
# Primus entry: Java/py4j deps, serve the frozen model with vLLM, then run the
# LangGraph ScienceWorld suite through the CLI. Sampling defaults mirror the
# published text_agent 9B free_form job so records stay comparable.
set -Eeuo pipefail

SW_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
SW_SAVE="/${SW_SAVE#/}"
SW_ASSET="${SCIENCEWORLD_ASSET_ROOT:-/primus_datasets/external_data/edu/mllm/hippocampus_hehao/data/scienceworld_t5_assets}"
SW_MODEL="${SCIENCEWORLD_MODEL_PATH:-${PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR:-/primus_actor_source_checkpoint}/${PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME:-Qwen3.5-0.8B}}"
SW_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SW_PORT="${SW_PORT:-8000}"
SW_URL="http://127.0.0.1:${SW_PORT}/v1"
SW_OUT="$SW_SAVE/langgraph_agent/langgraph-$(date -u +%Y%m%d-%H%M%S)"
SW_SERVER=""

mkdir -p "$SW_OUT"
exec > >(tee -a "$SW_SAVE/langgraph_agent_bootstrap.log") 2>&1
trap 'status=$?; printf "FATAL: langgraph bootstrap failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'if [[ -n "$SW_SERVER" ]]; then kill "$SW_SERVER" 2>/dev/null || true; fi' EXIT

printf '[langgraph] assets=%s model=%s save=%s code=%s out=%s\n' "$SW_ASSET" "$SW_MODEL" "$SW_SAVE" "$SW_CODE" "$SW_OUT"
for SW_FILE in "$SW_ASSET/scienceworld/environment/scienceworld/scienceworld.jar" "$SW_ASSET/scienceworld/environment/scienceworld/tasks.json" "$SW_MODEL/config.json"; do
  if [[ ! -s "$SW_FILE" ]]; then
    printf 'FATAL: required file missing or empty: %s\n' "$SW_FILE"
    exit 2
  fi
done
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
nproc || true
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

python -m pip install --index-url https://mirrors.cloud.aliyuncs.com/pypi/simple/ py4j \
  'langgraph==1.2.24' 'langgraph-checkpoint==4.3.2' 'langgraph-checkpoint-sqlite==3.1.3' \
  'langgraph-prebuilt==1.1.3' 'langgraph-sdk==0.4.14' 'langchain-core==1.8.5'
if ! command -v java >/dev/null 2>&1; then
  for SW_JAVA in /usr/lib/jvm/*/bin/java; do
    if [[ -x "$SW_JAVA" ]]; then export PATH="$(dirname "$SW_JAVA"):$PATH"; break; fi
  done
fi
if ! command -v java >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
  for SW_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
    [[ -f "$SW_LIST" ]] && sed -i 's|mirrors\.aliyun\.com|mirrors.cloud.aliyuncs.com|g' "$SW_LIST"
  done
  apt-get update -y && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openjdk-17-jre-headless
fi
command -v java >/dev/null 2>&1 || { printf 'FATAL: java runtime unavailable\n' >&2; exit 2; }
java -version

cd "$SW_CODE"
python -c "from importlib.metadata import version; from langgraph.graph import END, START, StateGraph; print('[langgraph] langgraph', version('langgraph'), 'langchain-core', version('langchain-core'), flush=True)"
python -c "import langgraph_agent, text_agent; print('[langgraph] code', langgraph_agent.__file__, text_agent.__file__, flush=True)"
python -c "from text_agent.envs.scienceworld_env import ScienceWorldAdapter as A; e=A(asset_dir='$SW_ASSET'); print('[langgraph] scienceworld tasks', len(e.task_names()), flush=True); e.close()"

vllm serve "$SW_MODEL" \
  --served-model-name qwen3p5 --host 127.0.0.1 --port "$SW_PORT" \
  --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.6 \
  --enable-prefix-caching --trust-remote-code \
  --reasoning-parser qwen3 --gdn-prefill-backend triton \
  > "$SW_OUT/vllm.log" 2>&1 &
SW_SERVER=$!
printf '[langgraph] vllm pid=%s port=%s log=%s\n' "$SW_SERVER" "$SW_PORT" "$SW_OUT/vllm.log"

SW_READY=0
for _ in $(seq 1 360); do
  if python -c "import urllib.request; urllib.request.urlopen('$SW_URL/models', timeout=5)" 2>/dev/null; then
    SW_READY=1
    break
  fi
  if ! kill -0 "$SW_SERVER" 2>/dev/null; then
    printf 'FATAL: vllm server died before readiness\n'
    tail -n 120 "$SW_OUT/vllm.log" || true
    exit 3
  fi
  sleep 5
done
if [[ "$SW_READY" != 1 ]]; then
  printf 'FATAL: vllm server not ready after 1800s\n'
  tail -n 120 "$SW_OUT/vllm.log" || true
  exit 3
fi
printf '[langgraph] vllm ready\n'

python -u -m langgraph_agent.cli scienceworld \
  --output "$SW_OUT" --asset-dir "$SW_ASSET" --text-agent-path "$SW_CODE" \
  --base-url "$SW_URL" --served-model-name qwen3p5 \
  --prompt-version v2 --action-mode free_form --window 8 --recovery-retries 2 \
  --max-tokens 8192 --temperature 0.6 --top-p 0.95 \
  --concurrency 6 --conditions off,on \
  --split dev --variations-per-task 2 --step-limit 100 "$@"
