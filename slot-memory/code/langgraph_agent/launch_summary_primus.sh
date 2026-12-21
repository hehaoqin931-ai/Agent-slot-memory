#!/usr/bin/env bash
# Primus entry for the summary-only experiment. No actor model and no
# environment rollouts from a policy: real traces are collected once with a
# scripted policy, then one served checkpoint writes structured memory for every
# trace. Model scale is selected through the job's actor-checkpoint mount.
set -Eeuo pipefail

SUM_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
SUM_SAVE="/${SUM_SAVE#/}"
SUM_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SUM_ASSET="${SCIENCEWORLD_ASSET_ROOT:-/primus_datasets/external_data/edu/mllm/hippocampus_hehao/data/scienceworld_t5_assets}"
SUM_MODEL="${SUMMARY_MODEL_PATH:-${PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR:-/primus_actor_source_checkpoint}/${PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME:-Qwen3.5-0.8B}}"
SUM_TAG="${SUMMARY_MODEL_TAG:-$(basename "$SUM_MODEL")}"
SUM_DATA="${SUMMARY_DATA_ROOT:-$SUM_SAVE/langgraph_summary_data}"
SUM_DOMAINS="${SUMMARY_DOMAINS:-scienceworld,minigrid}"
SUM_VIEW="${SUMMARY_VIEW:-assisted}"
SUM_PORT="${SUMMARY_PORT:-8000}"
SUM_URL="http://127.0.0.1:${SUM_PORT}/v1"
SUM_SERVED="${SUMMARY_SERVED_MODEL_NAME:-summary-model}"
SUM_OUT="$SUM_SAVE/langgraph_summary/${SUM_TAG}-$(date -u +%Y%m%d-%H%M%S)"
SUM_SERVER=""

mkdir -p "$SUM_OUT"
exec > >(tee -a "$SUM_SAVE/langgraph_summary_bootstrap.log") 2>&1
trap 'status=$?; printf "FATAL: summary bootstrap failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'if [[ -n "$SUM_SERVER" ]]; then kill "$SUM_SERVER" 2>/dev/null || true; fi' EXIT

printf '[summary] model=%s tag=%s data=%s out=%s code=%s domains=%s view=%s\n' \
  "$SUM_MODEL" "$SUM_TAG" "$SUM_DATA" "$SUM_OUT" "$SUM_CODE" "$SUM_DOMAINS" "$SUM_VIEW"
[[ -s "$SUM_MODEL/config.json" ]] || { printf 'FATAL: model config missing: %s\n' "$SUM_MODEL"; exit 2; }
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

python -m pip install --index-url https://mirrors.cloud.aliyuncs.com/pypi/simple/ \
  'langgraph==1.2.24' 'langgraph-checkpoint==4.3.2' 'langgraph-checkpoint-sqlite==3.1.3' \
  'langgraph-prebuilt==1.1.3' 'langgraph-sdk==0.4.14' 'langchain-core==1.8.5' \
  'minigrid==3.1.0' 'gymnasium==1.3.0'

if [[ "$SUM_DOMAINS" == *scienceworld* && "${SUMMARY_COLLECT:-1}" == 1 ]]; then
  for SUM_FILE in "$SUM_ASSET/scienceworld/environment/scienceworld/scienceworld.jar" \
                  "$SUM_ASSET/scienceworld/environment/scienceworld/tasks.json"; do
    [[ -s "$SUM_FILE" ]] || { printf 'FATAL: required ScienceWorld asset missing: %s\n' "$SUM_FILE"; exit 2; }
  done
  python -m pip install --index-url https://mirrors.cloud.aliyuncs.com/pypi/simple/ py4j
  if ! command -v java >/dev/null 2>&1; then
    for SUM_JAVA in /usr/lib/jvm/*/bin/java; do
      if [[ -x "$SUM_JAVA" ]]; then export PATH="$(dirname "$SUM_JAVA"):$PATH"; break; fi
    done
  fi
  if ! command -v java >/dev/null 2>&1 && command -v apt-get >/dev/null 2>&1; then
    for SUM_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
      [[ -f "$SUM_LIST" ]] && sed -i 's|mirrors\.aliyun\.com|mirrors.cloud.aliyuncs.com|g' "$SUM_LIST"
    done
    apt-get update -y && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openjdk-17-jre-headless
  fi
  command -v java >/dev/null 2>&1 || { printf 'FATAL: java runtime unavailable\n' >&2; exit 2; }
  java -version
fi

cd "$SUM_CODE"
python -c "import langgraph_agent, text_agent; print('[summary] code', langgraph_agent.__file__, text_agent.__file__, flush=True)"

if [[ "${SUMMARY_COLLECT:-1}" == 1 && ! -f "$SUM_DATA/dataset.json" ]]; then
  printf '[summary] collecting scripted real traces into %s\n' "$SUM_DATA"
  SUM_ARGS=(--output "$SUM_DATA" --seed "${SUMMARY_SEED:-0}"
            --scienceworld-steps "${SUMMARY_SW_STEPS:-48}"
            --minigrid-steps "${SUMMARY_MG_STEPS:-48}"
            --minigrid-episodes "${SUMMARY_MG_EPISODES:-2}"
            --scienceworld-asset-dir "$SUM_ASSET")
  [[ "$SUM_DOMAINS" == *scienceworld* ]] || SUM_ARGS+=(--skip-scienceworld)
  [[ "$SUM_DOMAINS" == *minigrid* ]] || SUM_ARGS+=(--skip-minigrid)
  python -u -m langgraph_agent.episodic_summary.collect "${SUM_ARGS[@]}"
else
  printf '[summary] reusing dataset %s\n' "$SUM_DATA/dataset.json"
fi
[[ -f "$SUM_DATA/dataset.json" ]] || { printf 'FATAL: dataset missing after collection\n'; exit 2; }

SUM_GDN="${SUMMARY_GDN_PREFILL_BACKEND-triton}"
SUM_FLAGS=(--served-model-name "$SUM_SERVED" --host 127.0.0.1 --port "$SUM_PORT"
           --dtype bfloat16 --max-model-len "${SUMMARY_MAX_MODEL_LEN:-32768}"
           --gpu-memory-utilization "${SUMMARY_GPU_MEM:-0.82}"
           --enable-prefix-caching --trust-remote-code)
if [[ -n "$SUM_GDN" ]]; then
  SUM_FLAGS+=(--gdn-prefill-backend "$SUM_GDN")
fi
vllm serve "$SUM_MODEL" "${SUM_FLAGS[@]}" > "$SUM_OUT/vllm.log" 2>&1 &
SUM_SERVER=$!
printf '[summary] vllm pid=%s port=%s log=%s\n' "$SUM_SERVER" "$SUM_PORT" "$SUM_OUT/vllm.log"

SUM_READY=0
for _ in $(seq 1 360); do
  if python -c "import urllib.request; urllib.request.urlopen('$SUM_URL/models', timeout=5)" 2>/dev/null; then
    SUM_READY=1
    break
  fi
  if ! kill -0 "$SUM_SERVER" 2>/dev/null; then
    printf 'FATAL: vllm server died before readiness\n'
    tail -n 120 "$SUM_OUT/vllm.log" || true
    exit 3
  fi
  sleep 5
done
if [[ "$SUM_READY" != 1 ]]; then
  printf 'FATAL: vllm server not ready after 1800s\n'
  tail -n 120 "$SUM_OUT/vllm.log" || true
  exit 3
fi
printf '[summary] vllm ready\n'

SUM_BATCH=(--root "$SUM_DATA" --output "$SUM_OUT" --endpoint "$SUM_URL"
           --model "$SUM_SERVED" --revision "$SUM_TAG" --backend vllm
           --structured "${SUMMARY_STRUCTURED:-auto}" --domains "$SUM_DOMAINS"
           --view "$SUM_VIEW" --interval "${SUMMARY_INTERVAL:-8}"
           --max-frames "${SUMMARY_MAX_FRAMES:-4}" --max-tokens "${SUMMARY_MAX_TOKENS:-2048}")
[[ -n "${SUMMARY_PROMPT_VERSION:-}" ]] && SUM_BATCH+=(--prompt-version "$SUMMARY_PROMPT_VERSION")
[[ "${SUMMARY_WITH_COMMANDS:-0}" == 1 ]] && SUM_BATCH+=(--with-commands)
set +e
python -u -m langgraph_agent.episodic_summary.batch "${SUM_BATCH[@]}"
SUM_RC=$?
set -e
printf '[summary] batch exit=%s\n' "$SUM_RC"

python - "$SUM_OUT" "$SUM_MODEL" "$SUM_TAG" "$SUM_DATA" "$SUM_RC" <<'PY'
import hashlib, json, sys
from pathlib import Path
out, model, tag, data, rc = sys.argv[1:]
def sha(path):
    h = hashlib.sha256()
    for item in sorted(Path(path).rglob('*')):
        if item.is_file():
            h.update(str(item.relative_to(path)).encode()); h.update(item.read_bytes())
    return h.hexdigest()
index = Path(out) / 'index.json'
Path(out, 'job_summary.json').write_text(json.dumps({
    'model_path': model, 'model_tag': tag, 'dataset': data,
    'dataset_sha256': sha(data), 'batch_exit_code': int(rc),
    'traces': json.loads(index.read_text())['traces'] if index.is_file() else [],
}, ensure_ascii=False, indent=1))
PY

printf '[summary] done out=%s\n' "$SUM_OUT"
exit 0
