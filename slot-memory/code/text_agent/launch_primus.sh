#!/usr/bin/env bash
# Primus entry: install the Java/py4j deps, then serve Qwen with vLLM and run the
# frozen ScienceWorld agent over the given manifest / conditions.
set -Eeuo pipefail

SW_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
SW_SAVE="/${SW_SAVE#/}"
SW_ASSET="${SCIENCEWORLD_ASSET_ROOT:-/primus_datasets/external_data/edu/mllm/hippocampus_hehao/data/scienceworld_t5_assets}"
SW_MODEL="${SCIENCEWORLD_MODEL_PATH:-${PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR:-/primus_actor_source_checkpoint}/${PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME:-Qwen3.5-0.8B}}"
SW_PACKAGE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SW_CODE="$(dirname -- "$SW_PACKAGE")"
SW_SOURCE="$SW_ASSET/scienceworld/environment"

exec > >(tee -a "$SW_SAVE/text_agent_bootstrap.log") 2>&1
trap 'status=$?; printf "FATAL: text_agent bootstrap failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR

printf '[text-agent] assets=%s model=%s save=%s code=%s\n' "$SW_ASSET" "$SW_MODEL" "$SW_SAVE" "$SW_CODE"
for SW_FILE in "$SW_SOURCE/scienceworld/scienceworld.jar" "$SW_SOURCE/scienceworld/tasks.json" "$SW_MODEL/config.json"; do
  if [[ ! -s "$SW_FILE" ]]; then
    printf 'FATAL: required file missing or empty: %s\n' "$SW_FILE"
    exit 2
  fi
done
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
nproc || true
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

python -m pip install --index-url https://mirrors.cloud.aliyuncs.com/pypi/simple/ py4j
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
python -c "from text_agent.envs.scienceworld_env import ScienceWorldAdapter as A; e=A(asset_dir='$SW_ASSET'); print('[text-agent] scienceworld tasks', len(e.task_names()), flush=True); e.close()"

exec python -u -m text_agent.run_primus --asset-dir "$SW_ASSET" --model-path "$SW_MODEL" "$@"
