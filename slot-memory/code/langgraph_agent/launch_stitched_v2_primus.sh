#!/usr/bin/env bash
# Primus entry for the stitched_v2 development benchmark (P0-P3).
# P0 runs once on CPU and gates P1/P2/P3; the three stages then run in
# parallel, one frozen vLLM replica each, writing to disjoint stage folders.
set -Eeuo pipefail

SV_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
SV_SAVE="/${SV_SAVE#/}"
SV_MODEL="$(SV_MODEL_PATH="${SV_MODEL_PATH:-}" python - <<'PY'
import os
from pathlib import Path
explicit = os.environ.get('SV_MODEL_PATH', '').strip()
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
SV_SERVED="${SV_SERVED_MODEL_NAME:-qwen3p5-vl-multimodal-geometry_xml_sft_9b}"
SV_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SV_DEV="$SV_CODE/langgraph_agent/stitched_v2/dev_handoff"
SV_STAMP="${SV_RUN_STAMP:-$(date -u +%Y%m%d-%H%M%S)}"
SV_OUT="$SV_SAVE/stitched_v2/$SV_STAMP"
SV_REPLICAS="${SV_REPLICAS:-3}"
SV_STAGES="${SV_STAGES:-p1 p2 p3}"
SV_SEED="${SV_SEED:-0}"
SV_UPDATES="${SV_UPDATES:-0 4 16 64}"
SV_BINDER_GPU="${SV_BINDER_GPU:-3}"
SV_GPU_MEM="${SV_GPU_MEM:-0.55}"
SV_MAX_MODEL_LEN="${SV_MAX_MODEL_LEN:-8192}"
SV_MAX_NUM_SEQS="${SV_MAX_NUM_SEQS:-32}"
SV_PIDS=""

mkdir -p "$SV_OUT"
exec > >(tee -a "$SV_OUT/launch.log") 2>&1
trap 'status=$?; printf "FATAL: stitched_v2 launcher failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'for p in $SV_PIDS; do kill "$p" 2>/dev/null || true; done' EXIT

printf '[sv2] model=%s served=%s out=%s code=%s stages=%s replicas=%s seed=%s\n' \
  "$SV_MODEL" "$SV_SERVED" "$SV_OUT" "$SV_CODE" "$SV_STAGES" "$SV_REPLICAS" "$SV_SEED"
test -s "$SV_MODEL/config.json" || { printf 'FATAL: model config missing: %s\n' "$SV_MODEL"; exit 2; }
test -s "$SV_DEV/dev_private/dev_31001.json" || { printf 'FATAL: dev_private missing under %s\n' "$SV_DEV"; exit 2; }
test -s "$SV_DEV/protocol.yaml" || { printf 'FATAL: protocol.yaml missing under %s\n' "$SV_DEV"; exit 2; }
for stage in $SV_STAGES; do
  case "$stage" in p1|p2|p3) ;; *) printf 'FATAL: bad stage %s\n' "$stage"; exit 2;; esac
done
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

(cd "$SV_DEV" && sha256sum -c SHA256SUMS.txt) || { printf 'FATAL: dev handoff checksum mismatch\n'; exit 2; }

for SV_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [[ -f "$SV_LIST" ]] && sed -i 's|mirrors\.cloud\.aliyuncs\.com|mirrors.aliyun.com|g' "$SV_LIST"
done
SV_INDEX="https://mirrors.aliyun.com/pypi/simple/"
if curl -fsI --max-time 8 https://mirrors.cloud.aliyuncs.com/pypi/simple/ >/dev/null 2>&1; then
  SV_INDEX="https://mirrors.cloud.aliyuncs.com/pypi/simple/"
fi
printf '[sv2] pip index=%s\n' "$SV_INDEX"
python -m pip install --disable-pip-version-check -q -i "$SV_INDEX" \
  minigrid==3.1.0 gymnasium==1.3.0 pyglet==1.5.31 PyYAML==6.0.3 pillow httpx jsonschema matplotlib \
  'langgraph==1.2.24' 'langgraph-checkpoint==4.3.2' 'langgraph-checkpoint-sqlite==3.1.3' \
  'langgraph-prebuilt==1.1.3' 'langgraph-sdk==0.4.14' 'langchain-core==1.8.5'

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 EGL_PLATFORM=surfaceless \
  PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
  VLLM_GDN_PREFILL_BACKEND=triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$SV_CODE"

printf '[sv2] import preflight\n'
timeout --kill-after=10s "${SV_PREFLIGHT_TIMEOUT_S:-600}" python - <<'PY'
import langgraph_agent.stitched_v2
from langgraph_agent.stitched_v2 import endpoint, decisions, evidence, learning
print('[sv2] imports ok')
PY

SV_ENV=(--dev-private "$SV_DEV/dev_private" --output "$SV_OUT")
printf '[sv2] P0 full regression (96 trials, CPU)\n'
python -u -m langgraph_agent.stitched_v2 p0 "${SV_ENV[@]}"
test -s "$SV_OUT/p0/acceptance.json" || { printf 'FATAL: P0 acceptance was not written\n'; ls -la "$SV_OUT/p0" || true; exit 3; }
printf '[sv2] P0 acceptance: '; cat "$SV_OUT/p0/acceptance.json"; printf '\n'

printf '[sv2] export smoke (6 trials, public frames)\n'
python -u -m langgraph_agent.stitched_v2 export "${SV_ENV[@]}" --smoke

SV_PORTS=""
for i in $(seq 0 $((SV_REPLICAS - 1))); do
  SV_PORTS="$SV_PORTS $((8000 + i))"
done
printf '[sv2] starting %s vLLM replica(s)\n' "$SV_REPLICAS"
for i in $(seq 0 $((SV_REPLICAS - 1))); do
  port=$((8000 + i))
  CUDA_VISIBLE_DEVICES="$i" vllm serve "$SV_MODEL" \
    --served-model-name "$SV_SERVED" --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --max-model-len "$SV_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$SV_GPU_MEM" --max-num-seqs "$SV_MAX_NUM_SEQS" \
    --limit-mm-per-prompt '{"image": 16}' --enable-prefix-caching --trust-remote-code \
    --gdn-prefill-backend triton \
    > "$SV_OUT/vllm-$i.log" 2>&1 &
  SV_PIDS="$SV_PIDS $!"
  printf '[sv2] vllm pid=%s gpu=%s port=%s\n' "$!" "$i" "$port"
done

read -r -a serving_pids <<< "$SV_PIDS"
for i in $(seq 0 $((SV_REPLICAS - 1))); do
  port=$((8000 + i))
  ready=0
  for _ in $(seq 1 360); do
    kill -0 "${serving_pids[$i]}" 2>/dev/null || break
    if curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
      ready=1; break
    fi
    sleep 5
  done
  if [[ "$ready" != 1 ]]; then
    printf 'FATAL: vLLM on port %s exited or failed readiness\n' "$port"
    tail -n 80 "$SV_OUT/vllm-$i.log" || true
    exit 4
  fi
done
printf '[sv2] all %s vLLM replica(s) ready\n' "$SV_REPLICAS"

run_stage() {
  local stage="$1" index="$2"
  local port=$((8000 + index))
  local url="http://127.0.0.1:$port/v1"
  local args=("${SV_ENV[@]}" --pilot --mode hybrid --seed "$SV_SEED" --backend vllm
              --writer-cache "$SV_OUT/cache-$stage"
              --endpoint-env "SV2_ENDPOINT_URL_$stage" --endpoint-model "$SV_SERVED")
  export "SV2_ENDPOINT_URL_$stage"="$url"
  if [[ "$stage" == p2 ]]; then
    args+=(--updates $SV_UPDATES --device cuda:0)
  fi
  if [[ "$stage" == p3 && "${SV_CLOSED_LOOP:-0}" == 1 ]]; then
    args+=(--closed-loop)
  fi
  printf '[sv2] stage %s port=%s start\n' "$stage" "$port"
  if [[ "$stage" == p2 ]]; then
    CUDA_VISIBLE_DEVICES="$SV_BINDER_GPU" python -u -m langgraph_agent.stitched_v2 "$stage" "${args[@]}"
  else
    CUDA_VISIBLE_DEVICES="" python -u -m langgraph_agent.stitched_v2 "$stage" "${args[@]}"
  fi
}

SV_OK=1
stage_pids=()
index=0
for stage in $SV_STAGES; do
  run_stage "$stage" "$index" &
  stage_pids+=("$!")
  index=$((index + 1))
done
for i in "${!stage_pids[@]}"; do
  if ! wait "${stage_pids[$i]}"; then
    printf '[sv2] a stage process returned non-zero\n'
    SV_OK=0
  fi
done

printf '[sv2] analyze\n'
python -u -m langgraph_agent.stitched_v2 analyze "${SV_ENV[@]}" || SV_OK=0
if [[ -s "$SV_OUT/p2/scored/trials.csv" && -s "$SV_OUT/p3/scored/fixed.csv" ]]; then
  python -u -m langgraph_agent.stitched_v2_analysis "$SV_OUT" --output "$SV_OUT/figures" || SV_OK=0
fi

python - "$SV_OUT" <<'PY'
import csv, json, sys
from collections import Counter
from pathlib import Path
root = Path(sys.argv[1])
def table(path):
    return list(csv.DictReader(path.open())) if path.exists() else []
summary = {}
for stage in ("p0", "p1", "p2", "p3"):
    summary[stage] = {p.name: len(table(p)) for p in (root / stage / "scored").glob("*.csv")} if (root / stage / "scored").is_dir() else "missing"
trials = table(root / "p2" / "scored" / "trials.csv")
success = Counter((r["arm"], r["U"]) for r in trials if int(r["script_success"]))
summary["p2_success_by_arm_U"] = {f"{a}@{u}": n for (a, u), n in sorted(success.items())}
fixed = table(root / "p3" / "scored" / "fixed.csv")
correct = Counter(r["arm"] for r in fixed if r.get("action_correct") == "1")
sent = Counter(r["arm"] for r in fixed if r.get("sent") == "1")
summary["p3_sent_by_arm"] = dict(sorted(sent.items()))
summary["p3_correct_by_arm"] = dict(sorted(correct.items()))
(root / "run_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
PY

printf '[sv2] done out=%s ok=%s\n' "$SV_OUT" "$SV_OK"
exit $((1 - SV_OK))
