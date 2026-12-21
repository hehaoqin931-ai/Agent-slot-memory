#!/usr/bin/env bash
# Primus entry for the controlled landmark evaluation. Evaluation only, no training.
# One vLLM replica per visible GPU; seeds are sharded across GPUs; every shard runs
# the sensor-writer and VLM-writer passes, then per-pass records are merged.
set -Eeuo pipefail

LM_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
LM_SAVE="/${LM_SAVE#/}"
LM_MODEL="$(LM_MODEL_PATH="${LM_MODEL_PATH:-}" python - <<'PY'
import os
from pathlib import Path
explicit = os.environ.get('LM_MODEL_PATH', '').strip()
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
LM_SERVED="${LM_SERVED_MODEL_NAME:-qwen3p5-vl-multimodal-geometry_xml_sft_9b}"
LM_CHECKPOINT="${LM_CHECKPOINT:-ea2bd8b1e741402c9c5c4f39f367c385}"
LM_PORT="${LM_PORT:-8000}"
LM_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LM_TAG="${LM_MODEL_TAG:-$(basename "$LM_MODEL")}"
LM_STAMP="${LM_RUN_STAMP:-$(date -u +%Y%m%d-%H%M%S)}"
LM_OUT="$LM_SAVE/landmark_eval/$LM_TAG-$LM_STAMP"
LM_GPU_MEM="${LM_GPU_MEM:-0.55}"
LM_MAX_MODEL_LEN="${LM_MAX_MODEL_LEN:-8192}"
LM_MAX_NUM_SEQS="${LM_MAX_NUM_SEQS:-32}"
LM_PAIRS="${LM_PAIRS:-20}"
LM_LEVELS="${LM_LEVELS:-L1 L2}"
LM_ACTORS="${LM_ACTORS:-none text rag graph context random slot_0 slot_64 oracle wrong}"
LM_BIAS="${LM_BIAS:-0}"
LM_EXPECT_ROWS="${LM_EXPECT_ROWS:-30}"
LM_SEEDS="${LM_SEEDS:-41001 41008 41010 41019 41020 41030 41033 41048 41052 41060 41062 41068}"
LM_SHARDS="${LM_SHARDS:-0}"
LM_PIDS=()

mkdir -p "$LM_OUT"
exec > >(tee -a "$LM_OUT/launch.log") 2>&1
trap 'status=$?; printf "FATAL: landmark launcher failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap '(( ${#LM_PIDS[@]} )) && for p in "${LM_PIDS[@]}"; do kill "$p" 2>/dev/null || true; done' EXIT

printf '[landmark] model=%s served=%s checkpoint=%s out=%s code=%s\n' \
  "$LM_MODEL" "$LM_SERVED" "$LM_CHECKPOINT" "$LM_OUT" "$LM_CODE"
test -s "$LM_MODEL/config.json" || { printf 'FATAL: model config missing: %s\n' "$LM_MODEL"; exit 2; }
NGPU="$(nvidia-smi -L | grep -c '^GPU' || true)"
if [[ "$NGPU" -lt 1 ]]; then printf 'FATAL: GPU unavailable\n'; exit 2; fi
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

if [[ "$LM_SHARDS" -lt 1 || "$LM_SHARDS" -gt "$NGPU" ]]; then
  printf '[landmark] shards %s -> visible gpus %s\n' "$LM_SHARDS" "$NGPU"
  LM_SHARDS="$NGPU"
fi
read -r -a SEEDS <<< "$LM_SEEDS"
if (( ${#SEEDS[@]} < LM_SHARDS )); then
  printf 'FATAL: %s seeds cannot fill %s shards\n' "${#SEEDS[@]}" "$LM_SHARDS"
  exit 2
fi
SHARD=()
for ((i=0; i<LM_SHARDS; i++)); do
  part=""
  for ((k=i; k<${#SEEDS[@]}; k+=LM_SHARDS)); do part+="${SEEDS[$k]} "; done
  SHARD+=("${part% }")
done
printf '[landmark] gpus=%s shards=%s pairs=%s seeds=%s\n' "$NGPU" "$LM_SHARDS" "$LM_PAIRS" "$LM_SEEDS"
for ((i=0; i<LM_SHARDS; i++)); do printf '[landmark] shard%s gpu=%s seeds=%s\n' "$i" "$i" "${SHARD[$i]}"; done

for LM_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [[ -f "$LM_LIST" ]] && sed -i 's|mirrors\.cloud\.aliyuncs\.com|mirrors.aliyun.com|g' "$LM_LIST"
done
LM_INDEX="https://mirrors.aliyun.com/pypi/simple/"
if curl -fsI --max-time 8 https://mirrors.cloud.aliyuncs.com/pypi/simple/ >/dev/null 2>&1; then
  LM_INDEX="https://mirrors.cloud.aliyuncs.com/pypi/simple/"
fi
printf '[landmark] pip index=%s\n' "$LM_INDEX"
(apt-get update -qq && apt-get install -y -qq libglu1-mesa libegl1 libgl1-mesa-dri) >/dev/null 2>&1 || true
python -m pip install --disable-pip-version-check -q -i "$LM_INDEX" \
  miniworld==2.1.0 pyglet==1.5.31 gymnasium==1.2.1 jsonschema pillow httpx pytest \
  'langgraph==1.2.24' 'langgraph-checkpoint==4.3.2' 'langgraph-checkpoint-sqlite==3.1.3' \
  'langgraph-prebuilt==1.1.3' 'langgraph-sdk==0.4.14' 'langchain-core==1.8.5'

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 EGL_PLATFORM=surfaceless \
  PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
  VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$LM_CODE"

printf '[landmark] unit and real-render preflight\n'
timeout --kill-after=10s "${LM_PREFLIGHT_TIMEOUT_S:-2400}" python -m pytest -q \
  langgraph_agent/tests/test_landmark_eval.py langgraph_agent/tests/test_landmark_world.py \
  langgraph_agent/tests/test_landmark_merge.py

printf '[landmark] scripted sensor canary without any VLM\n'
python -m langgraph_agent.landmark_eval maze --out "$LM_OUT/_canary_sensor" \
  --seeds 41001 --levels L1 --episodes 16 --pairs 2 --updates 0 64

PORTS=()
for ((i=0; i<LM_SHARDS; i++)); do
  port=$((LM_PORT+i))
  PORTS+=("$port")
  printf '[landmark] starting vllm replica %s on gpu %s port %s\n' "$i" "$i" "$port"
  CUDA_VISIBLE_DEVICES="$i" vllm serve "$LM_MODEL" \
    --served-model-name "$LM_SERVED" --host 127.0.0.1 --port "$port" \
    --dtype bfloat16 --max-model-len "$LM_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$LM_GPU_MEM" --max-num-seqs "$LM_MAX_NUM_SEQS" \
    --limit-mm-per-prompt '{"image": 16}' --enable-prefix-caching --trust-remote-code \
    --gdn-prefill-backend triton \
    > "$LM_OUT/vllm-$i.log" 2>&1 &
  LM_PIDS+=($!)
done
for ((i=0; i<LM_SHARDS; i++)); do
  ready=0
  for _ in $(seq 1 360); do
    kill -0 "${LM_PIDS[$i]}" 2>/dev/null || break
    if curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:${PORTS[$i]}/v1/models" >/dev/null 2>&1; then
      ready=1; break
    fi
    sleep 5
  done
  if [[ "$ready" != 1 ]]; then
    printf 'FATAL: vllm replica %s exited or failed readiness\n' "$i"
    tail -n 80 "$LM_OUT/vllm-$i.log" || true
    exit 3
  fi
  printf '[landmark] vllm replica %s ready\n' "$i"
done

export LANDMARK_MODEL="$LM_SERVED"
export LANDMARK_CHECKPOINT="$LM_CHECKPOINT"
export LANDMARK_DEVICE=cpu PYTHON_BIN=python

# Each condition is writer/input/readout/format. Default reproduces the original run.
LM_CASES="${LM_CASES:-sensor:rgb:direct:free vlm:rgb:direct:free}"
read -r -a CASES <<< "$LM_CASES"
(( ${#CASES[@]} > 0 )) || exit 2
case_name() {
  case "$1" in
    sensor:rgb:direct:free) echo sensor_writer ;;
    vlm:rgb:direct:free) echo vlm_writer ;;
    *) echo "${1//:/_}" ;;
  esac
}
for spec in "${CASES[@]}"; do
  [[ "$spec" =~ ^(sensor|pixel|text|vlm|crop|full|verified|hybrid):(text|rgb):(direct|balanced|scores):(free|choice)$ ]] || exit 2
done
SHARD_PIDS=()
for ((i=0; i<LM_SHARDS; i++)); do
  (
    set -Eeuo pipefail
    for spec in "${CASES[@]}"; do
      IFS=: read -r pass modality readout format <<< "$spec"
      name=$(case_name "$spec")
      printf '[landmark] shard%s %s pass start\n' "$i" "$pass"
      LANDMARK_URL="http://127.0.0.1:${PORTS[$i]}/v1" \
      LANDMARK_OUT="$LM_OUT/$name/shard$i" \
        bash langgraph_agent/launch_landmark_eval.sh --writer "$pass" \
          --actor-input "$modality" --readout "$readout" --writer-format "$format" \
          --objective "${LM_OBJECTIVE:-base}" --levels $LM_LEVELS --actors $LM_ACTORS \
          --actor-bias "$LM_BIAS" --seeds ${SHARD[$i]} --pairs "$LM_PAIRS"
    done
  ) 2>&1 | sed -u "s/^/[shard$i] /" &
  SHARD_PIDS+=($!)
done
LM_OK=1
for pid in "${SHARD_PIDS[@]}"; do wait "$pid" || LM_OK=0; done

DIRS=()
for spec in "${CASES[@]}"; do
  name=$(case_name "$spec")
  DIRS+=("$name")
  if [[ -d "$LM_OUT/$name" ]]; then
    python -m langgraph_agent.landmark_eval.merge --root "$LM_OUT/$name" || LM_OK=0
  else
    LM_OK=0
  fi
done

python - "$LM_OUT" "${#SEEDS[@]}" "$LM_PAIRS" "$LM_EXPECT_ROWS" "${DIRS[@]}" <<'PY' || LM_OK=0
import csv, json, sys
from pathlib import Path
root = Path(sys.argv[1])
expected = int(sys.argv[2])
expect_rows = int(sys.argv[4])
bad = 0
def rows(path):
    return list(csv.DictReader(path.open())) if path.exists() else []
for tag in sys.argv[5:]:
    out = root / tag
    summary = rows(out / 'summary.csv')
    keep = [r for r in summary if r['n'] == '16' and r['arm'] in
            ('graph', 'context', 'random', 'slot_0', 'slot_64', 'none', 'oracle', 'wrong', 'text', 'rag')]
    writes = rows(out / 'writer.csv')
    rec = {
        'pass': tag,
        'complete': len(keep) == expect_rows and all(int(r['layouts']) == expected and
            int(r['pairs']) == expected * int(sys.argv[3]) for r in keep),
        'writes': sum(int(w['poses']) for w in writes),
        'write_correct': sum(int(w['correct']) for w in writes),
        'write_valid': sum(int(w['valid']) for w in writes),
        'rows': [{k: r[k] for k in ('stage', 'level', 'n', 'arm', 'layouts', 'pairs',
                                    'both', 'correct', 'invalid', 'success', 'spl',
                                    'place1', 'pose1') if k in r} for r in keep],
    }
    if not rec['complete']:
        bad = 1
    print('LANDMARK_RESULT ' + json.dumps(rec, separators=(',', ':')), flush=True)
sys.exit(bad)
PY

printf '[landmark] done out=%s ok=%s\n' "$LM_OUT" "$LM_OK"
exit $((1 - LM_OK))
