#!/usr/bin/env bash
# Execute within an allocation or locally. No job creation or model download.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
stage="${1:?expected v1, v2 or v3}"
mode="${2:-memory}"
split="${3:-smoke}"
case "$stage" in v1|v2|v3) ;; *) exit 2 ;; esac
case "$split" in smoke|dev|confirm) ;; *) exit 2 ;; esac
case "$mode" in actor|memory) ;; *) exit 2 ;; esac
if [[ -n "${SLOT_OUT:-}" ]]; then
    out="$SLOT_OUT"
else
    base="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save directory}"
    out="/${base#/}/slot_v3/${stage}_${mode}_${split}"
fi
mkdir -p "$out"
if [[ -z "${SLOT_LOG_ACTIVE:-}" ]]; then
    SLOT_LOG_ACTIVE=1 bash langgraph_agent/launch_slot_v3.sh "$@" 2>&1 | tee -a "$out/launch.log"
    exit 0
fi
device="${SLOT_DEVICE:-cuda}"
py="${SLOT_PYTHON:-python}"
pkg=langgraph_agent.slot_v3
if [[ "$device" == cuda ]]; then
    available="$("$py" -c 'import torch; print(torch.cuda.device_count())')"
    ((available>0)) || { echo "CUDA unavailable"; exit 2; }
    IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((available-1)))}"
else
    [[ "$device" == cpu ]] || exit 2
    available="${SLOT_SHARDS:-1}"
fi
shards="${SLOT_SHARDS:-$available}"
[[ "$split" == smoke ]] && shards=1
[[ "$shards" =~ ^[1-9][0-9]*$ ]] && ((shards<=available)) || exit 2
args=(--split "$split" --device "$device" --shards "$shards" --out "$out")
if [[ "$mode" == actor ]]; then
    model="${SLOT_MODEL:-${PRIMUS_SOURCE_ACTOR_CHECKPOINT_DIR:-}}"
    if [[ -z "${SLOT_MODEL:-}" && -n "${PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME:-}" ]]; then
        model="$model/$PRIMUS_SOURCE_ACTOR_CHECKPOINT_ITERATION_DIRNAME"
    fi
    [[ -f "$model/config.json" ]] || { echo "Set SLOT_MODEL to a local HF model directory"; exit 2; }
    args+=(--model "$model" --checkpoint "${SLOT_CHECKPOINT:?set immutable model revision}" --batch "${SLOT_BATCH:-8}")
    if [[ "$split" == smoke ]]; then args+=(--pairs 1); fi
    cmd=("$py" -m "$pkg.actor" "$stage")
    final=("$py" -m "$pkg.actor" merge)
else
    batch="${SLOT_BATCH:-4}"
    [[ "$batch" =~ ^[1-9][0-9]*$ ]] || exit 2
    args+=(--batch "$batch")
    cmd=("$py" -m "$pkg" run "$stage")
    final=("$py" -m "$pkg" merge)
fi
echo "stage=$stage mode=$mode split=$split device=$device shards=$shards out=$out"
pids=()
trap 'for pid in "${pids[@]-}"; do kill "$pid" 2>/dev/null || true; done' INT TERM EXIT
for ((i=0;i<shards;i++)); do
    (
        if [[ "$device" == cuda ]]; then export CUDA_VISIBLE_DEVICES="${devices[$i]}"; fi
        exec "${cmd[@]}" "${args[@]}" --rank "$i"
    ) &
    pids+=("$!")
done
failed=0
for id in "${!pids[@]}"; do
    wait "${pids[$id]}" || failed=1
    unset 'pids[id]'
done
((failed==0)) || { echo "Worker failure. No aggregation."; exit 1; }
if ((shards>1)); then "${final[@]}" --out "$out"; fi
test -s "$out/complete.json"
