#!/usr/bin/env bash
# Primus entry for validating the crafter_agent Slot Memory agent framework.
# Serves one frozen VLM with vLLM on one local GPU and runs mock preflight,
# pytest, and the documented invocation/memory arms against the real service.
set -Eeuo pipefail

CA_SAVE="${PRIMUS_SAVE_CHECKPOINT_DIR:?missing current job save_checkpoint}"
CA_SAVE="/${CA_SAVE#/}"
CA_CODE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CA_MODEL_PATH="${CA_MODEL_PATH:-}"
if [[ -z "$CA_MODEL_PATH" ]]; then
  CA_MODEL_PATH="$(python - <<'PY'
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
print('/primus_actor_source_checkpoint/Qwen3.5-9B')
PY
)"
fi
CA_SERVED="${CA_SERVED_MODEL_NAME:-qwen3p5-vl-multimodal-geometry_xml_sft_9b}"
CA_MODEL_TAG="${CA_MODEL_TAG:-qwen35-9b}"
CA_RUN_STAMP="${CA_RUN_STAMP:-$(date -u +%Y%m%d-%H%M%S)}"
CA_OUT="$CA_SAVE/crafter_agent_validate/$CA_MODEL_TAG-$CA_RUN_STAMP"
CA_SEEDS="${CA_SEEDS:-42}"
CA_STEPS="${CA_STEPS:-30}"
CA_PORT="${CA_PORT:-8000}"
CA_GPU_MEM="${CA_GPU_MEM:-0.70}"
CA_MAX_MODEL_LEN="${CA_MAX_MODEL_LEN:-8192}"
CA_MAX_NUM_SEQS="${CA_MAX_NUM_SEQS:-8}"
CA_ENFORCE_EAGER="${CA_ENFORCE_EAGER:-1}"
CA_VLLM_WAIT_ITERS="${CA_VLLM_WAIT_ITERS:-360}"
CA_ARM_TIMEOUT_S="${CA_ARM_TIMEOUT_S:-900}"
CA_PREFLIGHT_TIMEOUT_S="${CA_PREFLIGHT_TIMEOUT_S:-600}"
CA_ARMS="${CA_ARMS:-passive_none passive_slot nonthinking_slot react_slot}"
CA_HF_ENDPOINT="${CA_HF_ENDPOINT:-https://hf-mirror.com}"
CA_VLLM_PID=""

if [[ ! "$CA_STEPS" =~ ^[0-9]+$ ]] || (( CA_STEPS < 1 )); then
  printf 'FATAL: CA_STEPS must be a positive integer\n'
  exit 2
fi
if [[ ! "$CA_PORT" =~ ^[0-9]+$ ]]; then
  printf 'FATAL: CA_PORT must be numeric\n'
  exit 2
fi

mkdir -p "$CA_OUT/arms"
exec > >(tee -a "$CA_OUT/launch.log") 2>&1
trap 'status=$?; if [[ -n "$CA_VLLM_PID" ]]; then kill "$CA_VLLM_PID" 2>/dev/null || true; fi; printf "FATAL: crafter_agent launcher failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'if [[ -n "$CA_VLLM_PID" ]]; then kill "$CA_VLLM_PID" 2>/dev/null || true; wait "$CA_VLLM_PID" 2>/dev/null || true; fi' EXIT

printf '[ca] model=%s served=%s tag=%s seeds=[%s] steps=%s arms=[%s] out=%s code=%s\n' \
  "$CA_MODEL_PATH" "$CA_SERVED" "$CA_MODEL_TAG" "$CA_SEEDS" "$CA_STEPS" "$CA_ARMS" "$CA_OUT" "$CA_CODE"
test -s "$CA_MODEL_PATH/config.json" || { printf 'FATAL: model config missing: %s\n' "$CA_MODEL_PATH"; exit 2; }
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

for CA_LIST in /etc/apt/sources.list /etc/apt/sources.list.d/*.list /etc/apt/sources.list.d/*.sources; do
  [[ -f "$CA_LIST" ]] && sed -i 's|mirrors\.cloud\.aliyuncs\.com|mirrors.aliyun.com|g' "$CA_LIST"
done
if ! timeout --kill-after=10s 240 bash -c 'apt-get update -qq && apt-get install -y -qq libglu1-mesa libegl1 libgl1-mesa-dri' >/dev/null 2>&1; then
  printf '[ca] WARN: GL apt install failed\n'
fi
CA_INDEX="https://mirrors.aliyun.com/pypi/simple/"
if curl -fsI --max-time 8 https://mirrors.cloud.aliyuncs.com/pypi/simple/ >/dev/null 2>&1; then
  CA_INDEX="https://mirrors.cloud.aliyuncs.com/pypi/simple/"
fi
printf '[ca] pip index=%s\n' "$CA_INDEX"
python -m pip install --disable-pip-version-check -q -i "$CA_INDEX" \
  'crafter==1.8.3' 'httpx>=0.27' 'networkx>=3.2' 'numpy>=1.26' 'Pillow>=10' \
  'pydantic>=2.7,<3' 'PyYAML>=6' 'scipy>=1.12' 'pytest>=8' 'sentence-transformers' \
  'pyglet==1.5.31' 'langgraph==1.2.24' 'langgraph-checkpoint==4.3.2' 'langgraph-checkpoint-sqlite==3.1.3' \
  'langgraph-prebuilt==1.1.3' 'langgraph-sdk==0.4.14' 'langchain-core==1.8.5'

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 EGL_PLATFORM=surfaceless \
  PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
  VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_ENDPOINT="$CA_HF_ENDPOINT" HF_HOME="${CA_HF_HOME:-/tmp/hf_cache}"
cd "$CA_CODE"

printf '[ca] validating imports and MiniLM embedder\n'
timeout --kill-after=10s "$CA_PREFLIGHT_TIMEOUT_S" \
  python -c "import crafter, pydantic, yaml, networkx, PIL, numpy, scipy, httpx, torch; import pyglet; pyglet.options['headless'] = True; import pyglet.gl; from vlm_miniworld_lora_ppo import nav_prompts; from crafter_agent.src.memory.embedder import build_embedder; e = build_embedder('all-MiniLM-L6-v2'); print('[ca] imports ok', crafter.__file__, 'embed width', e.width)"

printf '[ca] running pytest crafter_agent/tests\n'
rm -rf "$CA_OUT/_pytest"
env -u PRIMUS_SAVE_CHECKPOINT_DIR timeout --kill-after=10s "$CA_PREFLIGHT_TIMEOUT_S" \
  python -m pytest -q crafter_agent/tests --basetemp "$CA_OUT/_pytest"

printf '[ca] running mock preflight (passive + compact + ablation smoke)\n'
rm -rf "$CA_OUT/_mock_passive" "$CA_OUT/_mock_compact" "$CA_OUT/_mock_ablations"
timeout --kill-after=10s "$CA_PREFLIGHT_TIMEOUT_S" \
  python -u -m crafter_agent --mock --seeds 42 43 --steps 30 --output "$CA_OUT/_mock_passive"
timeout --kill-after=10s "$CA_PREFLIGHT_TIMEOUT_S" \
  python -u -m crafter_agent --mock --config crafter_agent/configs/invocation/nonthinking_inject.yaml \
  --seeds 42 43 --steps 30 --output "$CA_OUT/_mock_compact"
timeout --kill-after=10s "${CA_SUITE_TIMEOUT_S:-1200}" \
  python -u -m crafter_agent.scripts.run_ablation_suite --smoke --arms B0 M1 S0 S1 I1 I2a I3a \
  --output "$CA_OUT/_mock_ablations"
test -s "$CA_OUT/_mock_ablations/report.md" || { printf 'FATAL: mock ablation report missing\n'; exit 1; }

CA_EAGER_ARG=()
if [[ "$CA_ENFORCE_EAGER" != "0" ]]; then
  CA_EAGER_ARG=(--enforce-eager)
fi
printf '[ca] starting vllm max_num_seqs=%s max_model_len=%s mem=%s eager=%s\n' \
  "$CA_MAX_NUM_SEQS" "$CA_MAX_MODEL_LEN" "$CA_GPU_MEM" "$CA_ENFORCE_EAGER"
CUDA_VISIBLE_DEVICES=0 vllm serve "$CA_MODEL_PATH" \
  --served-model-name "$CA_SERVED" --host 127.0.0.1 --port "$CA_PORT" \
  --dtype bfloat16 --max-model-len "$CA_MAX_MODEL_LEN" \
  --gpu-memory-utilization "$CA_GPU_MEM" --max-num-seqs "$CA_MAX_NUM_SEQS" \
  --limit-mm-per-prompt '{"image": 4}' --enable-prefix-caching --trust-remote-code \
  --gdn-prefill-backend triton \
  ${CA_EAGER_ARG[@]+"${CA_EAGER_ARG[@]}"} \
  > "$CA_OUT/vllm-0.log" 2>&1 &
CA_VLLM_PID=$!
printf '[ca] vllm pid=%s port=%s\n' "$CA_VLLM_PID" "$CA_PORT"

CA_READY=0
for _ in $(seq 1 "$CA_VLLM_WAIT_ITERS"); do
  kill -0 "$CA_VLLM_PID" 2>/dev/null || break
  if curl --noproxy '*' -fsS --max-time 5 "http://127.0.0.1:$CA_PORT/v1/models" >/dev/null 2>&1; then
    CA_READY=1
    break
  fi
  sleep 5
done
if [[ "$CA_READY" != 1 ]]; then
  printf 'FATAL: vllm exited or failed readiness\n'
  tail -n 300 "$CA_OUT/vllm-0.log" || true
  exit 3
fi
printf '[ca] vllm ready\n'

export VLM_BASE_URL="http://127.0.0.1:$CA_PORT/v1"
export VLM_MODEL="$CA_SERVED"
export VLM_API_KEY="${VLM_API_KEY:-EMPTY}"

for ARM in $CA_ARMS; do
  ARM_OUT="$CA_OUT/arms/$ARM"
  rm -rf "$ARM_OUT"
  case "$ARM" in
    passive_none)
      ARM_ARGS=(--config crafter_agent/configs/invocation/passive_structured.yaml --config crafter_agent/configs/memory/none.yaml) ;;
    passive_slot)
      ARM_ARGS=(--config crafter_agent/configs/invocation/passive_structured.yaml) ;;
    nonthinking_slot)
      ARM_ARGS=(--config crafter_agent/configs/invocation/nonthinking_inject.yaml) ;;
    react_slot)
      ARM_ARGS=(--config crafter_agent/configs/invocation/react_tool_call.yaml) ;;
    *)
      printf '[ca] unknown arm %s\n' "$ARM"
      echo 2 > "$CA_OUT/arms/$ARM.rc"
      continue ;;
  esac
  mkdir -p "$ARM_OUT"
  printf '[ca] running arm=%s\n' "$ARM"
  CA_RC=0
  if ! timeout --kill-after=10s "$CA_ARM_TIMEOUT_S" \
      python -u -m crafter_agent --config crafter_agent/configs/vlm_vllm.yaml \
      "${ARM_ARGS[@]}" --seeds $CA_SEEDS --steps "$CA_STEPS" --output "$ARM_OUT"; then
    CA_RC=1
  fi
  echo "$CA_RC" > "$CA_OUT/arms/$ARM.rc"
  printf '[ca] arm=%s rc=%s\n' "$ARM" "$CA_RC"
done

python - "$CA_OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
arms = ["passive_none", "passive_slot", "nonthinking_slot", "react_slot"]
summary = {"arms": {}, "errors": []}
keys = ("seed", "episode_id", "survival_steps", "dead", "achievements_unlocked",
        "crafter_score", "parse_error_rate", "invalid_action_rate",
        "tool_call_rate", "tool_argument_valid_rate", "tool_evidence_return_rate",
        "tool_hit_rate", "duplicate_call_rate", "reasoning_only_truncation",
        "avg_memory_tokens", "avg_total_tokens_per_step", "avg_vlm_calls_per_step",
        "avg_memory_latency_ms", "avg_step_wall_ms", "optimizer_steps", "observed_edges",
        "inferred_gate_pass_rate", "phase_gated_reads")
for arm in arms:
    root = out / "arms" / arm
    if not root.is_dir():
        continue
    entry = {"dir": str(root)}
    rc_file = out / "arms" / f"{arm}.rc"
    rc = rc_file.read_text().strip() if rc_file.is_file() else "missing"
    entry["rc"] = rc
    if rc != "0":
        summary["errors"].append(f"{arm}: nonzero rc={rc}")
    try:
        run = json.loads((root / "run.json").read_text())
        metrics = json.loads((root / "metrics.json").read_text())
        episodes = metrics.get("episodes", [])
        if not episodes:
            summary["errors"].append(f"{arm}: no episodes")
        rows = []
        for ep in episodes:
            rows.append({k: ep.get(k) for k in keys})
            traj = root / "episodes" / f"{ep.get('episode_id', 0):04d}" / "trajectory.jsonl"
            if not traj.is_file():
                summary["errors"].append(f"{arm}: missing {traj}")
            else:
                lines = sum(1 for _ in traj.open())
                if lines != ep.get("survival_steps"):
                    summary["errors"].append(
                        f"{arm}: trajectory lines {lines} != survival_steps {ep.get('survival_steps')}")
        entry.update({
            "invocation": run.get("invocation"),
            "memory_backend": run.get("memory_backend"),
            "model": run.get("model"),
            "embedding_name": run.get("embedding_name"),
            "thinking_param_supported": run.get("thinking_param_supported"),
            "crafter_score": metrics.get("crafter_score"),
            "episodes": rows,
        })
    except Exception as exc:
        summary["errors"].append(f"{arm}: {type(exc).__name__}: {exc}")
    summary["arms"][arm] = entry
    print("CA_ARM " + json.dumps({"arm": arm, **entry}, ensure_ascii=False), flush=True)
(out / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print("CA_VALIDATION_SUMMARY " + json.dumps({
    "episodes_per_arm": {k: len(v.get("episodes", [])) for k, v in summary["arms"].items()},
    "errors": summary["errors"],
}, ensure_ascii=False), flush=True)
if summary["errors"]:
    raise SystemExit(1)
PY

printf '[ca] done out=%s\n' "$CA_OUT"
