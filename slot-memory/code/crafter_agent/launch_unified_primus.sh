#!/usr/bin/env bash
# Primus entry for validating the unified Crafter agent v2 framework.
# Serves one frozen VLM with vLLM on one local GPU and runs import preflight,
# pytest, the documented mock matrix, and real unified arms against the service.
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
CA_OUT="$CA_SAVE/crafter_unified_validate/$CA_MODEL_TAG-$CA_RUN_STAMP"
CA_SEEDS="${CA_SEEDS:-100}"
CA_EPISODES="${CA_EPISODES:-2}"
CA_STEPS="${CA_STEPS:-6}"
CA_PORT="${CA_PORT:-8000}"
CA_GPU_MEM="${CA_GPU_MEM:-0.70}"
CA_MAX_MODEL_LEN="${CA_MAX_MODEL_LEN:-8192}"
CA_MAX_NUM_SEQS="${CA_MAX_NUM_SEQS:-8}"
CA_ENFORCE_EAGER="${CA_ENFORCE_EAGER:-1}"
CA_VLLM_WAIT_ITERS="${CA_VLLM_WAIT_ITERS:-360}"
CA_ARM_TIMEOUT_S="${CA_ARM_TIMEOUT_S:-1800}"
CA_PREFLIGHT_TIMEOUT_S="${CA_PREFLIGHT_TIMEOUT_S:-600}"
CA_MOCK_TIMEOUT_S="${CA_MOCK_TIMEOUT_S:-1800}"
CA_ARMS="${CA_ARMS:-none_auto slot_auto slot_react mem0_auto slot_auto_think}"
CA_HF_ENDPOINT="${CA_HF_ENDPOINT:-https://hf-mirror.com}"
CA_VLLM_PID=""

if [[ ! "$CA_STEPS" =~ ^[0-9]+$ ]] || (( CA_STEPS < 1 )); then
  printf 'FATAL: CA_STEPS must be a positive integer\n'
  exit 2
fi
if [[ ! "$CA_EPISODES" =~ ^[0-9]+$ ]] || (( CA_EPISODES < 1 )); then
  printf 'FATAL: CA_EPISODES must be a positive integer\n'
  exit 2
fi
if [[ ! "$CA_PORT" =~ ^[0-9]+$ ]]; then
  printf 'FATAL: CA_PORT must be numeric\n'
  exit 2
fi

mkdir -p "$CA_OUT/arms"
exec > >(tee -a "$CA_OUT/launch.log") 2>&1
trap 'status=$?; if [[ -n "$CA_VLLM_PID" ]]; then kill "$CA_VLLM_PID" 2>/dev/null || true; fi; printf "FATAL: crafter unified launcher failed at line %s (exit %s)\n" "$LINENO" "$status"; exit "$status"' ERR
trap 'if [[ -n "$CA_VLLM_PID" ]]; then kill "$CA_VLLM_PID" 2>/dev/null || true; wait "$CA_VLLM_PID" 2>/dev/null || true; fi' EXIT

printf '[ca] unified v2 model=%s served=%s tag=%s seeds=[%s] episodes=%s steps=%s arms=[%s] out=%s code=%s\n' \
  "$CA_MODEL_PATH" "$CA_SERVED" "$CA_MODEL_TAG" "$CA_SEEDS" "$CA_EPISODES" "$CA_STEPS" "$CA_ARMS" "$CA_OUT" "$CA_CODE"
test -s "$CA_MODEL_PATH/config.json" || { printf 'FATAL: model config missing: %s\n' "$CA_MODEL_PATH"; exit 2; }
nvidia-smi -L || { printf 'FATAL: GPU unavailable\n'; exit 2; }
command -v vllm || { printf 'FATAL: vllm CLI not on PATH\n'; exit 2; }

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

export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false \
  VLLM_GDN_PREFILL_BACKEND=triton MAX_JOBS=4 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_ENDPOINT="$CA_HF_ENDPOINT" HF_HOME="${CA_HF_HOME:-/tmp/hf_cache}"
cd "$CA_CODE"

printf '[ca] validating imports, MiniLM embedder and model tokenizer\n'
CA_MODEL_PATH="$CA_MODEL_PATH" timeout --kill-after=10s "$CA_PREFLIGHT_TIMEOUT_S" python - <<'PY'
import os
from transformers import AutoTokenizer
import crafter, pydantic, yaml, networkx, PIL, numpy, scipy, httpx, torch
import pyglet
pyglet.options['headless'] = True
from crafter_agent.src.memory.embedder import build_embedder
from vlm_miniworld_lora_ppo import nav_prompts
import crafter_agent.unified
from crafter_vlm_memory.vlm.client import OpenAICompatibleClient
embedder = build_embedder('all-MiniLM-L6-v2')
tokenizer = AutoTokenizer.from_pretrained(os.environ['CA_MODEL_PATH'], local_files_only=True)
print('[ca] imports ok', crafter.__file__, 'embed width', embedder.width,
      'tokenizer', type(tokenizer).__name__, flush=True)
PY

printf '[ca] running pytest crafter_agent/tests crafter_vlm_memory/tests\n'
rm -rf "$CA_OUT/_pytest"
env -u PRIMUS_SAVE_CHECKPOINT_DIR timeout --kill-after=10s "$CA_PREFLIGHT_TIMEOUT_S" \
  python -m pytest -q crafter_agent/tests crafter_vlm_memory/tests --basetemp "$CA_OUT/_pytest"

printf '[ca] running mock matrix preflight\n'
rm -rf "$CA_OUT/_mock_matrix"
timeout --kill-after=10s "$CA_MOCK_TIMEOUT_S" \
  python -u -m crafter_agent.unified --mock --matrix all --seeds 100 101 --episodes 4 --steps 4 --workers 2 \
  --output "$CA_OUT/_mock_matrix"
test -s "$CA_OUT/_mock_matrix/contrasts.json" || { printf 'FATAL: mock matrix contrasts missing\n'; exit 1; }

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
export VLM_TOKENIZER="$CA_MODEL_PATH"
export VLM_API_KEY="${VLM_API_KEY:-EMPTY}"

for ARM in $CA_ARMS; do
  ARM_OUT="$CA_OUT/arms/$ARM"
  rm -rf "$ARM_OUT"
  case "$ARM" in
    none_auto) ARM_ARGS=(--arm none --mode auto_inject --no-thinking) ;;
    slot_auto) ARM_ARGS=(--arm slot_memory --mode auto_inject --no-thinking) ;;
    slot_react) ARM_ARGS=(--arm slot_memory --mode react --no-thinking) ;;
    slot_auto_think) ARM_ARGS=(--arm slot_memory --mode auto_inject --thinking) ;;
    slot_react_think) ARM_ARGS=(--arm slot_memory --mode react --thinking) ;;
    mem0_auto) ARM_ARGS=(--arm mem0 --mode auto_inject --no-thinking) ;;
    incontext_rag_auto) ARM_ARGS=(--arm incontext_rag --mode auto_inject --no-thinking) ;;
    memorybank_auto) ARM_ARGS=(--arm memorybank --mode auto_inject --no-thinking) ;;
    hipporag_auto) ARM_ARGS=(--arm hipporag --mode auto_inject --no-thinking) ;;
    reflexion_auto) ARM_ARGS=(--arm reflexion --mode auto_inject --no-thinking) ;;
    *)
      printf '[ca] unknown arm %s\n' "$ARM"
      echo 2 > "$CA_OUT/arms/$ARM.rc"
      continue ;;
  esac
  printf '[ca] running arm=%s\n' "$ARM"
  CA_RC=0
  if ! timeout --kill-after=10s "$CA_ARM_TIMEOUT_S" \
      python -u -m crafter_agent.unified "${ARM_ARGS[@]}" \
      --seeds $CA_SEEDS --episodes "$CA_EPISODES" --steps "$CA_STEPS" --output "$ARM_OUT"; then
    CA_RC=1
  fi
  echo "$CA_RC" > "$CA_OUT/arms/$ARM.rc"
  printf '[ca] arm=%s rc=%s\n' "$ARM" "$CA_RC"
done

python - "$CA_OUT" "$CA_ARMS" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
arms = sys.argv[2].split()
summary = {"arms": {}, "errors": []}
keys = ("seed", "episode_id", "survival_steps", "dead", "unlocked_count", "unlocked_names",
        "crafter_score", "parse_error_rate", "decision_parse_error_rate",
        "perception_parse_error_rate", "invalid_action_rate", "avg_memory_tokens",
        "tool_call_rate", "tool_attempts", "tool_calls", "tool_evidence_returns",
        "actor", "memory", "writer", "wall_seconds")
for arm in arms:
    root = out / "arms" / arm
    entry = {"dir": str(root)}
    if not root.is_dir():
        summary["errors"].append(f"{arm}: output dir missing")
        summary["arms"][arm] = entry
        continue
    rc_file = out / "arms" / f"{arm}.rc"
    rc = rc_file.read_text().strip() if rc_file.is_file() else "missing"
    entry["rc"] = rc
    if rc != "0":
        summary["errors"].append(f"{arm}: nonzero rc={rc}")
    try:
        run = json.loads((root / "run.json").read_text())
        summary_data = json.loads((root / "summary.json").read_text())
        episodes = summary_data.get("episodes", [])
        if not episodes:
            summary["errors"].append(f"{arm}: no episodes")
        rows = []
        for ep in episodes:
            rows.append({k: ep.get(k) for k in keys})
            seed = ep.get("seed")
            episode_id = ep.get("episode_id", 0)
            ep_dir = root / f"seed-{seed}" / f"episode-{episode_id:02d}"
            traj = ep_dir / "trajectory.jsonl"
            audit = ep_dir / "audit.json"
            if not traj.is_file():
                summary["errors"].append(f"{arm}: missing {traj}")
            else:
                traj_text = traj.read_text()
                lines = len(traj_text.splitlines())
                if lines != ep.get("survival_steps"):
                    summary["errors"].append(
                        f"{arm}: trajectory lines {lines} != survival_steps {ep.get('survival_steps')}")
                if "player_pos" in traj_text:
                    summary["errors"].append(f"{arm}: player_pos leaked into {traj}")
            if not audit.is_file():
                summary["errors"].append(f"{arm}: missing {audit}")
            elif "player_pos" not in audit.read_text():
                summary["errors"].append(f"{arm}: audit lacks player_pos {audit}")
        expected = len(run.get("experiment", {}).get("seeds", [])) * run.get("experiment", {}).get("episodes_per_seed", 0)
        if expected and len(episodes) != expected:
            summary["errors"].append(f"{arm}: episodes {len(episodes)} != expected {expected}")
        entry.update({
            "experiment": run.get("experiment"),
            "memory_backend": run.get("memory", {}).get("backend"),
            "invocation": run.get("vlm", {}).get("invocation_mode"),
            "enable_thinking": run.get("vlm", {}).get("enable_thinking"),
            "model": run.get("model"),
            "mock": run.get("mock"),
            "thinking_param_supported": run.get("thinking_param_supported"),
            "episodes": rows,
        })
    except Exception as exc:
        summary["errors"].append(f"{arm}: {type(exc).__name__}: {exc}")
    summary["arms"][arm] = entry
    print("CA_ARM " + json.dumps({"arm": arm, **{k: v for k, v in entry.items() if k != "dir"}},
                                 ensure_ascii=False), flush=True)
mock_contrasts = out / "_mock_matrix" / "contrasts.json"
if not mock_contrasts.is_file():
    summary["errors"].append("mock_matrix: contrasts.json missing")
else:
    summary["mock_contrasts_rows"] = len(json.loads(mock_contrasts.read_text()))
(out / "validation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print("CA_VALIDATION_SUMMARY " + json.dumps({
    "episodes_per_arm": {k: len(v.get("episodes", [])) for k, v in summary["arms"].items()},
    "mock_contrasts_rows": summary.get("mock_contrasts_rows"),
    "errors": summary["errors"],
}, ensure_ascii=False), flush=True)
if summary["errors"]:
    raise SystemExit(1)
PY

printf '[ca] done out=%s\n' "$CA_OUT"
