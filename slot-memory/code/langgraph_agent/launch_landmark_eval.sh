#!/usr/bin/env bash
# Evaluation only. This script does not start or submit any job.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${LANDMARK_URL:?Set the OpenAI-compatible endpoint base URL including /v1}"
: "${LANDMARK_MODEL:?Set the served model id}"
: "${LANDMARK_CHECKPOINT:?Set the actual frozen checkpoint revision}"
: "${LANDMARK_OUT:?Set a dedicated, persistent result directory}"
export LANDMARK_URL PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON_BIN:-python3}" -m langgraph_agent.landmark_eval maze \
  --out "$LANDMARK_OUT" --endpoint-model "$LANDMARK_MODEL" --checkpoint "$LANDMARK_CHECKPOINT" \
  --backend "${LANDMARK_BACKEND:-vllm}" --device "${LANDMARK_DEVICE:-cpu}" \
  --writer vlm --actors none text rag graph context random slot_0 slot_64 oracle wrong \
  --seeds 41001 --levels L1 L2 --episodes 16 --updates 0 64 --pairs 2 "$@"
