#!/usr/bin/env bash
# Run inside an existing environment with the pinned frozen model already served.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"
: "${STITCHED_V2_DEV_PRIVATE:?Set to the verified handoff dev_private directory}"
: "${STITCHED_V2_OUTPUT:?Set to the persistent output directory}"
: "${STITCHED_V2_ENDPOINT_MODEL:?Set to the served model ID for the pinned checkpoint}"
: "${STITCHED_V2_ENDPOINT_URL:?Set to the compatible endpoint base URL, including /v1}"
export STITCHED_V2_ENDPOINT_URL
export PYTHONDONTWRITEBYTECODE=1
python_bin="${PYTHON_BIN:-python3}"
stage="${1:-p3}"
shift || true
case "$stage" in
    p1|p2|p3) ;;
    *) echo 'Expected p1, p2, or p3' >&2; exit 2 ;;
esac

"$python_bin" -m langgraph_agent.stitched_v2 p0 \
    --dev-private "$STITCHED_V2_DEV_PRIVATE" --output "$STITCHED_V2_OUTPUT"
args=(
    --dev-private "$STITCHED_V2_DEV_PRIVATE" --output "$STITCHED_V2_OUTPUT"
    --mode hybrid --pilot --writer-cache "$STITCHED_V2_OUTPUT/writer-cache"
    --endpoint-env STITCHED_V2_ENDPOINT_URL --endpoint-model "$STITCHED_V2_ENDPOINT_MODEL"
    --backend "${STITCHED_V2_BACKEND:-vllm}"
)
if [[ "$stage" == p2 || "$stage" == p3 ]]; then
    args+=(--device "${STITCHED_V2_DEVICE:-cuda:0}")
fi
if [[ "$stage" == p3 ]]; then
    args+=(--closed-loop)
fi
exec "$python_bin" -m langgraph_agent.stitched_v2 "$stage" "${args[@]}" "$@"
