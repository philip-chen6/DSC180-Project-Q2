#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "${Q2_VENV:-/home/philip/venvs/dsc180a-q2}/bin/activate"
source scripts/activate-gpu.sh
export VLLM_BATCH_INVARIANT=0
export VLLM_CACHE_ROOT="${VIRTUAL_ENV}/vllm-cache"
mkdir -p benchmarks/q2-prelim/local
tag="$1"
shift
set +e
flock --nonblock benchmarks/q2-prelim/local/gpu.lock \
    python -u benchmarks/q2-prelim/measure.py "$tag" "$@" 2>&1 | tee "benchmarks/q2-prelim/local/$tag.log"
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > "benchmarks/q2-prelim/local/$tag.exit"
exit "$status"
