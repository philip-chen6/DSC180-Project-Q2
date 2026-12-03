#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source "${Q2_VENV:-$HOME/venvs/dsc180a-q2}/bin/activate"
source scripts/activate-gpu.sh
export VLLM_CACHE_ROOT="${VIRTUAL_ENV}/vllm-cache"
local_dir=benchmarks/q2-prelim/local
output_dir="$local_dir/nvfp4-followup"
mkdir -p "$output_dir"
tag="$1"
shift
set +e
flock --nonblock "$local_dir/gpu.lock" timeout --kill-after=45s "${Q2_RUN_SECONDS:-10800}" \
    python -u benchmarks/q2-prelim/followup.py run "$tag" "$@" 2>&1 | tee "$output_dir/$tag.log"
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > "$output_dir/$tag.exit"
exit "$status"
