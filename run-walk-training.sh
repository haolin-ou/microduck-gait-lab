#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "$0")" && pwd)
studio_dir="$project_dir/../Microduck-kissqy/microduck-hd1910/training-console"
engine_dir="$HOME/microduck-training-studio/engines/official_0151"
uv_bin="$HOME/.local/bin/uv"
request=$(realpath -e -- "${1:?Provide a training request JSON path}")
export PYTHONPATH="$studio_dir"
export WANDB_MODE=disabled

cd "$engine_dir"
test "$(git rev-parse HEAD)" = 8d0db74916a4f833d1d9b95d6a1d7f4d13b9d5ec
exec 9>"$project_dir/training.local.lock"
if ! flock -n 9; then
  echo 'A formal training run is already using this training directory.' >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if [[ $# -ge 2 ]]; then
  runner=$(realpath -e -- "$2")
  "$uv_bin" run --frozen --no-sync python -u "$runner" "$request" 2>&1 | tee -a "$project_dir/walk-training.local.log"
else
  "$uv_bin" run --frozen --no-sync python -u -m training.runtime_adapter "$request" 2>&1 | tee -a "$project_dir/walk-training.local.log"
fi