#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "$0")" && pwd)
studio_dir="$project_dir/../Microduck-kissqy/microduck-hd1910/training-console"
engine_dir="$HOME/microduck-training-studio/engines/official_0151"
revision=8d0db74916a4f833d1d9b95d6a1d7f4d13b9d5ec
uv_bin=${UV_BIN:-"$HOME/.local/bin/uv"}

cd "$engine_dir"
test "$(git rev-parse HEAD)" = "$revision"
"$uv_bin" sync --frozen --python 3.12
export PYTHONPATH="$studio_dir"
export WANDB_MODE=disabled
"$uv_bin" run --frozen --no-sync python -u -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print("CUDA device:", torch.cuda.get_device_name()); print("CUDA probe:", torch.ones(1, device="cuda").item())'
"$uv_bin" run --frozen --no-sync python -u -m training.runtime_adapter "$project_dir/smoke-2080ti.json"

if [[ -f "$project_dir/benchmark-2080ti.json" ]]; then
  "$uv_bin" run --frozen --no-sync python -u -m training.runtime_adapter "$project_dir/benchmark-2080ti.json" 2>&1 | tee "$project_dir/benchmark.local.log"
fi
