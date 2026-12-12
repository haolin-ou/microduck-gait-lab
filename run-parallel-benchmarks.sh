#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "$0")" && pwd)
studio_dir="$project_dir/../Microduck-kissqy/microduck-hd1910/training-console"
engine_dir="$HOME/microduck-training-studio/engines/official_0151"
uv_bin="$HOME/.local/bin/uv"
export PYTHONPATH="$studio_dir"
export WANDB_MODE=disabled
cd "$engine_dir"
test "$(git rev-parse HEAD)" = 8d0db74916a4f833d1d9b95d6a1d7f4d13b9d5ec

echo 'Waiting for the 1024-environment benchmark to finish.'
while pgrep -f '[p]ython -u -m training.runtime_adapter .*/benchmark-2080ti.json' >/dev/null; do
  sleep 5
done
grep -q 'Learning iteration 59/60' "$project_dir/benchmark.local.log"

for envs in 2048 4096; do
  echo "Benchmarking $envs environments."
  log="$project_dir/benchmark-$envs.local.log"
  gpu="$project_dir/benchmark-$envs-gpu.local.log"
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits --loop=2 >"$gpu" &
  monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true' EXIT
  if "$uv_bin" run --frozen --no-sync python -u -m training.runtime_adapter "$project_dir/benchmark-$envs-2080ti.json" >"$log" 2>&1; then
    grep 'Iteration time:' "$log" | tail -5
    echo "Benchmark $envs complete."
  else
    echo "Benchmark $envs failed. See $log"
    tail -8 "$log" | cut -c1-200
  fi
  kill "$monitor" 2>/dev/null || true
  wait "$monitor" 2>/dev/null || true
  trap - EXIT
done