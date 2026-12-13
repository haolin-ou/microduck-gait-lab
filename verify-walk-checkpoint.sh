#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "$0")" && pwd)
engine="$HOME/microduck-training-studio/engines/official_0151"
request_path=$(realpath -e -- "${2:-$project_dir/walk-training-2080ti.json}")
project_name=$("$engine/.venv/bin/python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_name"])' "$request_path")
iteration=${1:?Pass the checkpoint iteration}
[[ "$iteration" =~ ^[0-9]+$ ]] && (( iteration >= 1000 ))
export PYTHONPATH="$project_dir/../Microduck-kissqy/microduck-hd1910/training-console"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=2
export WANDB_MODE=disabled
cd "$engine"

run=$(grep -F 'Logging experiment in directory: logs/rsl_rl/velocity/' "$project_dir/walk-training.local.log" | grep -F "_$project_name" | tail -1 | sed 's/^.*directory: //')
[[ "$run" = logs/rsl_rl/velocity/*_"$project_name" ]]
checkpoint="$run/model_$iteration.pt"
echo "Waiting for $checkpoint."
until "$engine/.venv/bin/python" -c 'import sys,zipfile; sys.exit(not zipfile.is_zipfile(sys.argv[1]))' "$checkpoint"; do
  if ! pgrep -f "[p]ython -u -m training.runtime_adapter .*'$request_path'|[p]ython -u -m training.runtime_adapter .*$request_path" >/dev/null; then
    echo "Training ended before checkpoint $iteration was written." >&2
    exit 1
  fi
  sleep 20
done
nice -n 10 "$engine/.venv/bin/python" -u "$project_dir/export-walk-checkpoint.py" --checkpoint "$iteration" --request "$request_path"
nice -n 10 "$engine/.venv/bin/python" -u "$project_dir/evaluate-walk.py" --request "$request_path" --onnx "$project_dir/exports/${run##*/}/$iteration/walk.onnx"