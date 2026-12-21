"""Screen completed snapshots concurrently with a long continuation."""
from pathlib import Path
import json
import subprocess
import sys
import time
import zipfile

from screen_walk import ENGINE, ROOT, check_index
from robust_queue import sweep


def milestones(start, iterations):
    last = start + iterations - 1
    return [*range((start // 1000 + 1) * 1000, last, 1000), last]


def train_series(request):
    cfg = json.loads(request.read_text())
    name = cfg["run_name"]
    runs = ENGINE / "logs/rsl_rl/velocity"
    if any(runs.glob("*_" + name)) or any((ROOT / "exports").glob("*_" + name)):
        raise FileExistsError(name)
    start = int(Path(cfg["checkpoint"]).stem.split("_")[-1])
    indices = milestones(start, cfg["iterations"])
    print(name, indices, flush=True)
    proc = subprocess.Popen(["bash", ROOT / "run-walk-training.sh", request, ROOT / "quiet_finetune.py"],
                            stdout=subprocess.DEVNULL)
    try:
        for index in indices:
            while True:
                found = list(runs.glob("*_" + name))
                if len(found) == 1:
                    model = found[0] / f"model_{index}.pt"
                    if zipfile.is_zipfile(model) and time.time() - model.stat().st_mtime > 5:
                        break
                if proc.poll() is not None:
                    if proc.returncode or len(found) != 1 or not zipfile.is_zipfile(model):
                        raise RuntimeError(f"Training ended before {index}, exit {proc.returncode}")
                time.sleep(12)
            folder = ROOT / "exports" / found[0].name / str(index)
            print("Screen", folder, flush=True)
            if check_index(request, index) and sweep(request, folder):
                return True
    finally:
        if proc.wait():
            raise RuntimeError(f"Training exited with {proc.returncode}")
    return False


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if train_series(Path(arg).resolve()):
            break
