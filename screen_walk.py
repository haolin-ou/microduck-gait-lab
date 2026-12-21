"""Train short independent continuations and recheck qualifying packages."""
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENGINE = Path.home() / "microduck-training-studio/engines/official_0151"
PY = ENGINE / ".venv/bin/python"


def evaluate(request, model, flat_done=False):
    scores = []
    for flag, suffix in [("", "gait"), ("--strong-push", "strong-push"), ("--push-test", "push")]:
        if flag or not flat_done:
            subprocess.run([PY, ROOT / "evaluate-walk.py", *flag.split(), "--request", request,
                            "--onnx", model], check=True, cwd=ENGINE, stdout=subprocess.DEVNULL,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2"))
        rows = json.loads(model.with_suffix(f".{suffix}-evaluation.json").read_text())["trials"]
        if len(rows) != 15:
            raise ValueError("Incomplete report")
        scores.append(sum(r["passes"] for r in rows))
        if scores[-1] < 15:
            break
    print(model.parent, scores, flush=True)
    return scores == [15]*3


def train(request):
    cfg = json.loads(request.read_text())
    index = int(Path(cfg["checkpoint"]).stem.split("_")[-1]) + cfg["iterations"] - 1
    runner = "mae_finetune.py" if "tracking_cost" in cfg else "lateral_finetune.py"
    if "yaw_progress_weight" in cfg:
        runner = "progress_finetune.py"
    if "recovery_weight" in cfg:
        runner = "pulse_finetune.py"
    if "anchor_weight" in cfg:
        runner = "anchor_finetune.py"
    if "reversal_fraction" in cfg:
        runner = "transition_finetune.py"
    if "worst_tracking_weight" in cfg:
        runner = "worst_finetune.py"
    if "surge_weight" in cfg:
        runner = "surge_finetune.py"
    if "turn_stall_weight" in cfg:
        runner = "stall_finetune.py"
    if "exploration_factor" in cfg:
        runner = "quiet_finetune.py"
    subprocess.run(["bash", ROOT / "run-walk-training.sh", request, ROOT / runner],
                   check=True, stdout=subprocess.DEVNULL)
    return check_index(request, index)


def check_index(request, index):
    cfg = json.loads(request.read_text())
    subprocess.run(["bash", ROOT / "verify-walk-checkpoint.sh", str(index), request],
                   check=True, stdout=subprocess.DEVNULL)
    run, = (ROOT / "exports").glob("*_" + cfg["run_name"])
    model = run / str(index) / "walk.onnx"
    if not evaluate(request, model, True):
        return False
    copy = model.parent / "recheck/policy.onnx"
    copy.parent.mkdir()
    with zipfile.ZipFile(model.with_suffix(".zip")) as archive:
        copy.write_bytes(archive.read("policy.onnx"))
    if copy.read_bytes() != model.read_bytes():
        raise ValueError("ONNX mismatch")
    print(hashlib.sha256(copy.read_bytes()).hexdigest(), flush=True)
    return evaluate(request, copy)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        if train(Path(path).resolve()):
            print("Double pass", path, flush=True)
            break
