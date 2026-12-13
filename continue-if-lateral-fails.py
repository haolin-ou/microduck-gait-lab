"""Start the pre-validated lateral trial only when the current run still misses that gate."""
import json
import subprocess
import time
from pathlib import Path

directory = Path(__file__).resolve().parent
engine = Path.home() / "microduck-training-studio/engines/official_0151"
previous_request = directory / "walk-finetune-linvel5-2080ti.json"
request = json.loads(previous_request.read_text(encoding="utf-8"))
run_name = request["run_name"]
previous_index = 53997
phase_keys = {(seed, phase) for seed in (42, 43, 44) for phase in ("stand", "forward", "turn_left", "turn_right", "stop")}
print(f"Waiting for the original 15-case evaluation of {run_name}, checkpoint {previous_index}.", flush=True)
while True:
    candidates = sorted((directory / "exports").glob(f"*_{run_name}/{previous_index}/walk.gait-evaluation.json"))
    if candidates:
        report = candidates[-1]
        try:
            result = json.loads(report.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            time.sleep(5)
            continue
        break
    watcher = subprocess.run(
        ["pgrep", "-f", r"[b]ash .*verify-walk-checkpoint\.sh 53997 .*walk-finetune-linvel5-2080ti\.json"],
        stdout=subprocess.DEVNULL,
    )
    if watcher.returncode:
        raise SystemExit("The expected evaluation watcher ended without a complete result.")
    time.sleep(20)

trials = result["trials"]
if len(trials) != 15 or {(row["seed"], row["phase"]) for row in trials} != phase_keys:
    raise SystemExit("Evaluation did not cover the original tests.")
if result["passes"] and all(row["passes"] for row in trials):
    print(f"All 15 cases passed. Retained {report.parent / 'walk.zip'}.", flush=True)
    raise SystemExit(0)
failed = [row for row in trials if not row["passes"]]
if not any(row["mean_absolute_lateral_error_m_s"] > 0.08 for row in failed):
    raise SystemExit("The remaining failures require a different training adjustment.")
if any(row["episode_resets"] > 0 for row in trials) or any(
    not row["passes"] for row in trials if row["phase"] in {"stand", "stop"}
):
    raise SystemExit("This checkpoint regressed on balance or stopping; inspect before continuing.")
checkpoint = engine / "logs/rsl_rl/velocity" / report.parent.parent.name / f"model_{previous_index}.pt"
if not checkpoint.is_file():
    raise SystemExit(f"The original checkpoint is unavailable: {checkpoint}")
request.update(
    run_name="own_hd1910_flat_walk_lateral12_2080ti",
    checkpoint=str(checkpoint),
    iterations=2000,
    lateral_tracking_penalty=12.0,
)
next_request = directory / "walk-finetune-lateral12-2080ti.json"
with next_request.open("x", encoding="utf-8") as output:
    json.dump(request, output, indent=2)
print(f"{15 - len(failed)}/15 passed. Starting lateral-only continuation from {checkpoint.name}.", flush=True)
subprocess.run(
    ["bash", directory / "run-walk-training.sh", next_request, directory / "lateral_finetune.py"],
    check=True,
)
subprocess.run(
    ["bash", directory / "verify-walk-checkpoint.sh", str(previous_index + request["iterations"] - 1), next_request],
    check=True,
)