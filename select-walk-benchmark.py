import csv
import json
import re
from pathlib import Path
from statistics import mean

directory = Path(__file__).resolve().parent
results = []
for envs in (2048, 4096):
    log = directory / f"benchmark-{envs}.local.log"
    gpu = directory / f"benchmark-{envs}-gpu.local.log"
    if not log.exists() or not gpu.exists():
        continue
    log_text = log.read_text(encoding="utf-8", errors="replace")
    rounds = [int(n) for n in re.findall(r"Learning iteration (\d+)/30", log_text)]
    times = [float(n) for n in re.findall(r"Iteration time:\s+([0-9.]+)s", log_text)]
    nan_rate = [float(n) for n in re.findall(r"Episode_Termination/nan_state:\s+([0-9.]+)", log_text)]
    with gpu.open(newline="") as samples:
        memory = [(int(row[2]), int(row[3])) for row in csv.reader(samples) if len(row) == 4]
    if rounds != list(range(30)) or len(times) != len(rounds) or not nan_rate or any(nan_rate) or not memory:
        continue
    peak = max(used for used, _ in memory)
    capacity = min(total for _, total in memory)
    seconds = mean(times[5:])
    results.append({
        "environments": envs,
        "average_seconds_per_iteration": seconds,
        "control_steps_per_second": envs * 24 / seconds,
        "peak_gpu_mib": peak,
        "gpu_capacity_mib": capacity,
        "fits": peak <= capacity * 0.88,
    })
eligible = [result for result in results if result["fits"]]
if not eligible:
    raise SystemExit("No benchmark completed with adequate GPU headroom.")
best = max(eligible, key=lambda result: result["control_steps_per_second"])
envs = best["environments"]
budget = 50_000 * 4096
request = json.loads((directory / "smoke-2080ti.json").read_text(encoding="utf-8"))
request.update(
    run_name=f"own_hd1910_flat_walk_{envs}_2080ti",
    num_envs=envs,
    iterations=(budget + envs - 1) // envs,
)
report = {
    "benchmarks": results,
    "selected_environments": envs,
    "reference_iterations_at_4096_environments": 50_000,
    "requested_iterations": request["iterations"],
    "estimated_training_hours": request["iterations"] * best["average_seconds_per_iteration"] / 3600,
}
(directory / "walk-training-2080ti.json").write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8")
(directory / "walk-benchmark-result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, indent=2), flush=True)