"""Continue the walking run based on the original fifteen-case evaluation."""
import argparse
import json
import subprocess
import time
from pathlib import Path

directory = Path(__file__).resolve().parent
engine = Path.home() / "microduck-training-studio/engines/official_0151"
case_keys = {(seed, phase) for seed in (42, 43, 44) for phase in ("stand", "forward", "turn_left", "turn_right", "stop")}
thresholds = {
    "lateral": ("mean_absolute_lateral_error_m_s", 0.08),
    "yaw": ("mean_absolute_yaw_error_rad_s", 0.25),
    "forward": ("mean_absolute_forward_error_m_s", 0.08),
}


def read_trials(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    rows = result["trials"]
    if len(rows) != 15 or {(row["seed"], row["phase"]) for row in rows} != case_keys:
        raise ValueError(f"Invalid original test coverage: {path}")
    return rows


def excesses(rows):
    return {
        axis: sum(max(row[metric] / threshold - 1, 0) for row in rows)
        for axis, (metric, threshold) in thresholds.items()
    }


def score(rows):
    return sum(row["passes"] for row in rows), -sum(excesses(rows).values())


def choose_axis(rows):
    if all(row["passes"] for row in rows):
        return None
    if any(row["episode_resets"] or row["minimum_upright_alignment"] < 0.75 for row in rows):
        raise ValueError("Balance regressed. Inspect before tuning motion rewards.")
    if any(not row["passes"] for row in rows if row["phase"] in {"stand", "stop"}):
        raise ValueError("Stand/stop regressed. Inspect before tuning motion rewards.")
    gaps = excesses(rows)
    axis = max(gaps, key=gaps.get)
    if not gaps[axis]:
        raise ValueError("The reports do not identify a speed-tracking failure.")
    return axis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect", type=Path, help="Report the next adjustment without starting training")
    args = parser.parse_args()
    if args.inspect:
        rows = read_trials(args.inspect)
        print(json.dumps({"passed": score(rows)[0], "next_axis": choose_axis(rows), "excesses": excesses(rows)}))
        return
    config = directory / "walk-finetune-linvel5-2080ti.json"
    request = json.loads(config.read_text(encoding="utf-8"))
    run_name = request["run_name"]
    print(f"Waiting for the final 15-case evaluation of {run_name}.", flush=True)
    while True:
        report_paths = list((directory / "exports").glob(f"*_{run_name}/53997/walk.gait-evaluation.json"))
        if report_paths:
            final_report = sorted(report_paths)[-1]
            try:
                final_rows = read_trials(final_report)
            except json.JSONDecodeError:
                time.sleep(5)
                continue
            break
        watcher = subprocess.run(
            ["pgrep", "-f", r"[b]ash .*verify-walk-checkpoint\.sh 53997 .*walk-finetune-linvel5-2080ti\.json"],
            stdout=subprocess.DEVNULL,
        )
        if watcher.returncode:
            raise SystemExit("The final evaluation watcher stopped without writing a report.")
        time.sleep(20)

    reports = [(final_report, final_rows)]
    midpoint = final_report.parent.parent / "53000/walk.gait-evaluation.json"
    if midpoint.is_file():
        reports.append((midpoint, read_trials(midpoint)))
    report, rows = max(reports, key=lambda item: score(item[1]))
    axis = choose_axis(rows)
    if axis is None:
        print(f"All 15 tests passed: {report.parent / 'walk.zip'}", flush=True)
        return

    index = int(report.parent.name)
    checkpoint = engine / "logs/rsl_rl/velocity" / report.parent.parent.name / f"model_{index}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    request.update(
        run_name=f"own_hd1910_flat_walk_{axis}_targeted_2080ti",
        checkpoint=str(checkpoint),
        iterations=1200,
    )
    command = ["bash", directory / "run-walk-training.sh"]
    filename = directory / f"walk-finetune-{axis}-targeted-2080ti.json"
    command.append(filename)
    if axis == "yaw":
        request["reward_weights"]["track_angular_velocity"] = 3.0
    elif axis == "forward":
        request["reward_weights"]["track_linear_velocity"] = 6.0
    else:
        request["lateral_tracking_penalty"] = 12.0
        command.append(directory / "lateral_finetune.py")

    with filename.open("x", encoding="utf-8") as output:
        json.dump(request, output, indent=2)
    print(f"Best checkpoint: {index} with {score(rows)[0]}/15. Targeting {axis}.", flush=True)
    subprocess.run(command, check=True)
    subprocess.run(
        ["bash", directory / "verify-walk-checkpoint.sh", str(index + request["iterations"] - 1), filename],
        check=True,
    )


if __name__ == "__main__":
    main()
