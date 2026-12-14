"""Run all four-direction, three-timing push cases with the original CPU evaluator."""
import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from math import acos, degrees
from pathlib import Path
from statistics import mean

CASES = tuple(product(("x", "y"), (-.4, -.25, .25, .4), (.5, 1., 1.5)))


def recovery_seconds(errors, dt):
    """First elapsed time when a full 200 ms window meets tracking and tilt limits."""
    size = round(.2 / dt)
    for end in range(size, len(errors) + 1):
        x, y, yaw, alignment = zip(*errors[end-size:end])
        if max(mean(x), mean(y)) <= .08 and mean(yaw) <= .25 and min(alignment) >= .98:
            return end * dt
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    model = args.onnx.resolve()
    fingerprint = hashlib.sha256(model.read_bytes()).hexdigest()
    evaluator = Path(__file__).with_name("evaluate-walk.py")
    phases = ("stand", "forward", "turn_left", "turn_right", "stop")

    def run_case(index):
        axis, delta, time = CASES[index]
        output = model.with_suffix(f".sweep-{index:02d}.json")
        command = [sys.executable, str(evaluator), "--request", str(args.request.resolve()),
                   "--onnx", str(model), "--sweep-case", str(index)]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        rows = json.loads(output.read_text())["trials"]
        if [(r["seed"], r["phase"]) for r in rows] != list(product((42, 43, 44), phases)):
            raise ValueError(f"Incorrect coverage for case {index}")
        for row in rows:
            if (row["push_axis"], row["velocity_delta_m_s"], row["push_time_s"]) != (axis, delta, time):
                raise ValueError(f"Incorrect pulse for case {index}")
            row["peak_tilt_deg"] = degrees(acos(max(-1., min(1., row["minimum_alignment_since_push"]))))
        print(f"Case {index}: {sum(r['passes'] for r in rows)}/15", flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for group in pool.map(run_case, range(len(CASES))) for row in group]
    if hashlib.sha256(model.read_bytes()).hexdigest() != fingerprint:
        raise ValueError("Model changed during evaluation")
    report = {"sha256": fingerprint, "passes": all(row["passes"] for row in rows),
              "passed": sum(row["passes"] for row in rows), "trials": rows}
    output = model.with_suffix(".sweep.json")
    temporary = output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output)
    print(f"{report['passed']}/{len(rows)} passed", flush=True)


if __name__ == "__main__":
    main()
