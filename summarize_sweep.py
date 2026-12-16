"""Recompute the full sweep, including failed cases, for candidate comparisons."""
import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from audit_walk import PHASES, SEEDS, require


def summarize(folder):
    report = json.loads((folder / "walk.sweep.json").read_text())
    with ZipFile(folder / "walk.zip") as archive:
        require(archive.testzip() is None, "zip CRC")
        sha = hashlib.sha256(archive.read("policy.onnx")).hexdigest()
    require(report["sha256"] == sha, "wrong archive")
    cases = product("xy", (-.4, -.25, .25, .4), (.5, 1., 1.5), SEEDS, PHASES)
    rows = report["trials"]
    for row, case in zip(rows, cases, strict=True):
        axis, delta, time, seed, phase = case
        require((row["push_axis"], row["velocity_delta_m_s"], row["push_time_s"],
                 row["seed"], row["phase"]) == case, "coverage")
        require(row["command"] == PHASES[phase], "command")
        errors = [row["mean_absolute_" + key] for key in
                  ("forward_error_m_s", "lateral_error_m_s", "yaw_error_rad_s")]
        angles = [row["minimum_alignment_since_push"], row["minimum_upright_alignment"]]
        require(all(math.isfinite(x) and x >= 0 for x in errors), "invalid error")
        require(all(-1.00001 <= x <= 1.00001 for x in angles), "alignment")
        require(type(row["episode_resets"]) is int and row["episode_resets"] >= 0, "reset count")
        passed = (row["episode_resets"] == 0 and min(angles) >= .75
                  and max(errors[:2]) <= .08 and errors[2] <= .25)
        require(row["passes"] is passed, "wrong outcome")
        peak = math.degrees(math.acos(max(-1., min(1., angles[0]))))
        require(abs(peak - row["peak_tilt_deg"]) < 1e-6, "incorrect tilt")
        recovery = row["recovery_s"]
        require(recovery is None or 0 < recovery <= 3 - time + 1e-6, "recovery")
    total = sum(r["passes"] for r in rows)
    require(total == report["passed"] and report["passes"] is (total == 360), "aggregate")
    times = [r["recovery_s"] for r in rows if r["recovery_s"] is not None]
    print(folder, sha, total, "/360", "resets", sum(r["episode_resets"] for r in rows))
    print("peak", max(r["peak_tilt_deg"] for r in rows), "recoveries", len(times),
          "mean", mean(times) if times else None, "max", max(times, default=None))
    for speed in (.25, .4):
        print(speed, [sum(r["passes"] for r in rows if abs(r["velocity_delta_m_s"]) == speed
                          and r["push_time_s"] == t) for t in (.5, 1., 1.5)])
    print({phase: sum(r["passes"] for r in rows if r["phase"] == phase) for phase in PHASES})
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    for folder in parser.parse_args().folders:
        summarize(folder)
