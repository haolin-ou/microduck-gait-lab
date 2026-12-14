"""Check published packages and the complete paired CPU evaluations."""
import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path
from zipfile import ZipFile

PHASES = dict(stand=[0, 0, 0], forward=[.2, 0, 0], turn_left=[0, 0, .6],
              turn_right=[0, 0, -.6], stop=[0, 0, 0])
SEEDS = (42, 43, 44)


def require(ok, context):
    if not ok:
        raise ValueError(context)


def check_row(row, pulse):
    require(row["command"] == PHASES[row["phase"]], "wrong command")
    require(row["passes"] is True and row["episode_resets"] == 0, "failed trial")
    for name, limit in (("forward_error_m_s", .08), ("lateral_error_m_s", .08),
                        ("yaw_error_rad_s", .25)):
        require(0 <= row["mean_absolute_" + name] <= limit, name)
    require(.75 <= row["minimum_upright_alignment"] <= 1.00001, "upright")
    if pulse is None:
        require("push_axis" not in row, "unexpected push")
    else:
        require((row["push_axis"], row["velocity_delta_m_s"], row["push_time_s"]) == pulse,
                "incorrect pulse")
        require(.75 <= row["minimum_alignment_since_push"] <= 1.00001, "push alignment")


def audit(folder, extended=False):
    with ZipFile(folder / "walk.zip") as package:
        require(package.testzip() is None, "archive CRC")
        model = package.read("policy.onnx")
        require(package.getinfo("checkpoint.pt").file_size > 0, "empty checkpoint")
    sha = hashlib.sha256(model).hexdigest()
    for base in (folder / "walk", folder / "recheck/policy"):
        onnx = base.with_suffix(".onnx")
        require(onnx.read_bytes() == model, "policy mismatch")
        for name, speed in (("gait", 0), ("push", .25), ("strong-push", .4)):
            data = json.loads(base.with_suffix(f".{name}-evaluation.json").read_text())
            require(data["model"] == onnx.name and data["passes"] is True, name)
            if speed:
                require(data["startup_seed"] == 42, "startup seed")
            for row, (seed, phase) in zip(data["trials"], product(SEEDS, PHASES), strict=True):
                require((row["seed"], row["phase"]) == (seed, phase), "bad coverage")
                pulses = {42: ("y", speed, .5), 43: ("y", -speed, .5), 44: ("x", speed, .5)}
                check_row(row, pulses[seed] if speed else None)
            print(onnx.name, name, "15/15")
    if extended:
        data = json.loads((folder / "walk.sweep.json").read_text())
        require(data["sha256"] == sha and data["passes"] is True and data["passed"] == 360,
                "wrong sweep")
        cases = product("xy", (-.4, -.25, .25, .4), (.5, 1., 1.5), SEEDS, PHASES)
        for row, (axis, delta, time, seed, phase) in zip(data["trials"], cases, strict=True):
            require((row["seed"], row["phase"]) == (seed, phase), "bad sweep coverage")
            check_row(row, (axis, delta, time))
            require(math.isfinite(row["peak_tilt_deg"]), "invalid tilt")
            recovery = row["recovery_s"]
            require(recovery is None or 0 < recovery <= 3 - time + 1e-6, "invalid recovery")
        print("sweep 360/360")
    print("SHA256", sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    audit(args.folder, args.extended)
