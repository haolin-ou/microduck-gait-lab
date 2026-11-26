# Penguin-inspired gait — recovered experiment

This is a separate simulation/controller experiment, not the user's hardware policy-test video and not an RL training result.

`historical/duck_gait.py` implements mirrored low foot trajectories, inverse kinematics, torque-limited joint control and gradual starts/stops. `duck_posture.py` holds a low joint pose. Parameters in `historical/poses/penguin.json` are period 0.65 s, foot travel 0.020 m, lift 0.006 m, hip sway 0.30 rad and ramp 1.5 s.

Snapshots were extracted from historical file-write records. They are **not a coherent final checkout**; some recorded commands exited nonzero, and subsequent incremental edits have not all been recovered. The manifest preserves per-file timestamps and exit status. These are evidence timestamps, not fabricated commit dates.

The archived README reports 60 s / about 1.54 m, trunk-origin height 8.67–9.00 cm, and stopping distance about 1.66 cm. Those are **unverified historical narrative claims**: the referenced `artifacts/verification.json` and penguin walk GIF are absent. Do not use them as freshly measured results or physical robot performance.

Missing: original `D:/Microduck`, `duck_viewer.py`, `duck_controls.py`, `duck_tempo.py`, pinned vendor assets/policies and final integration changes. The old setup recovery tests currently fail; the original source is retained without silently repairing history.

Run `python -B tools/audit.py` from the repository root for the supported offline audit. Full simulator execution remains unverified and is not advertised as one-command reproducible.
