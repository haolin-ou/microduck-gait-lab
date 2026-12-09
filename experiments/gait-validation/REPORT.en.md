# MicroDuck stock policy and shell validation

We ran the stock XL330 baseline first, then added a 20 g test shell. Both configurations used the same policy, floor, controller settings, and three paired initial angular velocities. Each trial ran for 24 seconds with 2 seconds to settle, 20 seconds with a forward command, and 2 seconds with a stop command. The trunk had a free root joint, with no external supports or imposed poses. The shell was an 88 × 88 × 66 mm five-sided open-bottom box with 2 mm walls and a center at (−6, 0, 14) mm in trunk coordinates. Its five panels participated in collision detection and contributed mass and inertia. Total mass increased from 737.24 g to 757.24 g.

| Configuration | Passed | Forward speed (m/s) | Forward distance (m) | Absolute lateral drift (m) | RMS tilt | Maximum stance slip path (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock baseline | 3/3 | 0.0604–0.0661 | 1.21–1.32 | 0.77–0.89 | 2.29–2.31° | 3.67–4.68 |
| 20 g shell | 3/3 | 0.0578–0.0586 | 1.15–1.17 | 0.52–0.73 | 2.24–2.28° | 5.24–6.41 |

There were no falls across the six trials. Baseline trials had 88–92 support alternations, and shell trials had 72–78. The shell recorded no penetration above 0.5 mm. The shell trials were slightly slower and had more slip, but met the acceptance criteria, with the same policy weights and shell design retained for the correction runs. Tracking of the 0.30 m/s command and straight-line travel were both limited. These results apply only to the tested shell and flat-floor simulation conditions. A production shell and physical robot remain unvalidated.

## Heading correction

With a zero yaw-rate command, mean lateral velocity in body coordinates was only 0.0016–0.0036 m/s. The robot's rightward yaw accounted for most of the lateral drift in world coordinates. Both configurations used the same bounded feedback. During the walking phase, the controller multiplied the shortest angular error from the initial heading by 2 s⁻¹, clipped it to ±0.60 rad/s, and sent it through the policy's existing yaw-rate input. The yaw-rate command was zero during settling and stopping. The model, BAM, ONNX weights, and other command components stayed the same. We chose the parameters with initial condition 0 and held them fixed for the other two paired initial conditions.

| Configuration | Passed | Peak absolute yaw over 24 s | Absolute lateral drift at 24 s (m) | Forward speed (m/s) | Support alternations | Maximum stance slip path (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline, zero yaw rate | 3/3 | 70.14–94.23° | 0.771–0.891 | 0.0604–0.0661 | 88–92 | 3.67–4.68 |
| Shell, zero yaw rate | 3/3 | 59.60–73.29° | 0.514–0.731 | 0.0578–0.0586 | 72–78 | 5.24–6.41 |
| Baseline, heading feedback | 3/3 | 6.49–9.47° | 0.006–0.025 | 0.0139–0.0336 | 14–36 | 5.20–7.90 |
| Shell, heading feedback | 3/3 | 7.88–9.35° | 0.018–0.071 | 0.0285–0.0731 | 31–80 | 5.28–6.60 |

With feedback, all six trials finished the forward phase within 10° of the initial heading and passed the original walking, fall, slip, and interference criteria. The improvement came with a cost. All three corrected baseline trials moved more slowly. Corrected shell speed and support alternations varied substantially across initial conditions, and all speeds remained well below the 0.30 m/s command. The corrected runs are in [baseline_heading_20s](results/baseline_heading_20s/summary.json) and [shell_heading_20s](results/shell_heading_20s/summary.json). Independent checks recalculated metrics from all 12 NPZ traces and verified that the feedback reached the policy's yaw-rate input.

## Acceptance and verification


- Forward displacement had to exceed 0.10 m. A single-support event required one foot >3 mm clear and the other <1 mm from the floor for at least 40 ms. Each leg needed at least three events, with at least five support alternations.
- A tilt >60° or trunk height <55 mm persisting at least 0.20 seconds counted as a fall anywhere in the trial. The forward-phase slip path during any continuous stance had to be ≤15 mm, and shell penetration had to be ≤0.5 mm.
- BAM XL330 M6 ran at 7.4 V, proportional gain 200, voltage-drop gain 0.1, and a 6 V minimum. MuJoCo ran at 200 Hz and the policy at 50 Hz. The CPU simulation used the stiff joint friction constraint settings from the training reference. The formal zero-yaw-rate results are in `baseline_20s` and `shell_initial_20s`.
- All seven unit tests passed. Independent reruns of trial 0 for both configurations reproduced every saved pose, observation, and action exactly. Each formal run includes JSON and NPZ files.

Replay and `results/heading_audit.json` show a second tradeoff: from the start of the forward command to the first confirmed single-support frame, the original robot took 2.34–3.18 seconds without feedback and 12.92–17.20 seconds with it. The shelled robot took 4.98–6.14 seconds without feedback and 4.70–14.06 seconds with it. This event requires actual ground contact opposite a foot lifted more than 3 mm. Heading hold meets this simulation's acceptance checks, but slow and variable starts limit the practical result.

## Sources

The bundled model is from the training snapshot imported from `fanhao375/microduck_rl@d9e1926`, with Pollen Robotics upstream base `d424a0c`. The ONNX file is Pollen Robotics' published v5 `velstand.onnx`, with 61 inputs and 14 outputs. BAM is pinned to `62bd8ce12154340be97e06f7f41a0ca8f116d967`. See the bundled model and policy directories for licensing and source records.

| File | SHA-256 |
| --- | --- |
| Model MJCF | `4773ede589412f60b331abbacd38f53e8936c50a384a136c21c9de84f9dd45d6` |
| Policy ONNX | `1c659be55da94bc5753b707de5c6a3e7c49931e05ca3b6991615cef1a8ba9a45` |

Published baseline and heading summary copies normalize source and policy paths and the launcher. Each carries the SHA-256 of its original summary. Trial JSON and NPZ files retain their original bytes.

[Third-party sources and licenses](THIRD_PARTY.md)
