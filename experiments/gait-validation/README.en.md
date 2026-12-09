# MicroDuck gait validation · stage 1

[中文](README.md) · [Report](REPORT.en.md) · [Sources and licenses](THIRD_PARTY.md) · [Clean-run evidence](VERIFICATION-stage-1.md)

The stock robot and the 20 g shell each passed 3/3 flat-floor simulations. Both turned right substantially with a zero yaw-rate command. The shell reduced forward speed and increased stance slip.

## Reproduce

From this directory, use Python 3.13 and run the setup for your shell. The pinned policy, MJCF, required STL meshes and BAM runtime files are included.

```text
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux (POSIX shell)
# . .venv/bin/activate
python -m pip install -r requirements.txt
python verify_checksums.py
```

```text
python -m unittest -v
python validate.py --case baseline --label repro_baseline --speed .3 --seeds 0 1 2
python validate.py --case shell --label repro_shell --speed .3 --seeds 0 1 2
```

Run each simulation with a fresh output label. The recorded results are in [baseline_20s](results/baseline_20s/summary.json) · [shell_initial_20s](results/shell_initial_20s/summary.json). This is CPU simulation on a flat floor.

## Replay

- Stock and shell · [GIF](replay/paired_seed_0_1x.gif) · [Contact sheet](replay/contact_sheet_seed_0.png)

The renders use Pollen Robotics geometry and show the simulated gait and optional test shell under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [attribution and changes](THIRD_PARTY.md).

If a MuJoCo OpenGL context is available, regenerate a comparison with `python replay.py --output replay-local`.
