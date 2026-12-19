import json
from pathlib import Path
from mjlab.tasks.registry import load_env_cfg
import mjlab_microduck
from quiet_finetune import configure_training

for i in range(7):
    key = f"swing19x{i}" if i else "forward18x6"
    req = json.loads(Path(f"walk-stage2-{key}-2080ti.json").read_text())
    cfg = configure_training(load_env_cfg(req["task"], play=False), req)
    p = cfg.rewards["air_time"].params
    assert [p["threshold_min"], p["threshold_max"]] == req.get("swing_window", [.125, .3])
    assert p["command_threshold"] == .01
print("Swing windows and baseline passed")
