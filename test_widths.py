import json
import math
from pathlib import Path
from mjlab.tasks.registry import load_env_cfg
import mjlab_microduck
from quiet_finetune import configure_training

for i in range(7):
    key = f"tight19x{i}" if i else "forward18x6"
    req = json.loads(Path(f"walk-stage2-{key}-2080ti.json").read_text())
    cfg = configure_training(load_env_cfg(req["task"], play=False), req)
    assert [cfg.rewards[name].params["std"] for name in ("track_linear_velocity", "track_angular_velocity")] == req.get("velocity_widths", [math.sqrt(.1), math.sqrt(.5)])
print("Velocity widths and baseline passed")
