import json
from pathlib import Path
from mjlab.tasks.registry import load_env_cfg
import mjlab_microduck
from worst_finetune import configure

for i in range(1, 7):
    req = json.loads(Path(f"walk-stage2-neutral16x{i}-2080ti.json").read_text())
    cfg = configure(load_env_cfg(req["task"], play=False), req)
    for key in ("head_pose", "body_pose"):
        assert cfg.commands[key].zero_command_prob == req["neutral_probability"]
for invalid in (0, 1, -1, True, "bad", float("nan")):
    try:
        configure(cfg, dict(req, neutral_probability=invalid))
    except ValueError:
        continue
    raise AssertionError(invalid)
print("Neutral pose configs passed")
