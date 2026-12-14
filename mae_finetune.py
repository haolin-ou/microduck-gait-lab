"""Optional body-frame absolute tracking costs for push recovery training."""
import json
import math
import sys
from pathlib import Path

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from training import runtime_adapter
from lateral_finetune import apply_lateral_tracking


def tracking_cost(env, command_name, yaw_scale=1.0):
    data = env.scene["robot"].data
    target = env.command_manager.get_command(command_name)
    actual = torch.cat((data.root_link_lin_vel_b[:, :2], data.root_link_ang_vel_b[:, 2:3]), dim=1)
    error = torch.nan_to_num((actual - target[:, :3]).abs(), nan=1.0)
    # Normalise the three components to their evaluation tolerances.
    x, y, yaw = error.unbind(dim=1)
    return ((x / .08).clamp_max(6) + (y / .08).clamp_max(6) + yaw_scale * (yaw / .25).clamp_max(6)) / 3


def configure(cfg, request):
    weight = request["tracking_cost"]
    if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 < weight <= 6:
        raise ValueError("Invalid absolute tracking cost")
    scale = request.get("yaw_cost_scale", 1.0)
    if type(scale) not in (int, float) or not 0 < scale <= 4:
        raise ValueError("Invalid yaw tracking scale")
    cfg = apply_lateral_tracking(cfg, request)
    cfg.rewards["absolute_tracking"] = RewardTermCfg(
        func=tracking_cost, weight=-weight, params={"command_name": "twist", "yaw_scale": scale})
    return cfg


if __name__ == "__main__":
    runtime_adapter.apply_env = configure
    runtime_adapter.main(json.loads(Path(sys.argv[1]).read_text()))
