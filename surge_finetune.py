"""Additional training cost for brief yaw spikes after planar disturbances."""
import json
from pathlib import Path
import sys

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from anchor_finetune import PPO, anchor_updates, runtime_adapter
from transition_finetune import configure as base_configure


def surge_cost(env, command_name):
    steps = env.episode_length_buf
    if not hasattr(env, "_duck_last_push"):
        return torch.zeros_like(steps, dtype=torch.float32)
    elapsed = steps - env._duck_last_push
    rate = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    target = env.command_manager.get_command(command_name)[:, 2]
    error = torch.nan_to_num((rate - target).abs(), nan=4.).clamp_max(4.)
    # Quadratic above the tolerance, with greatest weight in the first 200 ms.
    scale = torch.where(elapsed < round(.2 / env.step_dt), 1., .4)
    valid = (elapsed >= 0) & (elapsed < round(.5 / env.step_dt))
    return torch.where(valid, scale * (error - .25).relu().square(), 0.)


def configure(cfg, request):
    strength = request["surge_weight"]
    if type(strength) not in (int, float) or not 0 < strength <= 6:
        raise ValueError("Invalid yaw spike cost")
    cfg = base_configure(cfg, request)
    cfg.rewards["yaw_surge"] = RewardTermCfg(
        func=surge_cost, weight=-strength, params={"command_name": "twist"})
    return cfg


if __name__ == "__main__":
    req = json.loads(Path(sys.argv[1]).read_text())
    runtime_adapter.apply_env = configure
    with anchor_updates(PPO, req["anchor_weight"]):
        runtime_adapter.main(req)
