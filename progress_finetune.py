"""Short-horizon yaw tracking for push recovery, training only."""
import json
import math
import sys
from pathlib import Path

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from training import runtime_adapter
from mae_finetune import configure as configure_base


def yaw_progress(env, command_name, deficit_weight=0.):
    # Track signed yaw error across multiple control steps. Clear history
    # at episode boundaries and on transitions between commands.
    target = env.command_manager.get_command(command_name)[:, 2]
    actual = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    error = torch.nan_to_num(actual - target, nan=3.0).clamp(-3., 3.)
    prev, last_target = getattr(env, "_duck_yaw_trace", (error, target))
    fresh = ~torch.isfinite(actual) | (env.episode_length_buf <= 1) | ((target - last_target).abs() > .15)
    mean_error = torch.where(fresh, error, torch.lerp(prev, error, 1 - math.exp(-env.step_dt / .16)))
    env._duck_yaw_trace = (mean_error.detach(), target.detach().clone())
    score = torch.exp(-torch.square(mean_error / .26))
    # A stationary robot barely sees any slope from the Gaussian at large errors.
    # Keep a linear incentive up to the commanded rate in either direction.
    shortfall = (-target.sign() * mean_error).clamp(0., 1.2)
    turning = 1.5 * score - deficit_weight * shortfall
    return torch.where(target.abs() > .3, turning, score)


def configure(cfg, request):
    weight = request["yaw_progress_weight"]
    if type(weight) not in (float, int) or not 0 < weight <= 6.0:
        raise ValueError("Invalid yaw progress weight")
    deficit = request.get("turn_shortfall", 0.)
    if type(deficit) not in (int, float) or not 0 <= deficit <= 5:
        raise ValueError("Invalid turn shortfall weight")
    cfg = configure_base(cfg, request)
    cfg.rewards["yaw_progress"] = RewardTermCfg(
        func=yaw_progress, weight=weight, params={"command_name": "twist", "deficit_weight": deficit})
    return cfg


if __name__ == "__main__":
    runtime_adapter.apply_env = configure
    runtime_adapter.main(json.loads(Path(sys.argv[1]).read_text()))
