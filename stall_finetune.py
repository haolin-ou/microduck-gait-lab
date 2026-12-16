"""Discourage stalls during commanded turns, without rewarding hops or standing on one foot."""
import json
from pathlib import Path
import sys

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from anchor_finetune import PPO, anchor_updates, runtime_adapter
from worst_finetune import configure as base_configure


def turn_stall(env, command_name):
    desired = env.command_manager.get_command(command_name)[:, 2]
    air = env.scene["feet_ground_contact"].data.current_air_time
    if air is None or air.shape != (desired.shape[0], 2):
        raise ValueError("Expected two independent foot contact histories")
    # Count time since the last meaningful single-support phase. Ignore brief
    # contact chatter and don't reset the timer for a jump or a prolonged lift.
    flight = air.amax(dim=1)
    step = (air.amin(dim=1) == 0) & (flight >= .04) & (flight <= .30)
    turning = desired.abs() >= .35
    prev = getattr(env, "_duck_no_step", torch.zeros_like(desired))
    reset = step | ~turning | (env.episode_length_buf <= 1)
    elapsed = torch.where(reset, 0., prev + env.step_dt)
    env._duck_no_step = elapsed.detach()
    # Leave ordinary double support alone. Penalize prolonged pauses only
    # when the sign-correct yaw rate remains below the command.
    actual = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    deficit = 1. - desired.sign() * actual / desired.abs().clamp_min(.35)
    return ((elapsed - .18) / .16).clamp(0., 1.) * torch.nan_to_num(deficit, nan=1.).clamp(0., 1.)


def configure(cfg, request):
    weight = request["turn_stall_weight"]
    if type(weight) not in (int, float) or not 0 < weight <= 8:
        raise ValueError("Expected a positive turn stall penalty up to 8")
    cfg = base_configure(cfg, request)
    cfg.rewards["turn_stall"] = RewardTermCfg(
        func=turn_stall, weight=-weight, params={"command_name": "twist"})
    return cfg


if __name__ == "__main__":
    req = json.loads(Path(sys.argv[1]).read_text())
    runtime_adapter.apply_env = configure
    with anchor_updates(PPO, req["anchor_weight"]):
        runtime_adapter.main(req)
