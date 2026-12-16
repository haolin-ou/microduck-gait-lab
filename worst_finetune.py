"""Penalize the largest normalized running absolute velocity error during training."""
import json
import math
import sys
from pathlib import Path

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from anchor_finetune import PPO, anchor_updates, runtime_adapter
from transition_finetune import configure as configure_transitions


def worst_tracking(env, command_name):
    command = env.command_manager.get_command(command_name)[:, :3]
    robot = env.scene["robot"].data
    xy = (robot.root_link_lin_vel_b[:, :2] - command[:, :2]).abs() / .08
    yaw = (robot.root_link_ang_vel_b[:, 2:3] - command[:, 2:3]).abs() / .25
    error = torch.nan_to_num(torch.cat((xy, yaw), dim=1), nan=10.).clamp_max(10.)
    previous, goal = getattr(env, "_tracking_history", (error, command))
    new_goal = (command - goal).abs().amax(dim=1) > .05
    restart = new_goal | (env.episode_length_buf <= 1)
    average = torch.lerp(previous, error, 1 - math.exp(-env.step_dt / .20))
    average = torch.where(restart[:, None], error, average)
    env._tracking_history = average.detach(), command.detach().clone()
    # A good lateral score cannot compensate for failing to follow a turn.
    worst = average.amax(dim=1)
    return (worst - .70).clamp(0., 4.)


def configure(cfg, request):
    weight = request["worst_tracking_weight"]
    if type(weight) not in (int, float) or not 0 < weight <= 6:
        raise ValueError("Invalid worst tracking weight")
    if "neutral_probability" in request:
        probability = request["neutral_probability"]
        if type(probability) not in (int, float) or not 0 < probability < 1:
            raise ValueError("Expected neutral_probability strictly between zero and one")
        for name in ("head_pose", "body_pose"):
            pose = cfg.commands[name]
            if not hasattr(pose, "zero_command_prob"):
                raise TypeError(f"{name} does not support neutral commands")
            pose.zero_command_prob = probability
        print(f"Neutral head/body resampling probability per command: {probability}", flush=True)
    cfg = configure_transitions(cfg, request)
    cfg.rewards["worst_tracking"] = RewardTermCfg(
        func=worst_tracking, weight=-weight, params={"command_name": "twist"})
    return cfg


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    runtime_adapter.apply_env = configure
    with anchor_updates(PPO, request["anchor_weight"]):
        runtime_adapter.main(request)
