"""Train recovery from random planar impulses, with no additional actor inputs."""
import json
import math
import sys
from pathlib import Path

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from training import runtime_adapter
from progress_finetune import configure as configure_base


def random_push(env, env_ids, min_speed, max_speed, clean_stride=0):
    asset = env.scene["robot"]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if clean_stride:
        # Keep an interleaved subset of environments free from imposed impulses.
        env_ids = env_ids[env_ids.remainder(clean_stride) != 0]
        if env_ids.numel() == 0:
            return
    velocity = asset.data.root_link_vel_w[env_ids].clone()
    angle = torch.rand(len(env_ids), device=env.device) * (2 * math.pi)
    speed = torch.empty_like(angle).uniform_(min_speed, max_speed)
    velocity[:, :2] += torch.stack((angle.cos(), angle.sin()), dim=1) * speed[:, None]
    asset.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)
    if not hasattr(env, "_duck_last_push"):
        env._duck_last_push = torch.full_like(env.episode_length_buf, -10000)
    env._duck_last_push[env_ids] = env.episode_length_buf[env_ids]


def recovery_cost(env, command_name):
    steps = env.episode_length_buf
    if not hasattr(env, "_duck_last_push"):
        return torch.zeros_like(steps, dtype=torch.float32)
    # The interval event runs after resets. Discard impulses from older episodes.
    start = env._duck_last_push
    start.masked_fill_(steps < start, -10000)
    elapsed_steps = steps - start
    robot = env.scene["robot"].data
    command = env.command_manager.get_command(command_name)
    yaw = (robot.root_link_ang_vel_b[:, 2] - command[:, 2]).abs() / .25
    lateral = (robot.root_link_lin_vel_b[:, 1] - command[:, 1]).abs() / .08
    forward = (robot.root_link_lin_vel_b[:, 0] - command[:, 0]).abs() / .08
    cost = .65 * yaw + .25 * lateral + .10 * forward
    return torch.where(elapsed_steps < round(.6 / env.step_dt), torch.nan_to_num(cost, nan=8.).clamp_max(8.), 0.)


def transient_risk(env, command_name):
    steps = env.episode_length_buf
    if not hasattr(env, "_duck_last_push"):
        return torch.zeros_like(steps, dtype=torch.float32)
    age = steps - env._duck_last_push
    active = (age >= 0) & (age * env.step_dt < .7)
    command = env.command_manager.get_command(command_name)
    data = env.scene["robot"].data
    # Penalize large lean across tasks, without requiring a rigid upright gait.
    tilt = ((data.projected_gravity_b[:, 2] + .978) / .06).clamp(0., 3.)
    straight = (command[:, 0] > .08) & (command[:, 1].abs() < .05) & (command[:, 2].abs() < .12)
    yaw = (data.root_link_ang_vel_b[:, 2] - command[:, 2]).abs()
    lateral = (data.root_link_lin_vel_b[:, 1] - command[:, 1]).abs()
    cost = tilt + straight * ((yaw - .12).relu() / .25 + (lateral - .04).relu() / .08)
    return torch.where(active, torch.nan_to_num(cost, nan=9.).clamp_max(9.), 0.)


def configure(cfg, request):
    weight = request["recovery_weight"]
    low, high = request["impulse_range"]
    if not all(type(x) in (int, float) for x in (low, high, weight)):
        raise ValueError("Numeric impulse bounds and recovery weight required")
    if not (0 < low <= high <= .6 and 0 < weight <= 8):
        raise ValueError("Invalid impulse bounds or recovery weight")
    cfg = configure_base(cfg, request)
    event = cfg.events["push_robot"]
    event.func = random_push
    event.params = {"min_speed": low, "max_speed": high}
    if "clean_stride" in request:
        stride = request["clean_stride"]
        if type(stride) is not int or not 2 <= stride <= 10:
            raise ValueError("Expected clean_stride from 2 to 10")
        event.params["clean_stride"] = stride
        print(f"One environment in {stride} without imposed pushes", flush=True)
    cfg.rewards["pulse_recovery"] = RewardTermCfg(
        func=recovery_cost, weight=-weight, params={"command_name": "twist"})
    if "risk_weight" in request:
        risk = request["risk_weight"]
        if type(risk) not in (int, float) or not 0 < risk <= 6:
            raise ValueError("Invalid transient risk weight")
        cfg.rewards["transient_risk"] = RewardTermCfg(
            func=transient_risk, weight=-risk, params={"command_name": "twist"})
    return cfg


if __name__ == "__main__":
    runtime_adapter.apply_env = configure
    runtime_adapter.main(json.loads(Path(sys.argv[1]).read_text()))
