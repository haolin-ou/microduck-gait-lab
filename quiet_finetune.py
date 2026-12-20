"""Reduce exploration once, after loading the checkpoint and before the first rollout."""
import json
import math
import sys
from pathlib import Path
from contextlib import contextmanager

import torch
from stall_finetune import PPO, anchor_updates, configure, runtime_adapter


@torch.no_grad()
def rescale(dist, factor):
    if type(factor) not in (float, int) or not .25 <= factor <= 1:
        raise ValueError("Invalid exploration scale")
    if dist.std_type == "scalar":
        param = dist.std_param
        candidate = param * factor
        std = candidate
    elif dist.std_type == "log":
        param = dist.log_std_param
        candidate = param + math.log(factor)
        std = candidate.exp()
    else:
        raise ValueError("Expected global Gaussian std")
    if not (torch.isfinite(std) & (std > 0)).all():
        raise ValueError("Invalid standard deviations")
    param.copy_(candidate)
    print(f"Resumed exploration x{factor}, new mean std {std.mean().item():.5f}", flush=True)


@contextmanager
def quieter(algorithm, factor):
    act = algorithm.act
    def initial(self, *args, **kwargs):
        rescale(self.actor.distribution, factor)
        algorithm.act = act
        return act(self, *args, **kwargs)
    algorithm.act = initial
    try:
        yield
    finally:
        algorithm.act = act


def split_com(original, fraction):
    from functools import wraps

    @wraps(original)
    def reset(env, env_ids, ranges, **kwargs):
        if env_ids is None:
            env_ids = torch.arange(env.num_envs, device=env.device)
        near = env_ids < int(env.num_envs * fraction)
        for ids, bounds in ((env_ids[near], (max(-.003, ranges[0]), min(.003, ranges[1]))),
                            (env_ids[~near], ranges)):
            if ids.numel():
                original(env, ids, ranges=bounds, **kwargs)
    return reset


def configure_training(cfg, request):
    cfg = configure(cfg, request)
    if "near_com_fraction" in request:
        fraction = request["near_com_fraction"]
        if type(fraction) not in (int, float) or not .1 <= fraction <= .85:
            raise ValueError("Invalid nominal mass fraction")
        for name in ("randomize_com", "randomize_head_com"):
            event = cfg.events[name]
            event.func = split_com(event.func, fraction)
        print(f"Near-nominal CoM sampling: {fraction}", flush=True)
    if "velocity_widths" in request:
        linear, angular = request["velocity_widths"]
        if not (all(type(v) in (float, int) for v in (linear, angular))
                and .08 <= linear <= .35 and .2 <= angular <= .75):
            raise ValueError("Invalid velocity reward widths")
        cfg.rewards["track_linear_velocity"].params["std"] = linear
        cfg.rewards["track_angular_velocity"].params["std"] = angular
        print(f"Velocity reward widths: {linear}, {angular}", flush=True)
    if "swing_window" in request:
        low, high = request["swing_window"]
        if not all(type(v) in (float, int) for v in (low, high)) or not .04 <= low < high <= .3:
            raise ValueError("Invalid swing reward window")
        params = cfg.rewards["air_time"].params
        params.update(threshold_min=low, threshold_max=high)
        print(f"Foot swing reward interval: {low} to {high} s", flush=True)
    return cfg


if __name__ == "__main__":
    req = json.loads(Path(sys.argv[1]).read_text())
    runtime_adapter.apply_env = configure_training
    with anchor_updates(PPO, req["anchor_weight"]), quieter(PPO, req["exploration_factor"]):
        runtime_adapter.main(req)
