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


if __name__ == "__main__":
    req = json.loads(Path(sys.argv[1]).read_text())
    runtime_adapter.apply_env = configure
    with anchor_updates(PPO, req["anchor_weight"]), quieter(PPO, req["exploration_factor"]):
        runtime_adapter.main(req)
