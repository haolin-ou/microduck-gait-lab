"""Include turn reversals in training without changing the inference interface."""
import json
from pathlib import Path
import sys

import torch
from anchor_finetune import PPO, anchor_updates, runtime_adapter
from pulse_finetune import configure as base_configure


def practice(term, fraction, slow_fraction=0.):
    original = term._resample_command

    def sample(ids):
        old = term.vel_command_b[ids, 2].clone()
        original(ids)
        selected = (old.abs() >= .35) & (torch.rand_like(old) < fraction)
        new_rate = -old.sign() * torch.empty_like(old).uniform_(.45, .8)
        if slow_fraction:
            # Replace a subset of ordinary commands, never the selected reversals.
            slow = ~selected & (torch.rand_like(old) < slow_fraction)
            slow_ids = ids[slow]
            speed = torch.empty_like(old).uniform_(.14, .28)
            term.vel_command_b[slow_ids, 0] = speed[slow]
            term.vel_command_b[slow_ids, 1:] = 0.
            term.vel_command_w[slow_ids] = term.vel_command_b[slow_ids]
            term.is_standing_env[slow_ids] = False
            term.is_heading_env[slow_ids] = False
            term.is_world_env[slow_ids] = False
            term.is_forward_env[slow_ids] = True
        turn_ids = ids[selected]
        term.vel_command_b[turn_ids, :2] = 0.
        term.vel_command_b[turn_ids, 2] = new_rate[selected]
        term.is_standing_env[turn_ids] = False
        term.vel_command_w[turn_ids] = term.vel_command_b[turn_ids]

    term._resample_command = sample


def configure(cfg, request):
    fraction = request["reversal_fraction"]
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("Expected reversal fraction in (0, 1]")
    slow = request.get("slow_fraction", 0.)
    if type(slow) not in (int, float) or not 0 <= slow <= 1:
        raise ValueError("Invalid slow command fraction")
    cfg = base_configure(cfg, request)
    twist = cfg.commands["twist"]
    twist.resampling_time_range = (2.3, 3.7)
    build = type(twist).build
    def create(self, env):
        term = build(self, env)
        if self.resampling_time_range == (2.3, 3.7):
            practice(term, fraction, slow)
            print(f'Slow forward sampling fraction: {slow}', flush=True)
            print(f"Reversal training active: {fraction}", flush=True)
            type(twist).build = build
        return term
    type(twist).build = create
    return cfg


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    runtime_adapter.apply_env = configure
    with anchor_updates(PPO, request["anchor_weight"]):
        runtime_adapter.main(request)
