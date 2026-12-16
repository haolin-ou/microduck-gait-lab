"""Regularize PPO action means toward a frozen copy of the resumed walking policy."""
import copy
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from training import runtime_adapter
from pulse_finetune import configure


@contextmanager
def anchor_updates(algorithm, weight):
    if type(weight) not in (float, int) or not 0 < weight <= 1:
        raise ValueError("Invalid anchor weight")
    act, update = algorithm.act, algorithm.update
    teacher = None

    def sample(self, *args, **kwargs):
        nonlocal teacher
        if teacher is None:
            if self.actor.is_recurrent:
                raise ValueError("Anchor requires a feed-forward actor")
            # The first rollout follows checkpoint loading, before normalization updates.
            with torch.inference_mode(False):
                teacher = copy.deepcopy(self.actor).eval().requires_grad_(False)
        return act(self, *args, **kwargs)

    def train(self, *args, **kwargs):
        if teacher is None:
            raise RuntimeError("Missing reference actor")
        errors = []

        def regularize(actor, inputs, kwargs, output):
            if not kwargs.get("stochastic_output") or not torch.is_grad_enabled():
                return
            mean, _ = actor.output_distribution_params
            with torch.no_grad():
                ref = teacher(inputs[0])
                delta = mean.detach() - ref
                errors.append(delta.square().mean())
                # Gradient of the batch mean of summed Huber losses on actions
                # normalized by the initial exploration scale of roughly 0.09.
                grad = (weight / (.09 ** 2 * mean.shape[0])) * delta.clamp(-.09, .09)
            mean.register_hook(lambda g: g + grad)

        handle = self.actor.register_forward_hook(regularize, with_kwargs=True)
        try:
            result = update(self, *args, **kwargs)
        finally:
            handle.remove()
        if not errors:
            raise RuntimeError("No stochastic actor updates observed")
        result["reference_action_rmse"] = torch.stack(errors).mean().sqrt().item()
        return result

    algorithm.act, algorithm.update = sample, train
    try:
        yield
    finally:
        algorithm.act, algorithm.update = act, update


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    runtime_adapter.apply_env = configure
    with anchor_updates(PPO, request["anchor_weight"]):
        runtime_adapter.main(request)
