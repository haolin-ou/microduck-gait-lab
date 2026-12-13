"""Optional lateral tracking reward for the HD1910 flat-walk continuation."""
import json
import math
import sys
from pathlib import Path

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from training import runtime_adapter

_apply_base_env = runtime_adapter.apply_env


def lateral_velocity_error(env, command_name):
    command = env.command_manager.get_command(command_name)[:, 1]
    actual = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    error = torch.nan_to_num(actual - command).clamp(-1.0, 1.0)
    return error.square()


def apply_lateral_tracking(cfg, request):
    result = _apply_base_env(cfg, request)
    weight = request.get("lateral_tracking_penalty")
    if weight is not None:
        if request["task"] != "Mjlab-Velocity-Flat-Backlash-MicroDuck":
            raise ValueError("Lateral penalty is scoped to the HD1910 flat walking task.")
        if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 < weight <= 30:
            raise ValueError("Lateral penalty must be finite and between 0 and 30.")
        result.rewards["target_lateral_velocity_error"] = RewardTermCfg(
            func=lateral_velocity_error,
            weight=-weight,
            params={"command_name": "twist"},
        )
    return result


if __name__ == "__main__":
    runtime_adapter.apply_env = apply_lateral_tracking
    runtime_adapter.main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))