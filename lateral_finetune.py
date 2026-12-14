"""Optional lateral tracking reward for the HD1910 flat-walk continuation."""
import json
import math
import sys
from pathlib import Path

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from training import runtime_adapter

_apply_base_env = runtime_adapter.apply_env


def lateral_velocity_error(env, command_name, turn_scale=1.0):
    command = env.command_manager.get_command(command_name)
    actual = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    error = torch.nan_to_num(actual - command[:, 1]).clamp(-1.0, 1.0)
    turn_fraction = (command[:, 2].abs() / 0.6).clamp(max=1.0)
    scale = 1.0 - (1.0 - turn_scale) * turn_fraction
    return error.square() * scale


def apply_lateral_tracking(cfg, request):
    result = _apply_base_env(cfg, request)
    interval = request.get("push_interval_s")
    if interval is not None:
        if (not isinstance(interval, list) or len(interval) != 2
                or not all(type(x) in (int, float) and math.isfinite(x) for x in interval)
                or not 0 < interval[0] <= interval[1]):
            raise ValueError("Expected two ordered positive push intervals in seconds.")
        result.events["push_robot"].interval_range_s = tuple(interval)
    speed = request.get("push_speed_m_s")
    if speed is not None:
        if type(speed) not in (int, float) or not math.isfinite(speed) or speed <= 0:
            raise ValueError("Push speed must be finite and positive.")
        velocity_range = result.events["push_robot"].params["velocity_range"]
        velocity_range.update(x=(-speed, speed), y=(-speed, speed))
    turn_fraction = request.get("turn_fraction")
    if turn_fraction is not None:
        if type(turn_fraction) not in (int, float) or not 0 <= turn_fraction <= 1:
            raise ValueError("Turn fraction must be between zero and one.")
        result.commands["twist"].rel_turn_in_place_envs = turn_fraction
    weight = request.get("lateral_tracking_penalty")
    if weight is not None:
        if request["task"] != "Mjlab-Velocity-Flat-Backlash-MicroDuck":
            raise ValueError("Lateral penalty is scoped to the HD1910 flat walking task.")
        if type(weight) not in (int, float) or not math.isfinite(weight) or not 0 < weight <= 30:
            raise ValueError("Lateral penalty must be finite and between 0 and 30.")
        turn_scale = request.get("turn_lateral_penalty_scale", 1.0)
        if type(turn_scale) not in (int, float) or not 0 <= turn_scale <= 1:
            raise ValueError("Turn lateral penalty scale must be between 0 and 1.")
        result.rewards["target_lateral_velocity_error"] = RewardTermCfg(
            func=lateral_velocity_error,
            weight=-weight,
            params={"command_name": "twist", "turn_scale": turn_scale},
        )
    return result


if __name__ == "__main__":
    runtime_adapter.apply_env = apply_lateral_tracking
    runtime_adapter.main(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))