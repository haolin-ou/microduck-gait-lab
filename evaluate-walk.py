import argparse
import json
from math import atan2, cos, hypot, sin
from pathlib import Path
from statistics import mean

import mjlab.tasks
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from training.official_adapter import register_tasks
from training.runtime_adapter import apply_agent, apply_env, apply_recipe, configure_evaluation_events
from training.sim_protocol import OnnxPolicy

parser = argparse.ArgumentParser()
parser.add_argument("--onnx", type=Path)
parser.add_argument("--probe", action="store_true", help="Run five zero-action steps to verify the simulation setup")
parser.add_argument("--request", type=Path, default=Path(__file__).with_name("walk-training-2080ti.json"))
parser.add_argument("--push-test", action="store_true", help="Apply a fixed horizontal velocity pulse in each phase")
parser.add_argument("--strong-push", action="store_true", help="Use 0.40 m/s pulses instead of 0.25 m/s")
parser.add_argument("--sweep-case", type=int, choices=range(24))
args = parser.parse_args()
if args.sweep_case is not None:
    from push_sweep import CASES, recovery_seconds
    if args.strong_push or args.push_test or args.probe:
        parser.error("Sweep cases select their own pulse.")
    args.push_test = True
if args.strong_push:
    args.push_test = True
if (args.onnx is None) == (not args.probe):
    parser.error("Use either --probe or --onnx PATH.")

torch.set_num_threads(2)
register_tasks()
request = json.loads(args.request.read_text(encoding="utf-8"))
request["op"] = "onnx"
request["policy_parameters"] = request.copy()
cfg = apply_env(load_env_cfg(request["task"], play=True), request)
agent = apply_agent(load_rl_cfg(request["task"]), request)
apply_recipe(cfg, agent, request)
configure_evaluation_events(cfg, request)
cfg.scene.num_envs = 1
if args.push_test:
    from mjlab.envs.mdp.events import push_by_setting_velocity
    cfg.seed = 42
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"), clip_actions=agent.clip_actions)

try:
    world = env.unwrapped
    robot = world.scene["robot"].data
    target = torch.zeros(3, device=env.device)
    for name in ("twist", "head_pose", "body_pose"):
        if name not in world.command_manager.active_terms:
            continue
        term = world.command_manager.get_term(name)

        def step_command(dt, term=term, original=term.compute, name=name):
            original(dt)
            if name == "twist":
                term.command[0, :3] = target
            else:
                term.command.zero_()

        term.compute = step_command

    if args.probe:
        env.reset()
        for _ in range(5):
            env.step(torch.zeros((1, env.num_actions), device=env.device))
        print(json.dumps({"cpu_steps": 5, "action_width": env.num_actions, "dt_seconds": world.step_dt}))
        raise SystemExit(0)

    model = args.onnx.resolve()
    groups = agent.obs_groups["actor"]
    first = env.get_observations()
    width = sum(first[name].shape[-1] for name in groups)
    policy = OnnxPolicy(model, width, env.num_actions, groups, env.device)
    trials = []
    phases = (
        ("stand", (0.0, 0.0, 0.0)),
        ("forward", (0.2, 0.0, 0.0)),
        ("turn_left", (0.0, 0.0, 0.6)),
        ("turn_right", (0.0, 0.0, -0.6)),
        ("stop", (0.0, 0.0, 0.0)),
    )
    speed = 0.40 if args.strong_push else 0.25
    pulses = (("y", speed), ("y", -speed), ("x", speed))
    pulse_time = 0.5
    if args.sweep_case is not None:
        axis, delta, pulse_time = CASES[args.sweep_case]
        pulses = ((axis, delta),) * 3
    for seed, (axis, delta) in zip((42, 43, 44), pulses, strict=True):
        env.seed(seed)
        target.zero_()
        obs, _ = env.reset()
        policy.reset()
        for label, command in phases:
            target[:] = torch.tensor(command, device=env.device)
            rows = []
            x0, y0 = [float(v) for v in robot.root_link_pos_w[0, :2]]
            qw, qx, qy, qz = [float(v) for v in robot.root_link_quat_w[0]]
            yaw0 = atan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy*qy + qz*qz))
            resets = 0
            push_step = round(pulse_time / world.step_dt)
            recovery_rows = []
            push_alignment = 1.0
            for step in range(round(3.0 / world.step_dt)):
                if args.push_test and step == push_step:
                    push_by_setting_velocity(world, torch.tensor([0], device=env.device), {axis: (delta, delta)})
                obs, _, done, _ = env.step(policy(obs))
                if args.push_test and step >= push_step:
                    push_alignment = min(push_alignment, -float(robot.projected_gravity_b[0, 2]))
                    if args.sweep_case is not None:
                        velocity = robot.root_link_lin_vel_b[0]
                        recovery_rows.append((
                            abs(float(velocity[0]) - command[0]),
                            abs(float(velocity[1]) - command[1]),
                            abs(float(robot.root_link_ang_vel_b[0, 2]) - command[2]),
                            -float(robot.projected_gravity_b[0, 2]),
                        ))
                if bool(done[0]):
                    resets += 1
                    policy.reset()
                if step * world.step_dt >= 1.0:
                    linear = robot.root_link_lin_vel_b[0]
                    angular = robot.root_link_ang_vel_b[0]
                    gravity = robot.projected_gravity_b[0]
                    rows.append((float(linear[0]), float(linear[1]), float(angular[2]), -float(gravity[2])))
            forward_error = mean(abs(row[0] - command[0]) for row in rows)
            lateral_error = mean(abs(row[1] - command[1]) for row in rows)
            turn_error = mean(abs(row[2] - command[2]) for row in rows)
            upright = min(row[3] for row in rows)
            trials.append({
                "seed": seed,
                "phase": label,
                "command": command,
                "episode_resets": resets,
                "mean_signed_body_lateral_m_s": mean(row[1] - command[1] for row in rows),
                "net_lateral_displacement_m": -sin(yaw0) * (float(robot.root_link_pos_w[0, 0]) - x0) + cos(yaw0) * (float(robot.root_link_pos_w[0, 1]) - y0),
                "net_planar_displacement_m": hypot(float(robot.root_link_pos_w[0, 0]) - x0, float(robot.root_link_pos_w[0, 1]) - y0),
                "mean_absolute_forward_error_m_s": forward_error,
                "mean_absolute_lateral_error_m_s": lateral_error,
                "mean_absolute_yaw_error_rad_s": turn_error,
                "minimum_upright_alignment": upright,
                "passes": resets == 0 and upright >= 0.75 and max(forward_error, lateral_error) <= 0.08 and turn_error <= 0.25,
            })
            if args.push_test:
                trials[-1].update(push_axis=axis, velocity_delta_m_s=delta,
                                  push_time_s=push_step * world.step_dt,
                                  minimum_alignment_since_push=push_alignment)
                trials[-1]["passes"] = trials[-1]["passes"] and push_alignment >= 0.75
                if args.sweep_case is not None:
                    trials[-1]["recovery_s"] = None if resets else recovery_seconds(recovery_rows, world.step_dt)
    result = {"model": model.name, "scope": "flat ground simulation", "passes": all(t["passes"] for t in trials), "trials": trials}
    suffix = ".gait-evaluation.json"
    if args.push_test:
        result["scope"] = "flat ground simulation with fixed velocity pulses"
        result["startup_seed"] = cfg.seed
        suffix = ".strong-push-evaluation.json" if args.strong_push else ".push-evaluation.json"
    if args.sweep_case is not None:
        suffix = f".sweep-{args.sweep_case:02d}.json"
    model.with_suffix(suffix).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
finally:
    env.close()