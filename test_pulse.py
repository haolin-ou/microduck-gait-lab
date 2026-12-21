from types import SimpleNamespace
from unittest.mock import patch
import torch
import pulse_finetune as ft

steps = torch.tensor([15, 23, 41, 12])
original = torch.randn(4, 6)
data = SimpleNamespace(root_link_vel_w=original.clone(), root_link_ang_vel_b=torch.zeros(4, 3),
                       root_link_lin_vel_b=torch.zeros(4, 3))
data.root_link_ang_vel_b[:, 2] = .25
def write(value, env_ids):
    data.root_link_vel_w[env_ids] = value

asset = SimpleNamespace(data=data, write_root_link_velocity_to_sim=write)
env = SimpleNamespace(episode_length_buf=steps, step_dt=.02, device="cpu", scene={"robot": asset},
                      command_manager=SimpleNamespace(get_command=lambda _: torch.zeros(4, 3)))
assert not ft.recovery_cost(env, "twist").any()
ft.random_push(env, torch.tensor([0, 1, 3]), .4, .4)
delta = data.root_link_vel_w - original
torch.testing.assert_close(delta[:, :2].norm(dim=1), torch.tensor([.4, .4, 0., .4]))
assert not delta[:, 2:].any()
steps += torch.tensor([29, 30, 0, 1])
steps[3] = 0
torch.testing.assert_close(ft.recovery_cost(env, "twist"), torch.tensor([.65, 0., 0., 0.]))
steps[3] = 13
assert not ft.recovery_cost(env, "twist")[3]
cfg = SimpleNamespace(events={"push_robot": SimpleNamespace()}, rewards={})
with patch.object(ft, "configure_base", return_value=cfg):
    ft.configure(cfg, {"recovery_weight": 2., "impulse_range": [.25, .42]})
    assert cfg.events["push_robot"].func is ft.random_push
    assert cfg.rewards["pulse_recovery"].weight == -2.
    for limits in ([0, .4], [.4, .2], [True, .5], [.2, float("nan")]):
        try:
            ft.configure(cfg, {"recovery_weight": 1., "impulse_range": limits})
        except ValueError:
            continue
        raise AssertionError(limits)
print("Impulse direction, magnitude, timing and reset tests passed")


# Excluded environments should never receive an impulse or recovery penalty.
env.num_envs = 4
del env._duck_last_push
data.root_link_vel_w = original.clone()
ft.random_push(env, torch.tensor([0, 2]), .4, .4, clean_stride=2)
assert not hasattr(env, "_duck_last_push")
ft.random_push(env, None, .4, .4, clean_stride=2)
torch.testing.assert_close((data.root_link_vel_w - original)[:, :2].norm(dim=1), torch.tensor([0., .4, 0., .4]))
torch.testing.assert_close(ft.recovery_cost(env, "twist"), torch.tensor([0., .65, 0., .65]))
print("Mixed clean and disturbed environments passed")


command = torch.zeros(4, 3)
command[0, 0] = .2
env.command_manager.get_command = lambda name: command
data.projected_gravity_b = torch.zeros(4, 3)
data.projected_gravity_b[:, 2] = torch.tensor([-1., -.918, -.8, -.8])
data.root_link_ang_vel_b[:, 2] = .37
data.root_link_lin_vel_b[:, 1] = .12
env._duck_last_push = steps - torch.tensor([5, 12, 36, -1])
torch.testing.assert_close(ft.transient_risk(env, "twist"), torch.tensor([2., 1., 0., 0.]))
print("Post-push straight tracking, tilt and inactive windows passed")
