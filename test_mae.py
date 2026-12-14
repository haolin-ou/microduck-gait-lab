from types import SimpleNamespace
from unittest.mock import patch
import torch
import mae_finetune as ft

cmd = torch.tensor([[.2, 0., 0.], [0., 0., -.6], [0., 0., .6], [0., 0., 0.]])
data = SimpleNamespace(root_link_lin_vel_b=torch.tensor([[.2, 0., 2.], [.08, -.08, 0.], [0., 0., 0.], [10., 10., 0.]]),
                       root_link_ang_vel_b=torch.tensor([[1., 1., 0.], [0., 0., -.85], [0., 0., .35], [0., 0., 10.]]))
env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)},
                      command_manager=SimpleNamespace(get_command=lambda name: cmd))
torch.testing.assert_close(ft.tracking_cost(env, "twist"), torch.tensor([0., 1., 1/3, 6.]))
torch.testing.assert_close(ft.tracking_cost(env, "twist", 2.), torch.tensor([0., 4/3, 2/3, 8.]))
cfg = SimpleNamespace(rewards={})
with patch.object(ft, "apply_lateral_tracking", return_value=cfg):
    ft.configure(cfg, {"tracking_cost": 2.5})
    assert cfg.rewards["absolute_tracking"].weight == -2.5
    ft.configure(cfg, {"tracking_cost": 2.5, "yaw_cost_scale": 2.0})
    assert cfg.rewards["absolute_tracking"].params["yaw_scale"] == 2.
    for scale in [0, -1, 5, True, float("nan")]:
        try:
            ft.configure(cfg, {"tracking_cost": 1., "yaw_cost_scale": scale})
        except ValueError:
            continue
        raise AssertionError(scale)
    for value in [0, True, -1, 7, float("nan")]:
        try:
            ft.configure(cfg, {"tracking_cost": value})
        except ValueError:
            continue
        raise AssertionError(value)
print("tracking cost passed")
