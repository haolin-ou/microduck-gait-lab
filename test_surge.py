from types import SimpleNamespace
import torch
from surge_finetune import surge_cost

target = torch.zeros(8, 3)
target[:, 2] = torch.tensor([.6, -.6, 0., 0., 0., 0., .6, -.6])
vel = target.clone()
vel[:, 2] += torch.tensor([1.25, -1.25, 1.25, 1.25, 1.25, 1.25, .1, float("nan")])
env = SimpleNamespace(step_dt=.02, episode_length_buf=torch.tensor([10, 19, 20, 34, 35, 0, 12, 12]),
                      scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=vel))},
                      command_manager=SimpleNamespace(get_command=lambda _: target))
assert not surge_cost(env, "twist").any()
env._duck_last_push = torch.full((8,), 10)
torch.testing.assert_close(surge_cost(env, "twist"),
                           torch.tensor([1., 1., .4, .4, 0., 0., 0., 3.75 ** 2]))
print("Yaw spike direction, timing, outlier and reset checks passed")
