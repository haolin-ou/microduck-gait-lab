from types import SimpleNamespace
import torch
from worst_finetune import worst_tracking

cmd = torch.zeros(5, 3)
cmd[0, 2] = -.6
lin = torch.zeros_like(cmd)
lin[1, 1] = .08
lin[2, 0] = .16
ang = torch.zeros_like(cmd)
ang[3, 2] = .25
ang[4, 2] = float("nan")
robot = SimpleNamespace(root_link_lin_vel_b=lin, root_link_ang_vel_b=ang)
env = SimpleNamespace(scene={"robot": SimpleNamespace(data=robot)}, step_dt=.02,
                      episode_length_buf=torch.ones(5, dtype=torch.long),
                      command_manager=SimpleNamespace(get_command=lambda _: cmd))
torch.testing.assert_close(worst_tracking(env, "twist"), torch.tensor([1.7, .3, 1.3, .3, 4.]))
cmd[0, 2] = 0.
lin.zero_()
ang.zero_()
env.episode_length_buf += 1
env.episode_length_buf[1] = 0
res = worst_tracking(env, "twist")
assert res[0] == res[1] == 0 and 0 < res[2] < 1.3 and 0 < res[3] < .3
for _ in range(35):
    res = worst_tracking(env, "twist")
assert not res.any()
print("Worst-axis tracking, independent reset, goal change, finite cost and decay passed")
