from types import SimpleNamespace
import torch
from stall_finetune import turn_stall

target = torch.zeros(8, 3)
target[:, 2] = torch.tensor([.6, -.6, 0., .6, .6, .6, -.6, -.6])
vel = torch.zeros_like(target)
vel[6:, 2] = torch.tensor([-.6, -.3])
air = torch.tensor([[0., 0.], [0., 0.], [0., 0.], [.1, .1], [0., .01], [.31, 0.], [0., 0.], [0., 0.]])
env = SimpleNamespace(step_dt=.02, episode_length_buf=torch.ones(8, dtype=torch.long),
                      scene={"robot": SimpleNamespace(data=SimpleNamespace(root_link_ang_vel_b=vel)),
                             "feet_ground_contact": SimpleNamespace(data=SimpleNamespace(current_air_time=air))},
                      command_manager=SimpleNamespace(get_command=lambda _: target))
for i in range(21):
    cost = turn_stall(env, "twist")
    if i < 9:
        assert not cost.any()
    env.episode_length_buf += 1
torch.testing.assert_close(cost, torch.tensor([1., 1., 0., 1., 1., 1., 0., .5]))
air[0, 0] = .06
air[1, 1] = .06
env.episode_length_buf[3] = 0
target[4, 2] = 0.
torch.testing.assert_close(turn_stall(env, "twist"), torch.tensor([0., 0., 0., 0., 0., 1., 0., .5]))
print("Turn stall timing, stance, symmetry, tracking and reset passed")
