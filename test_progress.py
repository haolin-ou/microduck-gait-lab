from types import SimpleNamespace
from unittest.mock import patch

import torch
import progress_finetune as ft

target = torch.tensor([[0., 0., -.6], [0., 0., .6], [0., 0., 0.]])
velocity = torch.zeros_like(target)
data = SimpleNamespace(root_link_ang_vel_b=velocity)
env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, step_dt=.02,
                      episode_length_buf=torch.ones(3, dtype=torch.long),
                      command_manager=SimpleNamespace(get_command=lambda name: target))
score = ft.yaw_progress(env, "twist")
assert score[0] == score[1] < .02 and score[2] == 1
env.episode_length_buf += 1
velocity.copy_(target)
for _ in range(32):
    score = ft.yaw_progress(env, "twist")
assert score[0] == score[1] > 1.49
target[0, 2] = .6
velocity[1, 2] = 0.
env.episode_length_buf[1] = 0
velocity[2, 2] = float("nan")
score = ft.yaw_progress(env, "twist")
assert torch.isfinite(score).all() and score.max() < .02
with patch.object(ft, "configure_base", return_value=SimpleNamespace(rewards={})):
    cfg = ft.configure(None, {"yaw_progress_weight": 2.})
    assert cfg.rewards["yaw_progress"].weight == 2.
    for bad in (0., -1., 7., True, float("nan")):
        try:
            ft.configure(None, {"yaw_progress_weight": bad})
        except ValueError:
            continue
        raise AssertionError(bad)
env.episode_length_buf.zero_()
target[0, 2] = .6
target[1, 2] = -.6
velocity.zero_()
stopped = ft.yaw_progress(env, "twist", 2.)
velocity[:, 2] = .5 * target[:, 2]
partial = ft.yaw_progress(env, "twist", 2.)
velocity.copy_(target)
full = ft.yaw_progress(env, "twist", 2.)
assert stopped[0] < partial[0] < full[0]
for result in (stopped, partial, full):
    assert result[0] == result[1] and result[2] == 1.
velocity.neg_()
wrong_way = ft.yaw_progress(env, "twist", 2.)
assert wrong_way[0] == wrong_way[1] < stopped[0]
print("yaw progress, command switch and independent resets passed")
