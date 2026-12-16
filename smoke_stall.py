"""Check both reversal directions in an actual training scene."""
from pathlib import Path
import json
import torch
import mjlab.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from training.official_adapter import register_tasks
from stall_finetune import configure

register_tasks()
request = json.loads(Path(__file__).with_name("walk-stage2-switch16x6-2080ti.json").read_text())
request["reversal_fraction"] = 1.
request["slow_fraction"] = 1.
request["turn_stall_weight"] = 4.
cfg = configure(load_env_cfg(request["task"], play=False), request)
cfg.scene.num_envs = 4
env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
try:
    env.reset()
    term = env.command_manager.get_term("twist")
    term.vel_command_b[:, 2] = torch.tensor([.6, -.6, -.6, .6])
    before = term.vel_command_b.clone()
    ids = torch.tensor([1, 3])
    term._resample_command(ids)
    v = term.vel_command_b
    assert (v[ids, 2] * before[ids, 2] < 0).all()
    assert (v[ids, 2].abs() >= .45).all() and (v[ids, 2].abs() <= .8).all()
    assert not term.is_standing_env[ids].any() and not v[ids, :2].any()
    torch.testing.assert_close(v[[0, 2]], before[[0, 2]])
    torch.testing.assert_close(term.vel_command_w[ids], v[ids])
    term.vel_command_b[[0, 2], 2] = 0.
    other = torch.tensor([0, 2])
    term._resample_command(other)
    term._update_command()
    assert ((v[other, 0] >= .14) & (v[other, 0] <= .28)).all()
    assert not v[other, 1:].any()
    assert (v[ids, 2] * before[ids, 2] < 0).all()
    torch.testing.assert_close(term.vel_command_w[other], v[other])
    print("Slow straight commands and simultaneous turns passed")
    env.step(torch.zeros((4, env.action_manager.total_action_dim)))
    assert hasattr(env, "_duck_no_step")
    print("Bidirectional reversal and unselected environment tests passed")
finally:
    env.close()
