from types import SimpleNamespace
from pathlib import Path
import json
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
import mjlab_microduck
from quiet_finetune import split_com, configure_training

calls = []
def record(env, ids, ranges, **kwargs):
    calls.append((ids.tolist(), ranges))
f = split_com(record, .5)
f(SimpleNamespace(num_envs=8), torch.tensor([1, 7, 2, 4]), (-.015, .015))
assert calls == [([1, 2], (-.003, .003)), ([7, 4], (-.015, .015))]
req = json.loads(Path("walk-stage2-mass20x1-2080ti.json").read_text())
cfg = configure_training(load_env_cfg(req["task"], play=False), req)
cfg.scene.num_envs = 8
env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
try:
    env.common_step_counter = 100000
    env.reset()
    env.step(torch.zeros((8, env.action_manager.total_action_dim)))
    delta = (env.sim.model.body_ipos - env.sim.get_default_field("body_ipos")).abs()
    print(delta.amax(dim=(1,2)))
    assert delta[:4].max() < .00301 and delta[4:].max() > .003
    print("Mixed CoM scene passed")
finally:
    env.close()
