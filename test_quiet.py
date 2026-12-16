from types import SimpleNamespace
import torch
from rsl_rl.modules.distribution import GaussianDistribution
from quiet_finetune import quieter, rescale

class Agent:
    def act(self, x):
        return x + 1

original = Agent.act
for mode in ("scalar", "log"):
    dist = GaussianDistribution(4, init_std=.08, std_type=mode)
    agent = Agent()
    agent.actor = SimpleNamespace(distribution=dist)
    with quieter(Agent, .5):
        assert agent.act(1) == 2
        assert agent.act(3) == 4
    assert Agent.act is original
    dist.update(torch.zeros(2, 4))
    torch.testing.assert_close(dist.std, torch.full((2, 4), .04))
    for invalid in (0, -1, 1.25, True, float("nan")):
        try:
            rescale(dist, invalid)
        except ValueError:
            continue
        raise AssertionError(invalid)
print("Exploration tests passed")
