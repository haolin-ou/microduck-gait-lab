import torch
from anchor_finetune import anchor_updates


class Actor(torch.nn.Linear):
    is_recurrent = False

    def forward(self, x, stochastic_output=False):
        value = super().forward(x)
        if stochastic_output:
            self.output_distribution_params = (value, torch.ones_like(value))
        return value


class Stub:
    def __init__(self):
        self.actor = Actor(2, 2, bias=False)
        self.x = torch.eye(2)

    def act(self):
        return self.actor(self.x)

    def update(self):
        self.actor.zero_grad()
        self.actor(self.x, stochastic_output=True).sum().backward()
        return {}


agent = Stub()
original = Stub.update
with anchor_updates(Stub, .05):
    with torch.inference_mode():
        reference = agent.act()
    assert agent.update()["reference_action_rmse"] == 0
    with torch.no_grad():
        agent.actor.weight.add_(torch.tensor([[-.02, .3], [.04, -.2]]))
    before = agent.actor.weight.detach().clone().requires_grad_(True)
    mean = agent.x @ before.T
    deviation = (mean - reference) / .09
    loss = mean.sum() + .05 * torch.nn.functional.huber_loss(
        deviation, torch.zeros_like(deviation), reduction="sum") / 2
    loss.backward()
    for _ in range(2):
        assert agent.update()["reference_action_rmse"] > .1
        torch.testing.assert_close(agent.actor.weight.grad, before.grad)
        assert not agent.actor._forward_hooks
assert Stub.update is original
agent.update()
torch.testing.assert_close(agent.actor.weight.grad, torch.ones(2, 2))
print("Reference gradient, teacher immutability and hook cleanup passed")
