"""A stateless random-policy baseline, demonstrating an external agent plugin.

python -m rlharness train 'plugins=[examples.plugins.random_policy]' \
    algorithm=random_policy env=toy experiment=smoke
"""
import torch

from rlharness.api import ActionResult, BaseAgent, UpdateResult, register_algorithm


@register_algorithm("random_policy", updates=False,
                    defaults={"forces": {"source.kind": "gaussian"}},
                    description="Uniform random actions; no gradient updates")
class RandomPolicy(BaseAgent):
    def __init__(self, cfg, env_spec, builder, device):
        self.dim, self.device = env_spec.action_dim, device

    @torch.no_grad()
    def act(self, ctx, spec, norm, generator, *, deterministic=False, K=1):
        shape = (len(ctx), self.dim)
        action = torch.zeros(shape, device=self.device) if deterministic else (
            2 * torch.rand(shape, generator=generator, device=self.device) - 1)
        z = torch.atanh(action.clamp(-0.999, 0.999))
        return ActionResult(action_norm=action, z=z, eps=z)

    def update(self, batch, uctx):
        return UpdateResult({}, False)

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        pass
