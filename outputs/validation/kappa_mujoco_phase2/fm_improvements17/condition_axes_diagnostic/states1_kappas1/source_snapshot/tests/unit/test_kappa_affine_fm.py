import math

import torch

from rlharness.experiments.kappa_affine_fm import AffineFMNet


class Zero(torch.nn.Module):
    def forward(self, x, r, t, condition):
        return x * 0


def conditions(n, k):
    rank = torch.linspace(.001, .999, 129).expand(n, -1) * 2 - 1
    return torch.cat([rank, torch.full((n, 1), math.log(k) / math.log(8))], -1)


def test_affine_field_matches_its_fm_displacement_at_every_time():
    field = AffineFMNet(Zero()).double()
    condition = conditions(19, 8).double()
    mean, scale = field.moments(condition)
    noise = torch.randn(19, 1, dtype=torch.double)
    target = mean + scale * noise
    t = torch.linspace(0, 1, 19, dtype=torch.double)[:, None]
    x = (1 - t) * noise + t * target
    assert torch.allclose(field(x, t * 0, t, condition), target - noise, atol=1e-12)


def test_kappa1_affine_identity_and_strength_chain_rule():
    field = AffineFMNet(Zero())
    condition = conditions(5, 1).requires_grad_()
    mean, scale = field.moments(condition)
    assert torch.equal(mean, torch.zeros_like(mean))
    assert torch.equal(scale, torch.ones_like(scale))
    noise, t = torch.randn(5, 1), torch.rand(5, 1)
    velocity = field(noise, torch.zeros_like(t), t, condition)
    assert torch.equal(velocity, torch.zeros_like(velocity))
    gradient = torch.autograd.grad(velocity.sum(), condition)[0]
    assert torch.isfinite(gradient).all()
    assert gradient[:, 129].abs().sum() > 0
