"""Feature expansion preserves warm policies; density scaling uses only teacher data."""

import copy

import pytest
import torch

from rlharness.algorithms.best_of_kappa.policy import ConditionalFlow
from rlharness.experiments.kappa_student_loss import load_transport_warm_start, transport_density_weights


@pytest.mark.parametrize("obs_dim", [1, 3])
def test_rich_feature_warm_start_preserves_policy_for_unseen_strengths(obs_dim):
    torch.manual_seed(5)
    old = ConditionalFlow(obs_dim, 2, hidden=(16, 16))
    with torch.no_grad():
        for p in old.parameters():
            p.uniform_(-0.3, 0.3)
    rich = ConditionalFlow(obs_dim, 2, hidden=(16, 16), kappa_features="log_scale")
    load_transport_warm_start(rich, {"actor": old.state_dict()})
    obs = torch.randn(64, obs_dim)
    noise = torch.randn(64, 2)
    k = torch.linspace(1, 16, 64)
    assert rich.condition(obs, k).shape == (64, 2 * obs_dim + 3)
    assert torch.allclose(old.sample(obs, k, noise=noise), rich.sample(obs, k, noise=noise), atol=1e-6)


def test_density_weights_respect_condition_scale_and_label_permutations():
    y = torch.linspace(-1, 1, 501)
    cache = torch.stack([y, 0.1 * y])[..., None].requires_grad_()
    weights = transport_density_weights(cache)
    assert weights.shape == cache.shape and not weights.requires_grad
    assert weights.mean() == pytest.approx(1.0)
    assert float(weights[1].mean() / weights[0].mean()) == pytest.approx(100.0, rel=0.01)
    order = torch.randperm(501)
    assert torch.allclose(transport_density_weights(cache[:, order]), weights[:, order])
    pred = torch.zeros_like(cache, requires_grad=True)
    (weights * (pred - cache.detach()).square()).mean().backward()
    assert cache.grad is None and pred.grad is not None


def test_duplicate_teacher_endpoints_have_finite_bounded_weights():
    w = transport_density_weights(torch.ones(2, 128, 1))
    assert torch.equal(w, torch.ones_like(w))


def test_rich_conditioning_restores_through_framework_learner():
    from rlharness.api import compose
    from rlharness.config.compose import to_container
    from rlharness.algorithms.best_of_kappa.learner import Learner

    cfg = compose(
        [
            "algorithm=best_of_kappa",
            "env=toy",
            "algorithm.params.hidden=[8,8]",
            "algorithm.params.critic_hidden=[8,8]",
            "algorithm.params.kappa_features=log_scale",
        ]
    )
    params = to_container(cfg)["algorithm"]["params"]
    original = Learner(2, 2, params, cfg, "cpu")
    restored = Learner(2, 2, params, cfg, "cpu")
    restored.load_state_dict(copy.deepcopy(original.state_dict()))
    obs = torch.randn(10, 2)
    noise = torch.randn(10, 2)
    assert torch.equal(original.actor.sample(obs, 6, noise=noise), restored.actor.sample(obs, 6, noise=noise))


@pytest.mark.parametrize("recipe", [{"kappa_features": "bad"}])
def test_invalid_features_rejected(recipe):
    with pytest.raises(ValueError):
        ConditionalFlow(1, 1, **recipe)


def test_frozen_teacher_transport_jacobian_matches_input_finite_differences():
    from rlharness.experiments.kappa_student_loss import teacher_transport_jacobian

    teacher = ConditionalFlow(1, 1, hidden=(8,), method="flow_matching", ode_steps=4).double()
    with torch.no_grad():
        for p in teacher.parameters():
            p.uniform_(-0.2, 0.2)
    teacher.requires_grad_(False)
    obs = torch.tensor([[0.2], [-0.3]], dtype=torch.float64)
    noise = torch.tensor([[-0.5], [0.4]], dtype=torch.float64)
    y, j = teacher_transport_jacobian(teacher, obs, 4.0, noise)
    eps = 1e-5

    def latent(o, k, z):
        return torch.atanh(teacher.sample(o, k, noise=z).clamp(-0.999, 0.999))

    dz = (latent(obs, 4.0, noise + eps) - latent(obs, 4.0, noise - eps)) / (2 * eps)
    ds = (latent(obs + eps, 4.0, noise) - latent(obs - eps, 4.0, noise)) / (2 * eps)
    dk = 4 * (latent(obs, 4 + eps, noise) - latent(obs, 4 - eps, noise)) / (2 * eps)
    assert torch.allclose(y, latent(obs, 4.0, noise), atol=1e-12)
    assert torch.allclose(j, torch.cat([dz, ds, dk], dim=1), atol=1e-8, rtol=1e-6)
    assert not y.requires_grad and not j.requires_grad
    assert all(p.grad is None for p in teacher.parameters())
