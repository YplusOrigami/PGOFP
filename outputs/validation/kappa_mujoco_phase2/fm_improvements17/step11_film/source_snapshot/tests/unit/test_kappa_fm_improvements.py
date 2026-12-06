import pytest
import torch

from rlharness.algorithms.best_of_kappa import ConditionalFlow
from rlharness.experiments.kappa_fm_improvements import FeatureFlow, latent_endpoint, weighted_fm_loss
from rlharness.networks.critics import TwinQ


def test_state_wrapper_matches_original_generator():
    spec = {"obs_dim": 9, "feature_mode": "state", "kappa_features": "log", "hidden": [8],
            "initialization_seed": 17017}
    wrapper = FeatureFlow(spec)
    torch.manual_seed(17017)
    original = ConditionalFlow(9, 1, hidden=[8], method="flow_matching", ode_steps=32,
                               kappa_max=8, fm_time_sampling="endpoint_mixture")
    obs, noise = torch.randn(4, 9), torch.randn(4, 1)
    assert torch.equal(wrapper.sample(obs, 4, noise=noise), original.sample(obs, 4, noise=noise))


def test_anchored_field_has_exact_kappa1_identity_and_differentiable_strength():
    actor = FeatureFlow({"obs_dim": 9, "hidden": [8], "anchor": True})
    with torch.no_grad():
        actor.net.inner.net.out.bias.fill_(.4)
    obs, noise = torch.randn(3, 9), torch.randn(3, 1)
    assert torch.equal(actor.sample(obs, 1, noise=noise), noise.tanh())
    kappa = torch.ones(3, requires_grad=True)
    condition = actor.condition(obs, kappa)
    output = actor.net.one_step(noise, condition)
    derivative = torch.autograd.grad(output.sum(), kappa)[0]
    assert torch.isfinite(derivative).all() and (derivative != 0).all()


@pytest.mark.parametrize("mode", ["q_curve", "q_state"])
def test_frozen_features_keep_encoder_and_state_chain_rule(mode):
    critic = TwinQ(9, 1, [256, 256], layer_norm=True)
    actor = FeatureFlow({"obs_dim": 9, "feature_mode": mode, "hidden": [8], "curve_points": 17}, critic)
    obs = torch.randn(2, 9, requires_grad=True)
    features = actor.features(obs)
    assert features.shape == (2, 17 if mode == "q_curve" else 521)
    gradient = torch.autograd.grad(features.square().sum(), obs)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert all(not p.requires_grad for p in actor.score_network.parameters())
    with torch.no_grad():
        repeated = obs[:1].expand(4, -1)
        assert torch.equal(actor.features(repeated), actor._features(repeated[:1]).expand(4, -1))


def test_endpoint_solver_matches_inference_and_backpropagates():
    actor = FeatureFlow({"obs_dim": 9, "hidden": [8], "kappa_features": "log_scale"})
    obs, noise = torch.randn(4, 9), torch.randn(4, 1)
    endpoint = latent_endpoint(actor.flow, obs, 4, noise)
    assert torch.equal(endpoint.detach().tanh(), actor.sample(obs, 4, noise=noise))
    endpoint.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.flow.parameters())


def test_unit_density_weights_preserve_original_fm_loss_and_rng():
    model = FeatureFlow({"obs_dim": 9, "hidden": [8]}).flow
    obs, noise, targets = torch.randn(13, 9), torch.randn(13, 1), torch.randn(13, 1).tanh()
    g1, g2 = torch.Generator().manual_seed(31), torch.Generator().manual_seed(31)
    expected = model.loss(obs, 4, targets, g1, noise=noise)[0]
    actual = weighted_fm_loss(model, obs, 4, targets, noise, torch.ones_like(noise), g2)
    assert torch.equal(actual, expected)
    assert torch.equal(g1.get_state(), g2.get_state())
    expected_gradient = torch.autograd.grad(expected, tuple(model.parameters()))
    actual_gradient = torch.autograd.grad(actual, tuple(model.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(expected_gradient, actual_gradient))


def test_affine_conditioned_fm_retains_native_kappa1_and_serialization():
    network = TwinQ(9, 1, [256, 256], layer_norm=True)
    spec = {"obs_dim": 9, "hidden": [8], "feature_mode": "q_curve", "curve_points": 17,
            "curve_transform": "soft_rank", "anchor": True, "affine_precondition": True}
    model = FeatureFlow(spec, network)
    obs, noise = torch.randn(3, 9), torch.randn(3, 1)
    assert torch.equal(model.sample(obs, 1, noise=noise), noise.tanh())
    restored = FeatureFlow(spec)
    restored.load_state_dict(model.state_dict())
    assert torch.equal(model.sample(obs, 4, noise=noise), restored.sample(obs, 4, noise=noise))


@pytest.mark.parametrize("rank_points", [17, 65])
def test_soft_rank_features_are_positive_scale_invariant(rank_points):
    import copy

    network = TwinQ(9, 1, [256, 256], layer_norm=True)
    scaled = copy.deepcopy(network)
    with torch.no_grad():
        for head in (scaled.q1, scaled.q2):
            head.out.weight.mul_(2)
            head.out.bias.mul_(2)
    spec = {"obs_dim": 9, "feature_mode": "q_curve", "curve_points": 17,
            "rank_points": rank_points,
            "curve_transform": "soft_rank", "rank_temperature": .03, "hidden": [8]}
    a, b = FeatureFlow(spec, network), FeatureFlow(spec, scaled)
    obs = torch.randn(3, 9, requires_grad=True)
    first, second = a.features(obs), b.features(obs)
    assert torch.allclose(first, second, atol=1e-6)
    assert ((first >= -1) & (first <= 1)).all()
    gradient = torch.autograd.grad(first.square().sum(), obs)[0]
    assert torch.isfinite(gradient).all()
