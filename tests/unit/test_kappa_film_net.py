import pytest
import torch

from rlharness.experiments.kappa_film_net import FiLMTimeNet
from rlharness.experiments.kappa_fm_improvements import FeatureFlow, load_feature_flow
from rlharness.networks.critics import TwinQ
from rlharness.utils.normalization import NormSnapshot


def make_nonzero(model):
    with torch.no_grad():
        model.out.weight.normal_(std=.1)
        model.conditioner[-1].weight.normal_(std=.02)


def test_film_initial_zero_field_and_matched_parameter_budget():
    film = FeatureFlow({"obs_dim": 9, "feature_mode": "q_curve", "condition_arch": "film"})
    concat = FeatureFlow({"obs_dim": 9, "feature_mode": "q_curve", "hidden": [256, 256, 256]})
    a = sum(p.numel() for p in film.flow.parameters())
    b = sum(p.numel() for p in concat.flow.parameters())
    assert abs(a / b - 1) < .001
    x, r, t, condition = torch.randn(4, 1), torch.zeros(4, 1), torch.ones(4, 1), torch.randn(4, 261)
    assert torch.equal(film.net(x, r, t, condition), torch.zeros_like(x))


def test_film_jvp_and_condition_parameter_mixed_derivatives():
    torch.manual_seed(31)
    model = FiLMTimeNet(1, 5, hidden=[8, 8], condition_hidden=12).double()
    make_nonzero(model)
    x, r, t, condition = [v.requires_grad_() for v in
                          [torch.randn(4, 1, dtype=torch.double), torch.rand(4, 1, dtype=torch.double),
                           torch.rand(4, 1, dtype=torch.double), torch.randn(4, 5, dtype=torch.double)]]
    output = model(x, r, t, condition)
    gradients = torch.autograd.grad(output.sum(), (x, r, t, condition), create_graph=True)
    assert all(torch.isfinite(v).all() and v.abs().sum() > 0 for v in gradients)
    _, jvp = torch.func.jvp(lambda xx, tt: model(xx, r, tt, condition), (x, t), (torch.ones_like(x), torch.ones_like(t)))
    assert torch.allclose(jvp, gradients[0] + gradients[2], atol=1e-12)
    gradients[-1].square().mean().backward()
    assert torch.isfinite(model.conditioner[-1].weight.grad).all()
    assert model.conditioner[-1].weight.grad.abs().sum() > 0


def test_film_feature_state_chain_rule_anchor_and_checkpoint(tmp_path):
    network = TwinQ(9, 1, [256, 256], layer_norm=True)
    spec = {"obs_dim": 9, "feature_mode": "q_curve", "curve_points": 17, "curve_transform": "soft_rank",
            "condition_arch": "film", "hidden": [8, 8], "condition_hidden": 12, "anchor": True}
    actor = FeatureFlow(spec, network)
    make_nonzero(actor.net.inner)
    obs, kappa, z = torch.randn(3, 9, requires_grad=True), torch.full((3,), 4., requires_grad=True), torch.randn(3, 1)
    out = actor.net(z, torch.zeros_like(z), torch.ones_like(z), actor.condition(obs, kappa))
    gs, gk = torch.autograd.grad(out.sum(), (obs, kappa))
    assert torch.isfinite(gs).all() and gs.abs().sum() > 0
    assert torch.isfinite(gk).all() and gk.abs().sum() > 0
    assert torch.equal(actor.sample(obs, 1, noise=z), z.tanh())
    norm = NormSnapshot(torch.zeros(9), torch.ones(9), 10, 0)
    path = tmp_path / "film.pt"
    torch.save({"kind": "feature_flow.v1", "spec": spec, "actor": actor.state_dict(), "norm": norm.__dict__}, path)
    restored = load_feature_flow(path)[0]
    assert torch.equal(actor.sample(obs, 4, noise=z), restored.sample(obs, 4, noise=z))
    assert all(not p.requires_grad for p in restored.score_network.parameters())


def test_film_rejects_malformed_shape_and_unknown_architecture():
    model = FiLMTimeNet(1, 5, hidden=[8], condition_hidden=12)
    with pytest.raises(ValueError, match="invalid FiLM"):
        model(torch.zeros(3, 1), torch.zeros(3), torch.zeros(3, 1), torch.zeros(3, 5))
    with pytest.raises(ValueError, match="unknown conditioning"):
        FeatureFlow({"obs_dim": 9, "condition_arch": "unknown"})
