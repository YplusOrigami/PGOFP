from types import SimpleNamespace

import pytest
import torch

from rlharness.experiments import kappa_quantile_flow as experiment
from rlharness.experiments.kappa_fm_improvements import load_feature_flow
from rlharness.experiments.kappa_student_loss import teacher_transport_jacobian
from rlharness.networks.critics import TwinQ
from rlharness.utils.normalization import NormSnapshot


def test_quantile_map_is_monotone_with_exact_identity_and_kappa_derivative():
    model = experiment.MonotoneQuantileNet(5, 13, hidden=[8], points=17)
    with torch.no_grad():
        model.net.out.weight.normal_(std=.3)
        model.net.out.bias.normal_(std=.3)
    noise = torch.linspace(-5, 5, 101)[:, None].requires_grad_()
    condition = torch.randn(1, 13).expand(len(noise), -1).clone()
    condition[:, 5] = 1
    result = model.one_step(noise, condition)
    assert (result.diff(dim=0) > 0).all()
    derivative = torch.autograd.grad(result.sum(), noise)[0]
    assert torch.isfinite(derivative).all() and (derivative > 0).all()
    condition[:, 5] = 0
    condition.requires_grad_()
    identity = model.one_step(noise, condition)
    assert torch.equal(identity, noise)
    boundary = torch.autograd.grad(identity.sum(), condition)[0][:, 5]
    assert torch.isfinite(boundary).all() and boundary.abs().sum() > 0


def test_quantile_interpolation_reproduces_affine_maps_including_tails():
    model = experiment.MonotoneQuantileNet(2, 7, hidden=[8], points=17)
    noise = torch.linspace(-6, 6, 100)[:, None]
    residual = (.4 - .7 * model.source_knots.double())[None].expand(len(noise), -1)
    output = model.interpolate(noise, residual)
    assert torch.allclose(output, .4 + .3 * noise, atol=1e-6)


def test_quantile_checkpoint_is_distinct_and_cannot_bypass_fm_teacher_guard(tmp_path):
    spec = {"obs_dim": 9, "feature_mode": "q_curve", "curve_points": 17, "curve_transform": "soft_rank",
            "hidden": [8], "points": 17, "anchor": True}
    actor = experiment.QuantileFeatureFlow(spec)
    with torch.no_grad():
        actor.net.net.out.weight.normal_(std=.02)
    obs, kappa, noise = torch.randn(3, 9, requires_grad=True), torch.full((3,), 4., requires_grad=True), torch.randn(3, 1)
    prediction = actor.latent(obs, kappa, noise)
    gs, gk = torch.autograd.grad(prediction.sum(), (obs, kappa))
    assert torch.isfinite(gs).all() and gs.abs().sum() > 0
    assert torch.isfinite(gk).all() and gk.abs().sum() > 0
    assert torch.equal(actor.sample(obs, 1, noise=noise), noise.tanh())
    norm = NormSnapshot(torch.zeros(9), torch.ones(9), 10, 0)
    path = tmp_path / "quantile.pt"
    torch.save({"kind": "quantile_feature_flow.v1", "actor": actor.state_dict(), "spec": spec,
                "norm": norm.__dict__}, path)
    restored = experiment.load_quantile_flow(path)[0]
    assert torch.equal(actor.sample(obs, 4, noise=noise), restored.sample(obs, 4, noise=noise))
    with pytest.raises(ValueError, match="feature-flow checkpoint required"):
        load_feature_flow(path)
    with pytest.raises(ValueError, match="scalar contextual FM"):
        teacher_transport_jacobian(actor, obs, 4, noise)


def compare(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for k in left:
            compare(left[k], right[k])
    elif isinstance(left, list):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            compare(a, b)
    else:
        assert left == right


def test_quantile_interrupted_training_restores_optimizer_ema_and_rng(tmp_path, monkeypatch):
    g = torch.Generator().manual_seed(51)
    norm = NormSnapshot(torch.zeros(9), torch.ones(9), 10, 0)
    torch.save({"targets": torch.randn(16, 64, generator=g).tanh(),
                "obs_raw": torch.randn(4, 9, generator=g), "train_kappas": [1, 2, 4, 8],
                "norm": norm.__dict__}, tmp_path / "label_bank.pt")
    critic = TwinQ(9, 1, [256, 256], layer_norm=True)
    monkeypatch.setattr(experiment, "load_actor_scorer", lambda *a: (SimpleNamespace(base=SimpleNamespace(network=critic)), None, None))
    spec = {"name": "resume", "obs_dim": 9, "feature_mode": "q_curve", "curve_points": 17,
            "curve_transform": "soft_rank", "hidden": [8], "points": 9, "steps": 4, "check_every": 2}

    @torch.no_grad()
    def validate(model, *args, **kwargs):
        return {"worst_error": float(model.sample(torch.zeros(4, 9), 4, noise=torch.ones(4, 1)).square().mean())}

    monkeypatch.setattr(experiment, "distribution_validation", validate)
    experiment.fit_quantile_flow(tmp_path, tmp_path / "full", spec)
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("interrupted after saved checkpoint")
        return validate(*args, **kwargs)

    monkeypatch.setattr(experiment, "distribution_validation", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        experiment.fit_quantile_flow(tmp_path, tmp_path / "partial", spec)
    monkeypatch.setattr(experiment, "distribution_validation", validate)
    experiment.fit_quantile_flow(tmp_path, tmp_path / "partial", spec)
    compare(torch.load(tmp_path / "full/last.pt", weights_only=False), torch.load(tmp_path / "partial/last.pt", weights_only=False))
