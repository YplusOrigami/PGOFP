import pytest
import torch

from rlharness.experiments.kappa_fm_improvements import load_feature_flow
from rlharness.experiments.kappa_rank_transport import RankTransport, load_rank_transport
from rlharness.experiments.kappa_student_loss import teacher_transport_jacobian
from rlharness.utils.normalization import NormSnapshot


def spec(obs_dim=3):
    return {"obs_dim": obs_dim, "curve_transform": "soft_rank", "curve_points": 9,
            "rank_points": 17, "rank_temperature": .0003, "transport_points": 257}


def test_rank_transport_analytic_jacobians_match_autograd_including_log_strength():
    actor = RankTransport(spec())
    features = torch.linspace(-.85, .85, 9, dtype=torch.double)
    feature_jacobian = torch.randn(9, 3, dtype=torch.double) * .1
    noise = torch.tensor([[-1.2], [-.2], [.7], [1.5]], dtype=torch.double)
    target, actual = actor.transport_with_jacobian(features, feature_jacobian, 4, noise)
    f = features[None].expand(len(noise), -1).clone().requires_grad_()
    k = torch.full((len(noise),), 4., dtype=torch.double, requires_grad=True)
    z = noise.clone().requires_grad_()
    output = actor.latent_from_features(f, k, z)
    gz, gf, gk = torch.autograd.grad(output.sum(), (z, f, k))
    expected = torch.cat([gz, gf @ feature_jacobian, gk[:, None] * k.detach()[:, None]], -1)
    assert torch.allclose(target, output, atol=1e-12)
    assert torch.allclose(actual, expected, rtol=1e-9, atol=1e-10)
    assert (actual[:, 0] > 0).all()


def test_rank_transport_identity_state_independence_and_clipped_derivatives():
    actor = RankTransport(spec())
    f, jf = torch.linspace(-.8, .8, 9), torch.randn(9, 3)
    noise = torch.tensor([[-1.], [0.], [1.], [7.]])
    y, jac = actor.transport_with_jacobian(f, jf, 1, noise)
    assert torch.allclose(y[:3], noise[:3], atol=1e-6)
    assert torch.equal(jac[:, 1:4], torch.zeros_like(jac[:, 1:4]))
    assert torch.allclose(jac[:3, 0], torch.ones(3), atol=1e-6)
    assert torch.isfinite(jac).all() and jac[:3, -1].abs().sum() > 0
    assert torch.equal(jac[3], torch.zeros_like(jac[3]))
    obs = torch.randn(4, 3)
    assert torch.equal(actor.sample(obs, 1, noise=noise), noise.tanh())


def test_rank_encoder_state_chain_rule_checkpoint_and_fm_guard(tmp_path):
    torch.manual_seed(57)
    model = RankTransport({**spec(9), "rank_temperature": .03})
    obs = torch.randn(1, 9)
    f, jf = model.encoding_with_state_jacobian(obs)
    assert jf.shape == (9, 9) and torch.isfinite(jf).all() and jf.abs().sum() > 0
    noise = torch.tensor([[-.8], [0.], [.8]])
    targets, jac = model.transport_with_jacobian(f, jf, 4, noise)
    assert torch.isfinite(targets).all() and torch.isfinite(jac).all()
    direct = model.sample(obs.expand(3, -1), 4, noise=noise)
    assert torch.allclose(targets.tanh(), direct, atol=1e-6)
    path = tmp_path / "rank.pt"
    norm = NormSnapshot(torch.zeros(9), torch.ones(9), 10, 0)
    torch.save({"kind": "rank_transport.v1", "actor": model.state_dict(), "spec": model.spec,
                "norm": norm.__dict__}, path)
    restored = load_rank_transport(path)[0]
    assert torch.equal(restored.sample(obs.expand(3, -1), 4, noise=noise), direct)
    assert all(not p.requires_grad for p in restored.parameters())
    with pytest.raises(ValueError, match="feature-flow checkpoint required"):
        load_feature_flow(path)
    with pytest.raises(ValueError, match="scalar contextual FM"):
        teacher_transport_jacobian(restored, obs.expand(3, -1), 4, noise)


def test_rank_transport_rejects_out_of_domain_strength():
    actor = RankTransport(spec())
    with pytest.raises(ValueError, match="within"):
        actor.sample(torch.zeros(2, 3), 9)
    with pytest.raises(ValueError, match="one encoded state"):
        actor.transport_with_jacobian(torch.zeros(2, 9), torch.zeros(9, 3), 4, torch.zeros(2, 1))
