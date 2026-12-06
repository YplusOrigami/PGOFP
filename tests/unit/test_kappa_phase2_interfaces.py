"""Legacy priors, native PPO references, and high-dimensional transport derivatives."""

import json
import shutil

import numpy as np
import pytest
import torch

from rlharness.algorithms.best_of_kappa.learner import Reference
from rlharness.algorithms.best_of_kappa.ppo_reference import PPOReference
from rlharness.controllers.artifacts import save_prior_artifact, load_prior_artifact
from rlharness.experiments.kappa_student_loss import (
    teacher_transport_jacobian,
    grouped_transport_jacobian_loss,
)
from rlharness.algorithms.best_of_kappa.policy import ConditionalFlow
from rlharness.networks.gaussian_policy import TanhGaussianPolicy


def test_legacy_artifact_and_self_contained_native_ppo_reference(tmp_path):
    torch.manual_seed(3)
    policy = TanhGaussianPolicy(4, 1, (8, 8))
    mean = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    std = np.array([0.3, 0.7, 1.1, 2.0], np.float32)
    path = save_prior_artifact(
        tmp_path / "prior",
        weights={"policy": policy.state_dict()},
        normalizer={"mean": mean, "std": std, "clip": 10.0},
        config={"hidden_dims": [8, 8], "activation": "tanh"},
        env_id="test",
        obs_dim=4,
        action_dim=1,
        action_low=[-1],
        action_high=[1],
    )
    m = json.loads((path / "manifest.json").read_text())
    m["schema"] = "pgofp.prior_artifact.v1"
    (path / "manifest.json").write_text(json.dumps(m))
    before = (path / "manifest.json").read_bytes()
    artifact = load_prior_artifact(path)
    reference = PPOReference.from_artifact(path, "test", 4, 1)
    obs = torch.randn(5, 4)
    raw = obs.repeat_interleave(3, 0)
    expected = policy.sample(
        ((raw - torch.tensor(mean)) / torch.tensor(std)).clamp(-10, 10), torch.Generator().manual_seed(17)
    )[1]
    actual = reference.sample(obs, 3, torch.Generator().manual_seed(17))
    assert torch.equal(actual.reshape(-1, 1), expected)
    assert (
        artifact.content_hash == reference.artifact_hash and (path / "manifest.json").read_bytes() == before
    )
    snapshot = reference.state_dict()
    shutil.rmtree(path)
    restored = Reference.load(snapshot, 4, 1, {}, "cpu")
    assert torch.equal(actual, restored.sample(obs, 3, torch.Generator().manual_seed(17)))
    assert not any(p.requires_grad for p in restored.policy.parameters())


def test_high_dimensional_state_jacobian_matches_directional_finite_difference():
    torch.manual_seed(4)
    teacher = ConditionalFlow(9, 1, hidden=(8,), method="flow_matching", ode_steps=4).double()
    with torch.no_grad():
        for p in teacher.parameters():
            p.uniform_(-0.2, 0.2)
    teacher.requires_grad_(False)
    obs = torch.randn(3, 9, dtype=torch.float64) * 0.1
    noise = torch.randn(3, 1, dtype=torch.float64) * 0.1
    direction = torch.randn_like(obs)
    eps = 1e-5
    _, j = teacher_transport_jacobian(teacher, obs, 4, noise)

    def latent(o):
        return torch.atanh(teacher.sample(o, 4, noise=noise).clamp(-0.999, 0.999))

    fd = (latent(obs + eps * direction) - latent(obs - eps * direction)) / (2 * eps)
    assert j.shape == (3, 11)
    assert torch.allclose((j[:, 1:10] * direction).sum(-1), fd[:, 0], atol=1e-8, rtol=1e-6)


def test_grouped_derivative_loss_is_invariant_to_repeated_state_dimensions():
    target = torch.zeros(4, 3)
    prediction = torch.ones(4, 3, requires_grad=True)
    w = torch.ones(4, 1)
    small = grouped_transport_jacobian_loss(prediction, target, w, 1)
    big_prediction = torch.cat([prediction[:, :1], prediction[:, 1:2].expand(4, 9), prediction[:, 2:]], -1)
    big = grouped_transport_jacobian_loss(big_prediction, torch.zeros_like(big_prediction), w, 9)
    assert torch.equal(small, big)
    big.backward()
    assert torch.isfinite(prediction.grad).all()


def test_ppo_residual_q_recovers_native_noise_and_does_not_optimize_reference(tmp_path):
    from rlharness.experiments.kappa_residual_q import PPOResidualTwinQ
    from rlharness.utils.normalization import NormSnapshot
    from rlharness.utils.torch_utils import freeze

    policy = freeze(TanhGaussianPolicy(4, 1, (8,)))

    class Ref:
        pass

    ref = Ref()
    ref.policy = policy
    ref.norm = NormSnapshot(torch.zeros(4), torch.ones(4), 10.0, 0)
    critic = PPOResidualTwinQ(4, 1, [8, 8], ref, ref.norm)
    obs = torch.randn(8, 4)
    mu, ls = policy.dist_params(obs)
    noise = torch.linspace(-2, 2, 8)[:, None]
    actions = (mu + ls.exp() * noise).tanh()
    assert torch.allclose(critic.action_features(obs, actions), noise, atol=1e-5)
    assert not {id(p) for p in policy.parameters()} & {id(p) for p in critic.parameters()}


@pytest.mark.parametrize("sign", [1, -1])
def test_mc_ranking_diagnostic_distinguishes_correct_and_reversed_order(sign):
    from rlharness.experiments.kappa_mujoco_fqe import score_fqe_probe
    from rlharness.utils.normalization import NormSnapshot

    class Critic:
        def __call__(self, obs, a):
            return sign * a[..., 0], sign * a[..., 0]

    a = np.arange(4, dtype=np.float32)[None, :, None]
    noise = np.linspace(-0.1, 0.1, 8)
    probe = {
        "obs": np.zeros((1, 1), np.float32),
        "actions": a,
        "returns": a[..., 0, None] + noise,
        "indices": np.array([12]),
    }
    norm = NormSnapshot(torch.zeros(1), torch.ones(1), 10.0, 0)
    report = score_fqe_probe(Critic(), norm, probe)
    assert report["reliable_pair_coverage"] == 1
    assert report["reliable_pair_accuracy"] == (1 if sign == 1 else 0)


def test_scientific_actor_stage_rejects_unqualified_scorer(tmp_path):
    from rlharness.experiments.kappa_mujoco_actor import choose_scorer

    (tmp_path / "protocol.json").write_text(json.dumps({"scientific_acceptance": True}))
    with pytest.raises(ValueError, match="ranking qualification"):
        choose_scorer(tmp_path)
    assert not (tmp_path / "label_bank.pt").exists()


def test_phase2_report_ignores_external_drive_metadata_files(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "phase2_cli", Path(__file__).resolve().parents[2] / "scripts/run_kappa_mujoco_phase2.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "protocol.json").write_text(json.dumps({"scientific_acceptance": True}))
    directory = tmp_path / "direct_validation"
    directory.mkdir()
    (directory / "._metadata.json").write_bytes(b"\x00\xb0\xff")
    result = module.report(tmp_path)
    assert result["direct_validation"] == {} and not result["fqe_qualified"]
