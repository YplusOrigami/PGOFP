import json
import shutil

import pytest
import torch

from rlharness.algorithms.best_of_kappa.policy import ConditionalFlow
from rlharness.experiments.kappa_reference_coordinates import (
    from_reference_coordinates,
    sample_generator_raw,
    to_reference_coordinates,
)
from rlharness.utils.normalization import NormSnapshot

from .test_kappa_fqe_clipping import fqe_inputs as fqe_inputs  # noqa: PLC0414 -- frozen PPO fixture


def test_reference_coordinate_round_trip_and_order(fqe_inputs):
    _, reference, _ = fqe_inputs
    obs = torch.randn(4, 4)
    with torch.no_grad():
        reference.policy.log_std.fill_(-3)
    noise = torch.linspace(-2, 2, 7)[None, :, None].expand(4, -1, -1)
    mean, ls = reference.policy.dist_params(reference.norm.normalize(obs))
    actions = (mean[:, None] + ls.exp()[:, None] * noise).tanh()
    pseudo = to_reference_coordinates(reference, obs, actions)
    assert torch.allclose(torch.atanh(pseudo), noise, atol=2e-6)
    assert torch.allclose(from_reference_coordinates(reference, obs, pseudo), actions, atol=1e-7)
    assert (pseudo[:, 1:] > pseudo[:, :-1]).all()


def test_zero_residual_student_is_native_ppo_and_uses_raw_observation(fqe_inputs):
    _, reference, _ = fqe_inputs
    actor = ConditionalFlow(4, 1, hidden=(8,), method="meanflow")
    norm = NormSnapshot(torch.ones(4) * 8, torch.ones(4) * 3, 1.0, 0)
    raw = torch.tensor([[2.0, 3, 4, 5], [30.0, -20, 1, 2]])
    noise = torch.tensor([[0.5], [-0.7]])
    mean, ls = reference.policy.dist_params(reference.norm.normalize(raw))
    expected = (mean + ls.exp() * noise).tanh()
    actual = sample_generator_raw(actor, norm, raw, 1, noise=noise, reference=reference)
    assert torch.allclose(actual, expected, atol=1e-7)
    assert all(not p.requires_grad for p in reference.policy.parameters())


def test_residual_coordinates_reject_reference_mixtures(fqe_inputs):
    _, reference, _ = fqe_inputs
    reference.exploration = 0.1
    with pytest.raises(ValueError, match="unmixed PPO"):
        to_reference_coordinates(reference, torch.zeros(2, 4), torch.zeros(2, 1))


def test_actor_scorer_keeps_qualified_mean_and_checks_binding(fqe_inputs, tmp_path):
    from rlharness.experiments.kappa_ensemble_fqe import fit_ensemble
    from rlharness.experiments.kappa_mujoco_actor import choose_scorer, load_actor_scorer
    from rlharness.experiments.kappa_mujoco_data import file_hash

    root, _, _ = fqe_inputs
    folder = tmp_path / "scorer"
    fit_ensemble(root, folder, "mean", steps=2)
    state = torch.load(folder / "best_ensemble.pt", weights_only=False)
    state["qualification"] = {"passed": True, "reliable_pair_accuracy": 0.75, "reliable_pair_coverage": 0.5}
    path = folder / "qualified_ensemble.pt"
    torch.save(state, path)
    p = json.loads((root / "protocol.json").read_text())
    p.update(scientific_acceptance=True, rank_accuracy_gate=0.7, reliable_pair_coverage_gate=0.1,
             scorer_backend="ensemble", scorer_checkpoint=str(path), scorer_data_root=str(root),
             scorer_checkpoint_sha256=file_hash(path), scorer_aggregation="mean")
    (root / "protocol.json").write_text(json.dumps(p))
    scorer, _, _ = load_actor_scorer(root)
    obs, action = torch.zeros(2, 4), torch.zeros(2, 3, 1)
    q1, q2 = scorer.base(obs, action)
    assert torch.equal(scorer.min_q(obs, action), (q1 + q2) / 2)
    p["scorer_aggregation"] = "min"
    (root / "protocol.json").write_text(json.dumps(p))
    with pytest.raises(ValueError, match="aggregation or training inputs"):
        choose_scorer(root)


def test_residual_fm_resume_and_sobolev_student_training(fqe_inputs, tmp_path):
    from rlharness.experiments.kappa_ensemble_fqe import fit_ensemble
    from rlharness.experiments.kappa_mujoco_actor import load_generator, train_fm, train_student
    from rlharness.experiments.kappa_mujoco_data import file_hash

    root, reference, _ = fqe_inputs
    folder = tmp_path / "critic"
    fit_ensemble(root, folder, "mean", steps=2)
    state = torch.load(folder / "best_ensemble.pt", weights_only=False)
    state["qualification"] = {"passed": True, "reliable_pair_accuracy": 0.75, "reliable_pair_coverage": 0.5}
    path = folder / "qualified_ensemble.pt"
    torch.save(state, path)
    p = json.loads((root / "protocol.json").read_text())
    p.update(scorer_backend="ensemble", scorer_checkpoint=str(path), scorer_data_root=str(root),
             scorer_checkpoint_sha256=file_hash(path), scorer_aggregation="mean",
             actor_coordinates="ppo_residual", fm_state_bank=2, label_bank=32,
             actor_hidden=[8], fm_steps=2, student_steps=2, student_noise_cache=4,
             train_kappas=[1, 2, 4, 8], evaluation_kappas=[1, 2, 3, 4, 6, 8])
    (root / "protocol.json").write_text(json.dumps(p))
    full = tmp_path / "full"
    shutil.copytree(root, full)
    train_fm(root)
    (root / "fm/summary.json").unlink()
    p["fm_steps"] = 4
    for destination in (root, full):
        (destination / "protocol.json").write_text(json.dumps(p))
        train_fm(destination)
    resumed = torch.load(root / "fm/last.pt", weights_only=False)
    uninterrupted = torch.load(full / "fm/last.pt", weights_only=False)
    assert all(torch.equal(v, uninterrupted["actor"][key]) for key, v in resumed["actor"].items())
    assert torch.equal(resumed["rng"], uninterrupted["rng"])
    train_student(root, sobolev=True)
    actor, norm, state = load_generator(root / "student_sobolev/best.pt")
    assert state["actor_coordinates"] == "ppo_residual"
    assert (root / "transport_cache.pt").exists()
    action = sample_generator_raw(actor, norm, torch.zeros(3, 4), 4, reference=reference)
    assert action.shape == (3, 1) and torch.isfinite(action).all()
