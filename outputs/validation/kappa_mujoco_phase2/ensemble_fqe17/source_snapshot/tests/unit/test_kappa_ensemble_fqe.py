import pytest
import torch

from rlharness.experiments.kappa_ensemble_fqe import (
    EnsembleScorer,
    ensemble_target,
    fit_ensemble,
    load_ensemble,
)
from rlharness.experiments.kappa_mujoco_fqe import fit_fqe

from .test_kappa_fqe_clipping import fqe_inputs as fqe_inputs  # noqa: PLC0414 -- reuse the frozen fixture


@pytest.mark.parametrize("rule,expected", [("min", [2.0, 2.0]), ("mean", [3.0, 2.0])])
def test_ensemble_bellman_target_stops_true_terminals_and_keeps_truncation(rule, expected):
    class Target(torch.nn.Module):
        raw_observations = True

        def forward(self, obs, actions):
            return torch.full((2, 3), 2.0, requires_grad=True), torch.full((2, 3), 6.0, requires_grad=True)

        def min_q(self, obs, actions):
            return torch.minimum(*self(obs, actions))

    batch = {"next_obs": torch.zeros(2, 4), "reward": torch.tensor([1.0, 2.0]),
             "terminated": torch.tensor([0.0, 1.0]), "truncated": torch.tensor([1.0, 0.0])}
    y = ensemble_target(batch, torch.zeros(2, 3, 1), Target(), None, 0.5, rule)
    assert torch.equal(y, torch.tensor(expected)) and not y.requires_grad


def test_min_training_reproduces_historical_trainer_exactly(fqe_inputs, tmp_path):
    root, _, _ = fqe_inputs
    fit_fqe(root, 4, action_features="ppo_residual", layer_norm=True)
    fit_ensemble(root, tmp_path / "min", "min", steps=4)
    previous = torch.load(root / "fqe/last.pt", weights_only=False)
    current = torch.load(tmp_path / "min/last_ensemble.pt", weights_only=False)
    for group in ("critic", "target"):
        assert all(torch.equal(value, current[group][key]) for key, value in previous[group].items())
    assert torch.equal(previous["batch_rng"], current["batch_rng"])
    assert torch.equal(previous["source_rng"], current["source_rng"])
    assert previous["history"] == current["history"]


def test_mean_restore_and_exact_resume_reject_changed_rule(fqe_inputs, tmp_path):
    root, _, _ = fqe_inputs
    fit_ensemble(root, tmp_path / "full", "mean", steps=4)
    fit_ensemble(root, tmp_path / "resumed", "mean", steps=2)
    with pytest.raises(ValueError, match="aggregation changed"):
        fit_ensemble(root, tmp_path / "resumed", "min", steps=4)
    fit_ensemble(root, tmp_path / "resumed", "mean", steps=4)
    a = torch.load(tmp_path / "full/last_ensemble.pt", weights_only=False)
    b = torch.load(tmp_path / "resumed/last_ensemble.pt", weights_only=False)
    assert all(torch.equal(value, b["critic"][key]) for key, value in a["critic"].items())
    scorer, _, state = load_ensemble(tmp_path / "full/best_ensemble.pt", root)
    obs, action = torch.ones(3, 4), torch.zeros(3, 5, 1)
    q1, q2 = scorer.base(obs, action)
    assert state["aggregation"] == "mean"
    assert torch.equal(scorer.min_q(obs, action), (q1 + q2) / 2)
    assert all(torch.equal(s, (q1 + q2) / 2) for s in scorer(obs, action))
    assert not (tmp_path / "full/qualified.pt").exists()


def test_scorer_adapter_preserves_rule_and_rejects_unsupported_mode():
    class Heads(torch.nn.Module):
        def forward(self, obs, action):
            return torch.tensor([[0.0, 4.0]]), torch.tensor([[10.0, 4.0]])

    assert EnsembleScorer(Heads(), "min").min_q(None, None).argmax() == 1
    assert EnsembleScorer(Heads(), "mean").min_q(None, None).argmax() == 0
    with pytest.raises(ValueError, match="aggregation"):
        EnsembleScorer(Heads(), "max")
