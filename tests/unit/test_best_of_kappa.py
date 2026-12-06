"""Best-of-kappa laws, tie invariance, gradient boundaries, FQE and selection."""
import copy

import numpy as np
import pytest
import torch

from rlharness.algorithms.best_of_kappa import ConditionalFlow, best_of_kappa, ideal_kl
from rlharness.algorithms.best_of_kappa.diagnostics import analytic_metrics, bimodal_score
from rlharness.algorithms.best_of_kappa.learner import Reference, fqe_target
from rlharness.algorithms.best_of_kappa.selection import select_paired
from rlharness.algorithms.best_of_kappa.data import Transitions
from rlharness.utils.normalization import NormSnapshot


def test_exact_prefix_and_continuous_empirical_sampler_match_analytic_distribution():
    g = torch.Generator().manual_seed(4)
    actions = 2 * torch.rand(12000, 256, 1, generator=g) - 1
    labels, _ = best_of_kappa(actions, bimodal_score(2 * actions).squeeze(-1), [1, 2, 4, 3.5], g)
    assert torch.equal(labels[:, 0], actions[:, 0])
    for j, k in enumerate([1, 2, 4, 3.5]):
        stats = analytic_metrics(2 * labels[:, j].numpy(), k)
        assert max(stats["score_ks"], stats["action_ks"], stats["mode_mass_error"]) < 0.025
    assert ideal_kl(1) == 0 and ideal_kl(4) == pytest.approx(np.log(4) - 0.75)


def test_ties_preserve_reference_and_empirical_real_rank_has_exact_probability():
    g = torch.Generator().manual_seed(9)
    actions = torch.tensor([-0.8, 0, 0.8]).reshape(1, 3, 1).expand(16000, 3, 1)
    tied, _ = best_of_kappa(actions, torch.zeros(16000, 3), [3, 10.5], g)
    for j in range(2):
        for a in [-0.8, 0, 0.8]:
            assert float((tied[:, j, 0] == a).float().mean()) == pytest.approx(1 / 3, abs=0.02)
    pool = torch.tensor([0.0, 1.0]).reshape(1, 2, 1).expand(16000, 2, 1)
    labels, _ = best_of_kappa(pool, pool.squeeze(-1), [2.5], g)
    assert float(labels.mean()) == pytest.approx(1 - 0.5 ** 2.5, abs=0.015)


@pytest.mark.parametrize("method", ["meanflow", "flow_matching"])
def test_actor_loss_is_conditional_and_detaches_teacher(method):
    actor = ConditionalFlow(2, 1, hidden=(16, 16), method=method)
    target = torch.rand(24, 1, requires_grad=True)
    state = torch.randn(24, 2, requires_grad=True)
    loss, metrics = actor.loss(state, torch.tensor([1, 2, 4] * 8), target,
                                torch.Generator().manual_seed(0))
    loss.backward()
    assert target.grad is None and state.grad is None
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())
    assert np.isfinite(list(metrics.values())).all()
    expected = 1 if method == "meanflow" else 64
    assert actor.nfe == expected
    calls = []
    hook = actor.net.register_forward_hook(lambda *args: calls.append(1))
    actor.sample(state.detach(), 2)
    hook.remove()
    assert len(calls) == expected
    with pytest.raises(ValueError, match="kappa"):
        actor.sample(state.detach(), 17)


def test_fqe_averages_reference_and_bootstraps_truncation_but_not_termination():
    class Target:
        def min_q(self, cond, actions):
            return actions.squeeze(-1)
    batch = {"reward": torch.ones(3), "terminated": torch.tensor([1.0, 0.0, 0.0]),
             "truncated": torch.tensor([0.0, 1.0, 0.0])}
    candidate = torch.tensor([[[2.0], [6.0]]]).expand(3, 2, 1)
    values = fqe_target(batch, candidate, Target(), torch.zeros(3, 2), 0.5)
    assert torch.equal(values, torch.tensor([1.0, 3.0, 3.0]))
    assert not values.requires_grad


def test_reference_freezes_selected_strength_normalization_and_weights():
    actor = ConditionalFlow(1, 1, hidden=(8, 8))
    ref = Reference(1, copy.deepcopy(actor), NormSnapshot(torch.ones(1), torch.ones(1), 10, 3), 4)
    obs = torch.randn(8, 1)
    expected = ref.sample(obs, 2, torch.Generator().manual_seed(1))
    with torch.no_grad():
        for p in actor.parameters():
            p.add_(1)
    assert torch.equal(expected, ref.sample(obs, 2, torch.Generator().manual_seed(1)))
    assert ref.kappa == 4 and ref.norm.version == 3
    assert all(not p.requires_grad for p in ref.actor.parameters())


def test_paired_selection_rejects_uncertain_gains_and_prefers_smaller_tied_strength():
    old = [1, 2, 3, 4]
    selected, evidence = select_paired(old, {1: [0, 1, 2, 3], 2: [2, 3, 4, 5], 4: [2, 3, 4, 5]})
    assert selected == 2 and evidence["2"]["gain_lower_bound"] == 1
    assert select_paired(old, {2: old})[0] is None


def test_validation_split_never_leaks_trajectories():
    data = Transitions(1, 1, 20)
    data.extend({"obs": np.zeros((10, 1)), "next_obs": np.zeros((10, 1)), "action": np.zeros((10, 1)),
                 "reward": np.zeros(10), "terminated": np.zeros(10), "truncated": np.zeros(10),
                 "trajectory_id": np.repeat([0, 1], 5), "policy_version": np.zeros(10)})
    train, validation = data.split()
    assert set(data.arrays["trajectory_id"][train]).isdisjoint(data.arrays["trajectory_id"][validation])
    assert len(train) + len(validation) == 10


@pytest.mark.parametrize("overrides", [["algorithm.params.deploy_kappa=0"], ["algorithm.params.candidate_pool=2"],
                                       ["algorithm.params.mode=offline"], ["train.num_envs=2"],
                                       ["algorithm.params.kl_budget=0.01"]])
def test_invalid_algorithm_settings_fail_before_environment(overrides):
    from rlharness.api import compose, build_runner
    from rlharness.core.exceptions import ConfigError
    with pytest.raises(ConfigError):
        build_runner(compose(["algorithm=best_of_kappa", "env=toy"] + overrides))
