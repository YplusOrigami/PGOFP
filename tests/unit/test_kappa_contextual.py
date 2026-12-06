"""Closed-form targets are normalized, state-dependent, and agree with direct selection."""

import numpy as np
import pytest
import torch

from rlharness.algorithms.best_of_kappa import best_of_kappa
from rlharness.experiments.kappa_contextual import (
    TRAIN_STATES,
    VALID_STATES,
    TEST_STATES,
    action_cdf,
    mode_mass,
    reference_sample,
    score_torch,
    metrics,
    parameters,
)


def test_state_splits_are_disjoint():
    assert set(TRAIN_STATES).isdisjoint(VALID_STATES)
    assert set(TRAIN_STATES).isdisjoint(TEST_STATES)
    assert set(VALID_STATES).isdisjoint(TEST_STATES)


@pytest.mark.parametrize("s", [-1, -0.625, 0, 0.375, 1])
@pytest.mark.parametrize("k", [1, 3.5, 16])
def test_exact_cdf_normalizes_and_preserves_reference_at_one(s, k):
    a = np.linspace(-2, 2, 2001)
    cdf = action_cdf(a, s, k)
    assert abs(cdf[0]) < 1e-12 and abs(cdf[-1] - 1) < 1e-10
    assert np.min(np.diff(cdf)) >= -1e-12
    p, _, _, _, _, _, _ = parameters(s)
    if k == 1:
        assert mode_mass(s, k) == pytest.approx(p, abs=1e-12)


@pytest.mark.parametrize("s", [-0.75, 0, 0.75])
def test_prefix_sampler_matches_contextual_truth(s):
    g = torch.Generator().manual_seed(5)
    obs = torch.full((18000, 1), s)
    pool = reference_sample(obs, 16, g)
    labels, _ = best_of_kappa(pool, score_torch(2 * pool, obs), [1, 2, 4, 16], g)
    for j, k in enumerate([1, 2, 4, 16]):
        m = metrics(2 * labels[:, j].numpy(), s, k)
        assert max(m["score_ks"], m["action_ks"], m["mode_mass_error"]) < 0.025


def test_state_and_strength_change_mode_weights():
    assert mode_mass(0.75, 16) > mode_mass(0.75, 1) + 0.2
    assert mode_mass(-0.75, 16) < mode_mass(-0.75, 1) - 0.2


def test_zero_state_reduces_to_original_bimodal_benchmark():
    from rlharness.algorithms.best_of_kappa.diagnostics import action_cdf as original

    a = np.linspace(-2, 2, 3001)
    for k in [1, 3.5, 16]:
        assert np.allclose(action_cdf(a, 0, k), original(a, k), atol=1e-12)


def test_torch_and_numpy_score_agree():
    from rlharness.experiments.kappa_contextual import score_np

    a = torch.linspace(-2, 2, 1001).reshape(1, -1, 1)
    for s in [-1, -0.125, 0, 0.625, 1]:
        actual = score_torch(a, torch.tensor([[s]], dtype=torch.float32))[0].numpy()
        assert np.allclose(actual, score_np(a.numpy().reshape(-1), s), atol=1e-6)


def test_expected_score_reference_and_monotonic_strength():
    from rlharness.experiments.kappa_contextual import expected_score

    for s in [-1, -0.125, 0, 0.75, 1]:
        assert expected_score(s, 1) == pytest.approx(0.5 + 0.03 * s * s, abs=1e-12)
        means = [expected_score(s, k) for k in [1, 2, 4, 8, 16]]
        assert min(np.diff(means)) > 0


@pytest.mark.parametrize(
    "qualification",
    [
        {},
        {"fit_passed": False},
        {"fit_passed": True, "threshold": 0.05, "samples_per_case": 128},
        {
            "fit_passed": True,
            "threshold": 0.1,
            "samples_per_case": 4096,
            "validation": {"fit_passed": True},
            "test": {"fit_passed": True},
        },
        {
            "fit_passed": True,
            "threshold": 0.05,
            "samples_per_case": 4096,
            "validation": {"fit_passed": True},
            "test": {"fit_passed": False},
        },
    ],
)
def test_contextual_student_rejects_unqualified_teacher(tmp_path, qualification):
    from rlharness.experiments.kappa_contextual_run import train_context_student

    path = tmp_path / "teacher.pt"
    torch.save({"benchmark": "contextual_half_uniform_v2", "qualification": qualification}, path)
    with pytest.raises(ValueError, match="qualification|teacher must pass"):
        train_context_student(path, tmp_path / "student")
    assert not (tmp_path / "student").exists()
