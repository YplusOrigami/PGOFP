"""Global empirical coupling keeps conditions separate and avoids minibatch ranks."""

import pytest
import torch

from rlharness.algorithms.best_of_kappa.coupling import ScalarGaussianQuantileBank


def test_gaussian_midpoint_quantiles_reproduce_labels_and_detach():
    labels = torch.tensor(
        [[3.0, 1.0, 2.0, 0.0], [-3.0, -1.0, -2.0, -4.0]], dtype=torch.float64, requires_grad=True
    )
    bank = ScalarGaussianQuantileBank(labels)
    u = (torch.arange(4, dtype=torch.float64) + 0.5) / 4
    noise = torch.special.ndtri(u).repeat(2)[:, None].requires_grad_()
    groups = torch.arange(2).repeat_interleave(4)
    result = bank.couple(noise, groups)
    assert torch.allclose(result[:, 0], labels.detach().sort(dim=1).values.reshape(-1), atol=1e-12)
    assert not result.requires_grad
    # A row is independent of other samples in its minibatch.
    assert torch.equal(result[:1], bank.couple(noise[:1], groups[:1]))


def test_quantile_bank_interpolation_monotonic_and_tail_bounded():
    bank = ScalarGaussianQuantileBank(torch.tensor([[-0.9, -0.2, 0.1, 0.8]]))
    noise = torch.linspace(-10, 10, 501)[:, None]
    result = bank.couple(noise, torch.zeros(501, dtype=torch.long))[:, 0]
    assert (torch.diff(result) >= 0).all()
    assert result[0] == -0.9 and result[-1] == 0.8


@pytest.mark.parametrize(
    "labels", [torch.zeros(2, 1), torch.zeros(2, 3, 1), torch.tensor([[0.0, float("nan")]])]
)
def test_bad_bank_rejected(labels):
    with pytest.raises(ValueError):
        ScalarGaussianQuantileBank(labels)


@pytest.mark.parametrize("groups", [torch.tensor([1]), torch.tensor([-1]), torch.tensor([0.0])])
def test_bad_condition_indices_rejected(groups):
    bank = ScalarGaussianQuantileBank(torch.tensor([[0.0, 1.0]]))
    with pytest.raises(ValueError):
        bank.couple(torch.zeros(1, 1), groups)


@pytest.mark.parametrize(
    "audit",
    [
        {},
        {"fit_passed": False},
        {"fit_passed": True, "samples_per_case": 4096, "checkpoint_sha256": "hash"},
        {"fit_passed": True, "samples_per_case": 16384, "checkpoint_sha256": "other"},
    ],
)
def test_student_can_require_fresh_teacher_audit(tmp_path, audit):
    from rlharness.experiments.kappa_contextual_run import train_context_student

    path = tmp_path / "teacher.pt"
    torch.save(
        {
            "benchmark": "contextual_half_uniform_v2",
            "qualification": {
                "fit_passed": True,
                "samples_per_case": 4096,
                "threshold": 0.05,
                "validation": {"fit_passed": True},
                "test": {"fit_passed": True},
                "source_sha256": "hash",
                "final_audit": audit,
            },
        },
        path,
    )
    with pytest.raises(ValueError, match="final audit"):
        train_context_student(path, tmp_path / "student", require_final_audit=True)
    assert not (tmp_path / "student").exists()
