"""An interrupted scientific run must reproduce optimizer, EMA and both RNGs."""

import pytest
import torch

from rlharness.experiments import kappa_fm_improvements as experiment
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.utils.normalization import NormSnapshot


def assert_same(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_same(a, b)
    else:
        assert left == right


@pytest.mark.parametrize("condition_arch", ["concat", "film"])
def test_interrupted_endpoint_fm_resume_is_bit_identical(tmp_path, monkeypatch, condition_arch):
    norm = NormSnapshot(torch.zeros(2), torch.ones(2), 10, 0)
    generator = torch.Generator().manual_seed(43)
    torch.save({"targets": torch.randn(16, 64, generator=generator).tanh(),
                "obs_raw": torch.randn(4, 2, generator=generator), "train_kappas": [1, 2, 4, 8],
                "norm": norm.__dict__}, tmp_path / "label_bank.pt")
    spec = {"name": "resume_test", "obs_dim": 2, "hidden": [8], "steps": 5016,
            "check_every": 8, "endpoint_weight": 1, "condition_arch": condition_arch, "condition_hidden": 12}
    initial = experiment.FeatureFlow(spec)
    initial_optimizer = torch.optim.Adam(initial.flow.parameters(), lr=.0003)
    # A valid checkpoint just before endpoint warmup ends; no 5k-step unit test.
    seed_checkpoint = {"actor": initial.state_dict(), "ema": initial.state_dict(),
                       "optimizer": initial_optimizer.state_dict(),
                       "rng": torch.Generator().manual_seed(18017).get_state(),
                       "endpoint_rng": torch.Generator().manual_seed(28017).get_state(),
                       "spec": spec, "step": 5000, "best": float("inf"), "history": [],
                       "label_bank_sha256": file_hash(tmp_path / "label_bank.pt")}
    full, interrupted = tmp_path / "full", tmp_path / "interrupted"
    for folder in (full, interrupted):
        folder.mkdir()
        torch.save(seed_checkpoint, folder / "last.pt")

    @torch.no_grad()
    def validation(model, *args, **kwargs):
        output = model.sample(torch.zeros(4, 2), 4, noise=torch.ones(4, 1))
        return {"worst_error": float(output.square().mean())}

    monkeypatch.setattr(experiment, "distribution_validation", validation)
    experiment.fit_feature_fm(tmp_path, full, spec)
    calls = 0

    def interrupt_at_second_check(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated interruption after a saved checkpoint")
        return validation(*args, **kwargs)

    monkeypatch.setattr(experiment, "distribution_validation", interrupt_at_second_check)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        experiment.fit_feature_fm(tmp_path, interrupted, spec)
    assert torch.load(interrupted / "last.pt", weights_only=False)["step"] == 5008
    monkeypatch.setattr(experiment, "distribution_validation", validation)
    experiment.fit_feature_fm(tmp_path, interrupted, spec)
    expected = torch.load(full / "last.pt", weights_only=False)
    resumed = torch.load(interrupted / "last.pt", weights_only=False)
    assert_same(expected, resumed)
    assert_same(torch.load(full / "best.pt", weights_only=False),
                torch.load(interrupted / "best.pt", weights_only=False))
