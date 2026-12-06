from types import SimpleNamespace

import pytest
import torch

from rlharness.experiments import kappa_density_refinement as experiment
from rlharness.experiments import kappa_mixture_coverage as baseline
from rlharness.experiments.kappa_mixture_student import load_mixture_student
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.utils.normalization import NormSnapshot


def spec(steps=4):
    return {"obs_dim": 9, "feature_mode": "q_state", "anchor": True, "mixture_components": 4,
            "mixture_hidden": [8, 8], "coverage_states": 3, "steps": steps, "check_every": 2, "lr": .0003}


def fixture(tmp_path, monkeypatch):
    model = experiment.DensityRefinementStudent(spec())
    norm = NormSnapshot(torch.zeros(9), torch.ones(9), 10, 0)
    obs, noise = torch.randn(3, 9), torch.randn(3, 4, 8, 1)
    teacher_path, qualification = tmp_path / "teacher.pt", tmp_path / "qualification.json"
    teacher_path.write_bytes(b"teacher fixture")
    qualification.write_bytes(b"qualification fixture")
    with torch.no_grad():
        features = model.features(obs)
    cache = {"kind": "rank_mixture_coverage_cache.v1", "coverage_bindings": {"teacher_sha256": file_hash(teacher_path)},
             "norm": norm.__dict__, "features": features, "feature_center": model.feature_center,
             "feature_scale": model.feature_scale, "noise": noise,
             "targets": noise + torch.tensor([0., .1, .2, .3])[None, :, None, None], "train_kappas": [1, 2, 4, 8]}
    path = tmp_path / "cache.pt"
    torch.save(cache, path)
    teacher = SimpleNamespace(encoder=SimpleNamespace(score_network=model.score_network))
    for module in [experiment, baseline]:
        monkeypatch.setattr(module, "qualified_teacher", lambda *args: (teacher, norm, None))

    @torch.no_grad()
    def validation(model, *args, **kwargs):
        return {"worst_error": float(model.parameters_from_features(features, 4)[0].square().mean())}

    for module in [experiment, baseline]:
        monkeypatch.setattr(module, "student_validation", validation)
    return teacher_path, qualification, path, validation


def equal_states(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal_states(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for first, second in zip(a, b):
            equal_states(first, second)
    else:
        assert a == b


def test_analytic_mixture_cdf_matches_distribution_and_gradient():
    model = experiment.DensityRefinementStudent(spec())
    with torch.no_grad():
        model.generator.out.weight.normal_(std=.02)
    features, points = torch.randn(3, 523), torch.randn(3, 11)
    k = torch.tensor([1., 4., 8.])
    mu, logs, weights = model.parameters_from_features(features, k)
    distribution = torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=weights),
                                                        torch.distributions.Normal(mu, logs.exp()))
    actual = model.cdf_from_features(features, k, points)
    assert torch.allclose(actual, distribution.cdf(points.T).T, atol=2e-7)
    actual.square().mean().backward()
    assert all(torch.isfinite(x.grad).all() for x in model.generator.parameters())
    assert model.generator.out.weight.grad.abs().sum() > 0
    assert all(x.grad is None for x in model.score_network.parameters())


def test_mid_cdf_ties_decoder_atoms_and_stale_source(tmp_path):
    limit = torch.atanh(torch.tensor(.999))
    targets = torch.stack([-limit, torch.tensor(0.), torch.tensor(0.), limit])[None, None, :, None]
    reference = experiment.empirical_cdf_reference(targets)
    assert torch.equal(reference["probability"], torch.tensor([[[.125, .5, .5, .875]]]))
    assert torch.equal(reference["valid"], torch.tensor([[[False, True, True, False]]]))
    path, output = tmp_path / "cache.pt", tmp_path / "cdf.pt"
    torch.save({"kind": "rank_mixture_coverage_cache.v1", "targets": targets}, path)
    experiment.prepare_cdf_reference(path, output)
    torch.save({"kind": "rank_mixture_coverage_cache.v1", "targets": targets + .1}, path)
    with pytest.raises(ValueError, match="changed"):
        experiment.prepare_cdf_reference(path, output)


def test_budget_continuation_matches_uninterrupted_model_adam_ema_rng_and_selection(tmp_path, monkeypatch):
    teacher, qualification, cache, _ = fixture(tmp_path, monkeypatch)
    baseline.train_coverage(tmp_path, teacher, qualification, cache, tmp_path / "parent", spec(4))
    baseline.train_coverage(tmp_path, teacher, qualification, cache, tmp_path / "full", spec(8))
    experiment.train_refinement(tmp_path, teacher, qualification, cache, tmp_path / "continued", spec(8), "budget",
                                parent_last=tmp_path / "parent/last.pt", parent_best=tmp_path / "parent/best.pt")
    full = torch.load(tmp_path / "full/last.pt", weights_only=False)
    continued = torch.load(tmp_path / "continued/last.pt", weights_only=False)
    for field in ["actor", "ema", "optimizer", "source_rng", "history", "best"]:
        equal_states(full[field], continued[field])
    summary = __import__("json").loads((tmp_path / "continued/summary.json").read_text())
    assert summary["extra_gradient_updates"] == summary["inherited_updates"] == 4
    selected = torch.load(tmp_path / "full/best.pt", weights_only=False)
    selected_continued = torch.load(tmp_path / "continued/best.pt", weights_only=False)
    equal_states(selected["actor"], selected_continued["actor"])
    assert selected["step"] == selected_continued["step"]


def test_cdf_resume_same_source_batches_as_baseline_and_explicit_checkpoint(tmp_path, monkeypatch):
    teacher, qualification, cache, validation = fixture(tmp_path, monkeypatch)
    config = {**spec(4), "cdf_weight": 10., "cdf_ramp": 2}
    reference = tmp_path / "cdf.pt"
    experiment.train_refinement(tmp_path, teacher, qualification, cache, tmp_path / "full", config, "cdf", cdf_path=reference)
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("interrupt")
        return validation(*args, **kwargs)

    monkeypatch.setattr(experiment, "student_validation", interrupt)
    with pytest.raises(RuntimeError, match="interrupt"):
        experiment.train_refinement(tmp_path, teacher, qualification, cache, tmp_path / "resume", config, "cdf", cdf_path=reference)
    monkeypatch.setattr(experiment, "student_validation", validation)
    experiment.train_refinement(tmp_path, teacher, qualification, cache, tmp_path / "resume", config, "cdf", cdf_path=reference)
    full = torch.load(tmp_path / "full/last.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resume/last.pt", weights_only=False)
    for field in ["actor", "ema", "optimizer", "source_rng", "history", "best"]:
        equal_states(full[field], resumed[field])
    baseline.train_coverage(tmp_path, teacher, qualification, cache, tmp_path / "baseline", spec(4))
    old = torch.load(tmp_path / "baseline/last.pt", weights_only=False)
    assert torch.equal(full["source_rng"], old["source_rng"])
    actor, _, state = experiment.load_refinement(tmp_path / "resume/best.pt")
    noise = torch.tensor([[-1.], [0.], [1.]])
    assert torch.equal(actor.sample(torch.zeros(3, 9), 1, noise=noise), noise.tanh())
    assert state["objective"] == "negative_log_likelihood_plus_cdf"
    with pytest.raises(ValueError, match="checkpoint"):
        load_mixture_student(tmp_path / "resume/best.pt")
    with pytest.raises(ValueError, match="recipe"):
        experiment.train_refinement(tmp_path, teacher, qualification, cache, tmp_path / "resume",
                                    {**config, "cdf_weight": 20.}, "cdf", cdf_path=reference)
