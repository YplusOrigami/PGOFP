import math
from types import SimpleNamespace

import pytest
import torch

from rlharness.experiments import kappa_mixture_student as experiment
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_response_student import ResponseStudent
from rlharness.utils.normalization import NormSnapshot


def spec():
    return {"obs_dim": 9, "feature_mode": "q_state", "anchor": True, "method": "meanflow",
            "condition_arch": "film", "condition_hidden": 8, "hidden": [8],
            "mixture_components": 4, "mixture_hidden": [8, 8], "steps": 4, "check_every": 2, "lr": .0003}


def test_mixture_likelihood_matches_independent_distribution_and_has_gradients():
    model = experiment.GaussianMixtureStudent(spec())
    with torch.no_grad():
        model.generator.out.weight.normal_(std=.01)
        model.generator.out.bias.normal_(std=.1)
    features, levels, targets = torch.randn(3, 523), torch.tensor([1., 4., 8.]), torch.randn(3, 7)
    means, log_std, log_weight = model.parameters_from_features(features, levels)
    distribution = torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=log_weight),
                                                        torch.distributions.Normal(means, log_std.exp()))
    actual = model.log_prob_from_features(features, levels, targets)
    assert torch.allclose(actual, distribution.log_prob(targets.T).T, atol=1e-6)
    (-actual.mean()).backward()
    assert all(torch.isfinite(x.grad).all() for x in model.generator.parameters())
    assert model.generator.out.weight.grad.abs().sum() > 0
    assert all(x.grad is None for x in model.score_network.parameters())


def test_mixture_sampler_has_correct_marginal_and_batched_interval_map():
    noise = torch.randn(40000, 1, generator=torch.Generator().manual_seed(81), dtype=torch.double)
    means = torch.tensor([[-1., .8]], dtype=torch.double)
    log_std = torch.tensor([[.4, .7]], dtype=torch.double).log()
    weights = torch.tensor([[.3, .7]], dtype=torch.double)
    latent = experiment.GaussianMixtureStudent.draw(means, log_std, weights.log(), noise)
    cdf = (.5 * (1 + torch.erf((latent - means) / log_std.exp() / math.sqrt(2))) * weights).sum(-1)
    ordered = cdf.sort().values
    rank = torch.arange(1, len(ordered) + 1, dtype=torch.double) / len(ordered)
    assert max((rank - ordered).abs().max(), (rank - 1 / len(ordered) - ordered).abs().max()) < .012
    repeated = experiment.GaussianMixtureStudent.draw(means.expand(13, -1), log_std.expand(13, -1),
                                                    weights.log().expand(13, -1), noise[:13])
    assert torch.equal(latent[:13], repeated)
    tails = experiment.GaussianMixtureStudent.draw(means, log_std, weights.log(), torch.tensor([[-40.], [40.]]))
    assert torch.isfinite(tails).all()


def test_mixture_boundary_features_initial_marginal_and_invalid_inputs():
    model = experiment.GaussianMixtureStudent(spec())
    response = ResponseStudent(spec(), model.score_network)
    with torch.no_grad():
        model.feature_center.normal_()
        model.feature_scale.uniform_(.1, 2)
        response.feature_center.copy_(model.feature_center)
        response.feature_scale.copy_(model.feature_scale)
        obs = torch.randn(3, 9)
        assert torch.equal(model.features(obs), response.features(obs))
        means, logs, weights = model.parameters_from_features(model.features(obs), torch.tensor([1., 4., 8.]))
        assert torch.count_nonzero(means[0]) == torch.count_nonzero(logs) == 0
        assert means[-1].diff().min() > 0
        targets = torch.randn(3, 11)
        expected = -.5 * targets.square() - .5 * math.log(2 * math.pi)
        assert torch.allclose(model.log_prob_from_features(model.features(obs), 1, targets), expected, atol=5e-7)
        assert torch.allclose(weights.exp(), torch.full_like(weights, .25))
        noise = torch.tensor([[-1.], [.3], [2.]])
        assert torch.equal(model.sample(obs, 1, noise=noise), noise.tanh())
        mixed = model.sample(obs, torch.tensor([1., 4., 1.]), noise=noise)
        assert torch.equal(mixed[[0, 2]], noise[[0, 2]].tanh())
        for k in [0, 9, float("nan")]:
            with pytest.raises(ValueError, match="kappa"):
                model.sample(obs, k, noise=noise)
        with pytest.raises(ValueError, match="noise"):
            model.sample(obs, 4, noise=torch.zeros(3, 2))


def test_mixture_training_resume_rng_bindings_and_loader(tmp_path, monkeypatch):
    base = experiment.GaussianMixtureStudent(spec())
    norm = NormSnapshot(torch.zeros(9), torch.ones(9), 10, 0)
    obs = torch.randn(3, 9)
    noise = torch.randn(3, 4, 4, 1)
    with torch.no_grad():
        features = base.features(obs)
    teacher_path, qualification = tmp_path / "teacher.pt", tmp_path / "qualification.json"
    teacher_path.write_bytes(b"qualified teacher fixture")
    qualification.write_bytes(b"qualification fixture")
    cache = {"kind": "response_student_cache.v1", "response_bindings": {"teacher_sha256": file_hash(teacher_path)},
             "norm": norm.__dict__, "features": features, "feature_center": base.feature_center,
             "feature_scale": base.feature_scale, "noise": noise, "train_kappas": [1, 2, 4, 8],
             "targets": noise + torch.tensor([0., .1, .2, .3])[None, :, None, None]}
    cache_path = tmp_path / "cache.pt"
    torch.save(cache, cache_path)
    teacher = SimpleNamespace(encoder=SimpleNamespace(score_network=base.score_network))
    monkeypatch.setattr(experiment, "qualified_teacher", lambda *a: (teacher, norm, None))

    @torch.no_grad()
    def validate(model, *args, **kwargs):
        means, _, _ = model.parameters_from_features(features, 4)
        return {"worst_error": float(means.square().mean())}

    monkeypatch.setattr(experiment, "student_validation", validate)
    experiment.train_mixture(tmp_path, teacher_path, qualification, cache_path, tmp_path / "full", spec())
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("interrupt")
        return validate(*args, **kwargs)

    monkeypatch.setattr(experiment, "student_validation", interrupt)
    with pytest.raises(RuntimeError, match="interrupt"):
        experiment.train_mixture(tmp_path, teacher_path, qualification, cache_path, tmp_path / "resume", spec())
    monkeypatch.setattr(experiment, "student_validation", validate)
    experiment.train_mixture(tmp_path, teacher_path, qualification, cache_path, tmp_path / "resume", spec())
    full = torch.load(tmp_path / "full/last.pt", weights_only=False)
    resumed = torch.load(tmp_path / "resume/last.pt", weights_only=False)
    for field in ["actor", "ema"]:
        assert all(torch.equal(v, resumed[field][k]) for k, v in full[field].items())
    assert torch.equal(full["source_rng"], resumed["source_rng"])
    g = torch.Generator().manual_seed(18017)
    for _ in range(spec()["steps"]):
        torch.randint(3, (32,), generator=g)
        torch.randint(4, (2048,), generator=g)
    assert torch.equal(full["source_rng"], g.get_state())
    loaded = experiment.load_mixture_student(tmp_path / "resume/best.pt")[0]
    assert loaded.method == "gaussian_mixture"
    changed = {**spec(), "lr": .001}
    with pytest.raises(ValueError, match="recipe"):
        experiment.train_mixture(tmp_path, teacher_path, qualification, cache_path, tmp_path / "resume", changed)
    with pytest.raises(ValueError, match="checkpoint"):
        experiment.load_mixture_student(tmp_path / "resume/last.pt")
