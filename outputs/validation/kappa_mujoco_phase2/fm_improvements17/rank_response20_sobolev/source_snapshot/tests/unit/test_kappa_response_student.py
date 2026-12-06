from types import SimpleNamespace

import pytest
import torch

from rlharness.experiments import kappa_response_student as experiment
from rlharness.experiments.kappa_rank_distillation import DistilledStudent
from rlharness.experiments.kappa_student_loss import transport_density_weights
from rlharness.utils.normalization import NormSnapshot


def spec():
    return {"obs_dim": 9, "feature_mode": "q_state", "method": "meanflow", "anchor": True,
            "condition_arch": "film", "condition_hidden": 8, "hidden": [8], "steps": 4,
            "check_every": 2, "response_gain": (521 / 2) ** .5}


def test_response_expansion_preserves_nonzero_function_and_kappa_slots():
    torch.manual_seed(63)
    base = DistilledStudent(spec())
    with torch.no_grad():
        base.net.inner.out.weight.normal_(std=.1)
        base.net.inner.conditioner[-1].weight.normal_(std=.02)
    model = experiment.ResponseStudent(spec(), base.score_network)
    model.copy_baseline_flow(base.flow)
    obs, noise, k = torch.randn(3, 9), torch.randn(3, 1), torch.tensor([1., 4., 8.])
    assert torch.allclose(model.latent(obs, k, noise), base.latent(obs, k, noise), atol=2e-6)
    assert torch.equal(model.sample(obs, 1, noise=noise), noise.tanh())
    assert all(not p.requires_grad for p in model.score_network.parameters())


def test_response_features_are_finite_when_q_action_change_is_zero():
    model = experiment.ResponseStudent(spec())
    with torch.no_grad():
        for head in [model.score_network.q1, model.score_network.q2]:
            head.out.weight.zero_()
            head.out.bias.fill_(1)
    obs = torch.randn(1, 9)
    features = model._features(obs)
    assert torch.equal(features[:, -2:], torch.zeros(1, 2))
    jac = torch.func.jacfwd(lambda x: model._features(x[None])[0])(obs[0])
    assert torch.isfinite(jac).all()


def test_response_cache_reuses_supervision_and_training_resume(tmp_path, monkeypatch):
    base = DistilledStudent(spec())
    norm = NormSnapshot(torch.zeros(9), torch.ones(9), 10, 0)
    obs = torch.randn(3, 9)
    base.fit_feature_normalizer(obs)
    with torch.no_grad():
        features = base.features(obs)
    jf = torch.stack([torch.func.jacfwd(lambda xx: base.features(xx[None])[0])(x).detach() for x in obs])
    noise = torch.randn(3, 4, 4, 1)
    targets = noise + torch.tensor([0., .1, .2, .3])[None, :, None, None]
    source = {"kind": "rank_student_cache.v1", "obs_raw": obs, "norm": norm.__dict__, "train_kappas": [1, 2, 4, 8],
              "noise": noise, "targets": targets, "jacobians": torch.zeros(3, 4, 4, 11),
              "density_weights": transport_density_weights(targets), "features": features, "feature_jacobians": jf,
              "feature_center": base.feature_center, "feature_scale": base.feature_scale}
    teacher_path = tmp_path / "teacher.pt"
    teacher_path.write_bytes(b"unit fixture")
    from rlharness.experiments.kappa_mujoco_data import file_hash
    source["bindings"] = {"teacher_sha256": file_hash(teacher_path)}
    source_path = tmp_path / "source.pt"
    torch.save(source, source_path)
    teacher = SimpleNamespace(encoder=SimpleNamespace(score_network=base.score_network))
    monkeypatch.setattr(experiment, "qualified_teacher", lambda *args: (teacher, norm, None))
    cache_path = tmp_path / "response.pt"
    cache = experiment.prepare_response_cache(tmp_path, teacher_path, "unused", source_path, cache_path, spec())
    for key in ["noise", "targets", "jacobians", "density_weights"]:
        assert torch.equal(cache[key], source[key])
    assert torch.equal(cache["feature_center"][:-2], source["feature_center"])
    assert torch.equal(cache["feature_scale"][:-2], source["feature_scale"])

    @torch.no_grad()
    def validation(model, *args, **kwargs):
        return {"worst_error": float(model.sample(torch.zeros(3, 9), 4, noise=torch.ones(3, 1)).square().mean())}

    monkeypatch.setattr(experiment, "student_validation", validation)
    experiment.train_response(tmp_path, teacher_path, "unused", cache_path, tmp_path / "full", spec())
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("interrupted")
        return validation(*args, **kwargs)

    monkeypatch.setattr(experiment, "student_validation", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        experiment.train_response(tmp_path, teacher_path, "unused", cache_path, tmp_path / "partial", spec())
    monkeypatch.setattr(experiment, "student_validation", validation)
    experiment.train_response(tmp_path, teacher_path, "unused", cache_path, tmp_path / "partial", spec())
    a = torch.load(tmp_path / "full/last.pt", weights_only=False)
    b = torch.load(tmp_path / "partial/last.pt", weights_only=False)
    assert all(torch.equal(v, b["actor"][key]) for key, v in a["actor"].items())
    assert torch.equal(a["source_rng"], b["source_rng"])
    restored = experiment.load_response_student(tmp_path / "partial/best.pt")[0]
    assert restored.feature_center.shape == (523,)
