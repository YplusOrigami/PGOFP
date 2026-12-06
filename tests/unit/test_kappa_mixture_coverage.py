from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rlharness.experiments import kappa_mixture_coverage as coverage
from rlharness.experiments import kappa_mixture_student as original
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_rank_distillation import effective_latent
from rlharness.utils.normalization import NormSnapshot


def spec():
    return {"obs_dim": 9, "feature_mode": "q_state", "anchor": True, "mixture_components": 4,
            "mixture_hidden": [8, 8], "steps": 4, "check_every": 2, "lr": .0003, "coverage_states": 6}


def fixture(tmp_path, monkeypatch):
    model = original.GaussianMixtureStudent(spec())
    norm = NormSnapshot(torch.zeros(9), torch.ones(9), 10, 0)
    obs = torch.randn(10, 9)
    noise = torch.randn(2, 4, 4, 1)
    teacher_path, qualification = tmp_path / "teacher.pt", tmp_path / "qualification.json"
    teacher_path.write_bytes(b"teacher fixture")
    qualification.write_bytes(b"qualification fixture")
    (tmp_path / "data.npz").write_bytes(b"dataset fixture")
    teacher = SimpleNamespace(encoder=SimpleNamespace(score_network=model.score_network,
                                                     features=lambda x: x),
                              latent_from_features=lambda x, k, z: z + .1 * k * x[:, :1])
    teacher.encoding_with_state_jacobian = lambda x: (x[0], torch.zeros(9, 9))
    teacher.transport_with_jacobian = lambda x, jac, k, z: (effective_latent(z + .1 * k * x[:1]), None)
    for module in [original, coverage]:
        monkeypatch.setattr(module, "qualified_teacher", lambda *args: (teacher, norm, None))
    metadata = {"splits": {"train": np.arange(8), "validation": np.array([8]), "test": np.array([9])}}
    monkeypatch.setattr(coverage, "load_dataset", lambda *args: ({"obs": obs.numpy()}, metadata, norm))
    with torch.no_grad():
        features = model.features(obs[:2])
    source = {"kind": "response_student_cache.v1", "indices": torch.tensor([0, 1]), "obs_raw": obs[:2],
              "norm": norm.__dict__, "features": features, "feature_center": model.feature_center,
              "feature_scale": model.feature_scale, "noise": noise, "targets": noise.clone(),
              "train_kappas": [1, 2, 4, 8], "response_bindings": {"teacher_sha256": file_hash(teacher_path)}}
    path = tmp_path / "source.pt"
    torch.save(source, path)
    return teacher_path, qualification, source, path


@pytest.mark.parametrize("numpy_indices", [False, True])
def test_coverage_train_only_original_labels_and_fixed_normalization(tmp_path, monkeypatch, numpy_indices):
    teacher, qualification, source, path = fixture(tmp_path, monkeypatch)
    if numpy_indices:
        source["indices"] = source["indices"].numpy()
        torch.save(source, path)
    output = tmp_path / "coverage.pt"
    result = coverage.prepare_coverage_cache(tmp_path, teacher, qualification, path, output, spec())
    assert len(result["indices"].unique()) == 6
    assert set(result["indices"].tolist()).issubset(set(range(8)))
    for field in ["noise", "targets", "features", "obs_raw"]:
        assert torch.equal(result[field][:2], source[field])
    for field in ["feature_center", "feature_scale"]:
        assert torch.equal(result[field], source[field])
    assert not result["derivative_labels_generated"] and "jacobians" not in result
    assert result["new_environment_steps"] == 0
    again = coverage.prepare_coverage_cache(tmp_path, teacher, qualification, path, output, spec())
    assert torch.equal(result["targets"], again["targets"])


def test_coverage_training_is_identical_to_step21_given_same_labels(tmp_path, monkeypatch):
    teacher, qualification, source, path = fixture(tmp_path, monkeypatch)
    extended = {**source, "kind": "rank_mixture_coverage_cache.v1",
                "coverage_bindings": source["response_bindings"]}
    cache_path = tmp_path / "coverage.pt"
    torch.save(extended, cache_path)

    @torch.no_grad()
    def validation(model, *args, **kwargs):
        means = model.parameters_from_features(source["features"], 4)[0]
        return {"worst_error": float(means.square().mean())}

    monkeypatch.setattr(original, "student_validation", validation)
    monkeypatch.setattr(coverage, "student_validation", validation)
    original.train_mixture(tmp_path, teacher, qualification, path, tmp_path / "original", spec())
    coverage.train_coverage(tmp_path, teacher, qualification, cache_path, tmp_path / "coverage", spec())
    a = torch.load(tmp_path / "original/last.pt", weights_only=False)
    b = torch.load(tmp_path / "coverage/last.pt", weights_only=False)
    for field in ["actor", "ema"]:
        assert all(torch.equal(v, b[field][k]) for k, v in a[field].items())
    assert torch.equal(a["source_rng"], b["source_rng"])
    assert a["history"] == b["history"]
