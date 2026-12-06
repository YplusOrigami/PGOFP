from types import SimpleNamespace

import pytest
import torch

from rlharness.experiments import kappa_density_refinement as empirical
from rlharness.experiments import kappa_source_cdf as source
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.utils.normalization import NormSnapshot


def test_source_cdf_matches_known_monotone_teacher_and_keeps_points_and_mask():
    z = torch.tensor([1.5, -.2, -1.7, .3, .8, -1., 2.])[None, None, :, None]
    targets = .3 + .4 * z
    ref = source.source_cdf_reference(targets, z)
    expected = torch.distributions.Normal(.3, .4).cdf(ref["points"])
    assert torch.allclose(ref["probability"], expected, atol=1e-7)
    old = empirical.empirical_cdf_reference(targets)
    assert torch.equal(ref["points"], old["points"])
    assert torch.equal(ref["valid"], old["valid"])
    assert not torch.allclose(ref["probability"], old["probability"])


def test_source_cdf_refuses_nonmonotone_teacher_and_stale_sources(tmp_path):
    noise = torch.tensor([-1., 0., 1.])[None, None, :, None]
    with pytest.raises(ValueError, match="monotone"):
        source.source_cdf_reference(-noise, noise)
    limit = torch.atanh(torch.tensor(.999))
    target = noise * limit
    ref = source.source_cdf_reference(target, noise)
    assert torch.equal(ref["valid"], torch.tensor([[[False, True, False]]]))
    path, output = tmp_path / "cache.pt", tmp_path / "source_cdf.pt"
    torch.save({"kind": "rank_mixture_coverage_cache.v1", "targets": target, "noise": noise}, path)
    source.prepare_source_cdf(path, output)
    torch.save({"kind": "rank_mixture_coverage_cache.v1", "targets": target, "noise": noise + .1}, path)
    with pytest.raises(ValueError, match="changed"):
        source.prepare_source_cdf(path, output)


def test_source_training_matches_empirical_loop_given_identical_reference(tmp_path, monkeypatch):
    config = {"obs_dim": 9, "feature_mode": "q_state", "anchor": True, "mixture_components": 4,
              "mixture_hidden": [8, 8], "steps": 4, "check_every": 2, "lr": .0003, "cdf_weight": 10., "cdf_ramp": 2}
    model = empirical.DensityRefinementStudent(config)
    norm = NormSnapshot(torch.zeros(9), torch.ones(9), 10, 0)
    noise, obs = torch.randn(3, 4, 8, 1), torch.randn(3, 9)
    teacher_path, qualification = tmp_path / "teacher.pt", tmp_path / "qualification.json"
    teacher_path.write_bytes(b"teacher fixture")
    qualification.write_bytes(b"qualification fixture")
    with torch.no_grad():
        features = model.features(obs)
    cache = {"kind": "rank_mixture_coverage_cache.v1", "coverage_bindings": {"teacher_sha256": file_hash(teacher_path)},
             "norm": norm.__dict__, "features": features, "feature_center": model.feature_center,
             "feature_scale": model.feature_scale, "noise": noise, "targets": noise + .1,
             "train_kappas": [1, 2, 4, 8]}
    path, reference = tmp_path / "cache.pt", tmp_path / "cdf.pt"
    torch.save(cache, path)
    teacher = SimpleNamespace(encoder=SimpleNamespace(score_network=model.score_network))

    @torch.no_grad()
    def validation(actor, *args, **kwargs):
        return {"worst_error": float(actor.parameters_from_features(features, 4)[0].square().mean())}

    for module in [source, empirical]:
        monkeypatch.setattr(module, "qualified_teacher", lambda *args: (teacher, norm, None))
        monkeypatch.setattr(module, "student_validation", validation)
    empirical.train_refinement(tmp_path, teacher_path, qualification, path, tmp_path / "empirical", config, "cdf", cdf_path=reference)
    ref = torch.load(reference, weights_only=False)
    monkeypatch.setattr(source, "prepare_source_cdf", lambda *args: ref)
    source.train_source_cdf(tmp_path, teacher_path, qualification, path, tmp_path / "source", config, "cdf", cdf_path=reference)
    first = torch.load(tmp_path / "empirical/last.pt", weights_only=False)
    second = torch.load(tmp_path / "source/last.pt", weights_only=False)
    for field in ["actor", "ema"]:
        assert all(torch.equal(value, second[field][key]) for key, value in first[field].items())
    assert torch.equal(first["source_rng"], second["source_rng"])
    assert first["history"] == second["history"] and first["best"] == second["best"]
    for key, entry in first["optimizer"]["state"].items():
        assert all(torch.equal(value, second["optimizer"]["state"][key][name]) for name, value in entry.items())
