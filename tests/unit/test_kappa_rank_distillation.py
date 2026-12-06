import json

import numpy as np
import pytest
import torch

from rlharness.experiments import kappa_rank_distillation as experiment
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_rank_transport import RankTransport
from rlharness.utils.normalization import NormSnapshot


@pytest.fixture
def teacher_inputs(tmp_path):
    data = tmp_path / "data"
    folder = tmp_path / "teacher"
    data.mkdir()
    folder.mkdir()
    (data / "data.npz").write_bytes(b"fixed fixture dataset")
    (data / "reference.pt").write_bytes(b"fixed fixture reference")
    norm = NormSnapshot(torch.zeros(2), torch.ones(2), 10, 0)
    torch.save({"obs_raw": torch.tensor([[.2, -.3], [.5, .7]]), "indices": np.array([0, 1]),
                "train_kappas": [1, 2, 4, 8], "norm": norm.__dict__}, data / "label_bank.pt")
    torch.save({"splits": {"train": np.array([0, 1]), "validation": np.array([2]), "test": np.array([3])}}, data / "data.pt")
    torch.manual_seed(57)
    teacher = RankTransport({"obs_dim": 2, "curve_transform": "soft_rank", "curve_points": 9,
                             "rank_points": 17, "rank_temperature": .03, "transport_points": 65})
    state = {"kind": "rank_transport.v1", "spec": teacher.spec, "actor": teacher.state_dict(), "norm": norm.__dict__,
             "dataset_sha256": file_hash(data / "data.npz"), "reference_sha256": file_hash(data / "reference.pt"),
             "label_bank_sha256": file_hash(data / "label_bank.pt"), "actor_coordinates": "ppo_residual"}
    torch.save(state, folder / "teacher.pt")
    rows = [{"seed": 2100000 + i, "length": 1, "return": 1., "discounted_return": 1., "terminated": False,
             "truncated": True, "externally_capped": False} for i in range(100)]
    q = {"passed": True, "jacobian_check_passed": True, "distribution": {"passed": True, "worst_error": .01},
         "performance": {"episodes": 100, "rows": rows, "return_mean": 1., "steps": 100, "gamma": .99, "cap": None},
         "direct_return": 1., "margin": .1, "checkpoint_sha256": file_hash(folder / "teacher.pt")}
    qualification = folder / "qualification.json"
    qualification.write_text(json.dumps(q))
    state.update(qualification=q, qualification_sha256=file_hash(qualification), source_teacher_sha256=q["checkpoint_sha256"])
    path = folder / "qualified.pt"
    torch.save(state, path)
    spec = {"obs_dim": 2, "feature_mode": "state", "hidden": [8], "condition_arch": "film", "condition_hidden": 8,
            "method": "meanflow", "anchor": True, "steps": 4, "check_every": 2}
    return data, path, qualification, spec


def test_numerical_student_cache_is_gated_and_training_only(teacher_inputs, tmp_path):
    data, teacher, qpath, spec = teacher_inputs
    q = json.loads(qpath.read_text())
    q["passed"] = False
    qpath.write_text(json.dumps(q))
    with pytest.raises(ValueError, match="qualified numerical teacher"):
        experiment.prepare_student_cache(data, teacher, qpath, tmp_path / "cache.pt", spec, noise_count=4)
    assert not (tmp_path / "cache.pt").exists()


def test_cache_chain_rule_normalizer_and_stale_binding_rejection(teacher_inputs, tmp_path):
    data, teacher, qpath, spec = teacher_inputs
    path = tmp_path / "cache.pt"
    cache = experiment.prepare_student_cache(data, teacher, qpath, path, spec, noise_count=4)
    assert cache["targets"].shape == (2, 4, 4, 1)
    assert cache["jacobians"].shape == (2, 4, 4, 4)
    assert torch.isfinite(cache["jacobians"]).all()
    assert torch.equal(cache["jacobians"][:, 0, :, 1:3], torch.zeros(2, 4, 2))
    expected = torch.diag(1 / cache["feature_scale"])
    assert torch.equal(cache["feature_jacobians"], expected[None].expand(2, -1, -1))
    assert torch.allclose(cache["features"].mean(0), torch.zeros(2), atol=1e-6)
    with pytest.raises(ValueError, match="cache recipe"):
        experiment.prepare_student_cache(data, teacher, qpath, path, spec, noise_count=8)


def same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            same(x, y)
    else:
        assert a == b


@pytest.mark.parametrize("method", ["endpoint", "sobolev", "time_jvp"])
def test_each_student_objective_resumes_exactly(teacher_inputs, tmp_path, monkeypatch, method):
    data, teacher, qpath, spec = teacher_inputs
    cache_path = tmp_path / "cache.pt"

    @torch.no_grad()
    def validation(actor, *args, **kwargs):
        return {"worst_error": float(actor.sample(torch.zeros(3, 2), 4, noise=torch.ones(3, 1)).square().mean())}

    monkeypatch.setattr(experiment, "student_validation", validation)
    experiment.train_student(data, teacher, qpath, cache_path, tmp_path / "full", spec, method, noise_count=4)
    calls = 0

    def interrupt(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated interruption")
        return validation(*args, **kwargs)

    monkeypatch.setattr(experiment, "student_validation", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        experiment.train_student(data, teacher, qpath, cache_path, tmp_path / "partial", spec, method, noise_count=4)
    monkeypatch.setattr(experiment, "student_validation", validation)
    experiment.train_student(data, teacher, qpath, cache_path, tmp_path / "partial", spec, method, noise_count=4)
    same(torch.load(tmp_path / "full/last.pt", weights_only=False), torch.load(tmp_path / "partial/last.pt", weights_only=False))
    actor = experiment.load_distilled_student(tmp_path / "partial/best.pt")[0]
    noise = torch.tensor([[-1.], [0.], [1.]])
    assert torch.equal(actor.sample(torch.zeros(3, 2), 1, noise=noise), noise.tanh())


def test_student_disallows_q_grid_and_altered_teacher_parameters(teacher_inputs, tmp_path):
    data, teacher, qpath, spec = teacher_inputs
    with pytest.raises(ValueError, match="student must be"):
        experiment.DistilledStudent({**spec, "feature_mode": "q_curve"})
    state = torch.load(teacher, weights_only=False)
    key = next(iter(state["actor"]))
    if state["actor"][key].is_floating_point():
        state["actor"][key] += .1
    else:
        key = next(k for k, v in state["actor"].items() if v.is_floating_point())
        state["actor"][key] += .1
    torch.save(state, teacher)
    with pytest.raises(ValueError, match="parameters or normalization"):
        experiment.qualified_teacher(data, teacher, qpath)


def test_whitened_q_state_projection_matches_full_state_chain_rule():
    torch.manual_seed(61)
    spec = {"obs_dim": 9, "feature_mode": "q_state", "method": "meanflow", "anchor": True,
            "hidden": [8], "condition_arch": "film", "condition_hidden": 8}
    actor = experiment.DistilledStudent(spec)
    observations = torch.randn(4, 9)
    actor.fit_feature_normalizer(observations)
    with torch.no_grad():
        actor.net.inner.out.weight.normal_(std=.1)
        actor.net.inner.conditioner[-1].weight.normal_(std=.02)
    x = observations[:1].clone().requires_grad_()
    noise = torch.tensor([[.4]], requires_grad=True)
    kappa = torch.tensor([4.], requires_grad=True)
    direct = experiment.effective_latent(actor.latent(x, kappa, noise))
    direct_grad = torch.autograd.grad(direct.sum(), (noise, x, kappa))
    features = actor.features(x).detach().requires_grad_()
    jf = torch.func.jacfwd(lambda xx: actor.features(xx[None])[0])(x[0]).detach()
    output = experiment.effective_latent(actor.net.one_step(noise, actor.flow.condition(features, kappa)))
    gz, gf, gk = torch.autograd.grad(output.sum(), (noise, features, kappa), create_graph=True)
    assert torch.allclose(gz, direct_grad[0], atol=1e-6)
    assert torch.allclose(gf @ jf, direct_grad[1], atol=1e-6)
    assert torch.allclose(gk, direct_grad[2], atol=1e-6)
    (gf @ jf).square().sum().backward()
    assert actor.net.inner.conditioner[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in actor.score_network.parameters())
