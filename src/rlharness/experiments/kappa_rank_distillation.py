"""Gated student development from the separately qualified numerical teacher."""

import copy
import json
from pathlib import Path

import torch

from ..utils.normalization import NormSnapshot
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual_run import save_json
from .kappa_fm_improvements import FeatureFlow
from .kappa_mujoco_actor import distribution_validation
from .kappa_mujoco_data import file_hash
from .kappa_rank_transport import load_rank_transport
from .kappa_student_loss import grouped_transport_jacobian_loss, transport_density_weights


class DistilledStudent(FeatureFlow):
    """One-step generator with train-only whitening and no Q action-grid queries."""

    def __init__(self, spec, network=None):
        if spec.get("feature_mode") not in ("state", "q_state") or spec.get("method") != "meanflow":
            raise ValueError("student must be one-step with state or single-action Q-state features")
        super().__init__(spec, network)
        dimension = self.obs_dim if self.feature_mode == "state" else self.obs_dim + 512
        self.register_buffer("feature_center", torch.zeros(dimension))
        self.register_buffer("feature_scale", torch.ones(dimension))

    def features(self, obs):
        return (super().features(obs) - self.feature_center) / self.feature_scale

    @torch.no_grad()
    def fit_feature_normalizer(self, observations, floor=.1):
        raw = torch.cat([FeatureFlow.features(self, x) for x in observations.split(8)])
        self.feature_center.copy_(raw.mean(0))
        self.feature_scale.copy_(raw.std(0, unbiased=False).clamp_min(floor))


def effective_latent(value):
    """Match the public frozen-PPO residual decoder, including its tail clipping."""
    return torch.atanh(value.tanh().clamp(-.999, .999))


def load_distilled_student(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("kind") != "rank_distilled_student.v1":
        raise ValueError("explicit numerical-teacher student checkpoint required")
    actor = DistilledStudent(state["spec"])
    actor.load_state_dict(state["actor"])
    return actor.eval(), NormSnapshot(**state["norm"]), state


def qualified_teacher(data_root, teacher_path, qualification_path):
    data_root = Path(data_root)
    teacher, norm, state = load_rank_transport(teacher_path)
    q = json.loads(Path(qualification_path).read_text())
    performance = q.get("performance")
    if (not q.get("passed") or not q.get("distribution", {}).get("passed")
            or not q.get("jacobian_check_passed") or performance is None
            or performance["return_mean"] < q["direct_return"] - q["margin"]):
        raise ValueError("qualified numerical teacher with all gates required")
    if (performance["episodes"] != 100 or performance["gamma"] != .99 or performance["cap"] is not None
            or [r["seed"] for r in performance["rows"]] != list(range(2100000, 2100100))):
        raise ValueError("numerical teacher confirmation protocol changed")
    if (state.get("qualification") != q or state.get("qualification_sha256") != file_hash(qualification_path)
            or state.get("source_teacher_sha256") != q["checkpoint_sha256"]):
        raise ValueError("teacher qualification binding changed")
    original_path = Path(qualification_path).parent / "teacher.pt"
    if not original_path.exists() or file_hash(original_path) != q["checkpoint_sha256"]:
        raise ValueError("qualified source teacher changed or missing")
    original = torch.load(original_path, map_location="cpu", weights_only=False)
    if (original["spec"] != state["spec"] or original["actor"].keys() != state["actor"].keys()
            or any(not torch.equal(v, original["actor"][key]) for key, v in state["actor"].items())
            or any(not torch.equal(state["norm"][key], original["norm"][key]) for key in ["mean", "std"])
            or any(state["norm"][key] != original["norm"][key] for key in ["clip", "version"])):
        raise ValueError("qualified teacher parameters or normalization changed")
    for key, path in [("dataset_sha256", data_root / "data.npz"), ("reference_sha256", data_root / "reference.pt"),
                      ("label_bank_sha256", data_root / "label_bank.pt")]:
        if state.get(key) != file_hash(path):
            raise ValueError("numerical teacher training inputs changed")
    if state.get("actor_coordinates") != "ppo_residual":
        raise ValueError("frozen native-PPO coordinates required")
    return teacher, norm, state


def cache_bindings(data_root, teacher_path, qualification_path, spec, noise_count, noise_seed):
    return {"teacher_sha256": file_hash(teacher_path), "qualification_sha256": file_hash(qualification_path),
            "label_bank_sha256": file_hash(Path(data_root) / "label_bank.pt"),
            "data_metadata_sha256": file_hash(Path(data_root) / "data.pt"),
            "noise_count": noise_count, "noise_seed": noise_seed,
            "student_feature_mode": spec["feature_mode"], "feature_scale_floor": spec.get("feature_scale_floor", .1),
            "cache_code_sha256": file_hash(__file__),
            "feature_code_sha256": file_hash(Path(__file__).with_name("kappa_fm_improvements.py")),
            "teacher_code_sha256": file_hash(Path(__file__).with_name("kappa_rank_transport.py"))}


def prepare_student_cache(data_root, teacher_path, qualification_path, cache_path, spec, *, noise_count=256, noise_seed=53017):
    if noise_count < 2:
        raise ValueError("at least two source samples per condition required")
    teacher, norm, _ = qualified_teacher(data_root, teacher_path, qualification_path)
    bindings = cache_bindings(data_root, teacher_path, qualification_path, spec, noise_count, noise_seed)
    cache_path = Path(cache_path)
    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cache.get("kind") != "rank_student_cache.v1" or cache["bindings"] != bindings:
            raise ValueError("student cache recipe, code or frozen inputs changed")
        return cache
    bank = torch.load(Path(data_root) / "label_bank.pt", map_location="cpu", weights_only=False)
    metadata = torch.load(Path(data_root) / "data.pt", map_location="cpu", weights_only=False)
    if not set(bank["indices"].tolist()).issubset(set(metadata["splits"]["train"].tolist())):
        raise ValueError("student states must be exclusively from training trajectories")
    if (not torch.equal(norm.mean, bank["norm"]["mean"]) or not torch.equal(norm.std, bank["norm"]["std"])
            or norm.clip != bank["norm"]["clip"] or norm.version != bank["norm"]["version"]):
        raise ValueError("teacher normalization differs from frozen labels")
    obs = norm.normalize(bank["obs_raw"])
    levels = bank["train_kappas"]
    student = DistilledStudent(spec, teacher.encoder.score_network)
    student.fit_feature_normalizer(obs, spec.get("feature_scale_floor", .1))
    with torch.no_grad():
        features = torch.cat([student.features(x) for x in obs.split(8)])
    noise = torch.randn(len(obs), len(levels), noise_count, 1, generator=torch.Generator().manual_seed(noise_seed))
    targets = torch.empty_like(noise)
    jacobians = torch.empty(len(obs), len(levels), noise_count, obs.shape[-1] + 2)
    feature_jacobians = torch.empty(len(obs), features.shape[-1], obs.shape[-1])
    for i, x in enumerate(obs):
        encoded, encoded_jac = teacher.encoding_with_state_jacobian(x[None])
        for j, k in enumerate(levels):
            target, jac = teacher.transport_with_jacobian(encoded, encoded_jac, k, noise[i, j])
            assert_finite("cached numerical teacher target", target)
            assert_finite("cached numerical teacher Jacobian", jac)
            targets[i, j], jacobians[i, j] = target, jac
        with torch.enable_grad():
            jf = torch.func.jacfwd(lambda xx: student.features(xx[None])[0])(x)
        assert_finite("student feature state Jacobian", jf)
        feature_jacobians[i] = jf.detach()
        if (i + 1) % 32 == 0:
            print("numerical teacher cache", i + 1, "/", len(obs), flush=True)
    cache = {"kind": "rank_student_cache.v1", "bindings": bindings, "obs_raw": bank["obs_raw"], "indices": bank["indices"],
             "norm": norm.__dict__, "train_kappas": levels, "noise": noise, "targets": targets,
             "jacobians": jacobians, "features": features, "feature_jacobians": feature_jacobians,
             "feature_center": student.feature_center, "feature_scale": student.feature_scale,
             "density_weights": transport_density_weights(targets, window=min(32, noise_count - 1)),
             "jacobian_columns": ["noise", "normalized_state", "log_kappa"],
             "new_environment_steps": 0, "final_test_used": False}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".partial.pt")
    torch.save(cache, temporary)
    temporary.replace(cache_path)
    return cache


def student_validation(actor, data_root, *, samples=1024, states=8):
    return distribution_validation(actor, data_root, samples=samples, states=states)


def student_loss(actor, cache, method, si, ki, ni, step, time_generator):
    if method not in ("endpoint", "sobolev", "time_jvp"):
        raise ValueError("unknown numerical-teacher student objective")
    derivative = method == "sobolev"
    features = cache["features"][si].detach().requires_grad_(derivative)
    levels = torch.tensor(cache["train_kappas"], dtype=features.dtype)[ki].requires_grad_(derivative)
    noise = cache["noise"][si, ki, ni].detach().requires_grad_(derivative)
    targets = cache["targets"][si, ki, ni]
    weights = cache["density_weights"][si, ki, ni]
    if method == "time_jvp":
        loss, _ = actor.flow.loss(features, levels, targets.tanh(), time_generator, noise=noise)
        return loss, loss.new_zeros(())
    prediction = effective_latent(actor.net.one_step(noise, actor.flow.condition(features, levels)))
    endpoint = (weights * (prediction - targets).square()).mean()
    jacobian_loss = endpoint.new_zeros(())
    if derivative:
        gz, gf, gk = torch.autograd.grad(prediction.sum(), (noise, features, levels), create_graph=True)
        gs = torch.bmm(gf[:, None, :], cache["feature_jacobians"][si]).squeeze(1)
        predicted = torch.cat([gz, gs, gk[:, None] * levels[:, None]], -1)
        jacobian_loss = grouped_transport_jacobian_loss(predicted, cache["jacobians"][si, ki, ni], weights, actor.obs_dim)
    coefficient = .05 * min(1., step / 2000)
    return endpoint + coefficient * jacobian_loss, jacobian_loss


def train_student(data_root, teacher_path, qualification_path, cache_path, folder, spec, method, *, noise_count=256, noise_seed=53017):
    teacher, _, _ = qualified_teacher(data_root, teacher_path, qualification_path)
    cache = prepare_student_cache(data_root, teacher_path, qualification_path, cache_path, spec,
                                  noise_count=noise_count, noise_seed=noise_seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    actor = DistilledStudent(spec, teacher.encoder.score_network)
    actor.feature_center.copy_(cache["feature_center"])
    actor.feature_scale.copy_(cache["feature_scale"])
    ema = freeze(copy.deepcopy(actor))
    optimizer = torch.optim.Adam(actor.flow.parameters(), lr=spec.get("lr", .0003))
    source_generator = torch.Generator().manual_seed(18017)
    time_generator = torch.Generator().manual_seed(28017)
    recipe = {"spec": spec, "objective": method, "cache_sha256": file_hash(cache_path),
              "teacher_sha256": file_hash(teacher_path), "cache_bindings": cache["bindings"]}
    best, start, history = float("inf"), 0, []
    last_path = folder / "last.pt"
    if last_path.exists():
        previous = torch.load(last_path, map_location="cpu", weights_only=False)
        if previous["recipe"] != recipe:
            raise ValueError("student resume objective, cache, architecture or inputs changed")
        actor.load_state_dict(previous["actor"])
        ema.load_state_dict(previous["ema"])
        optimizer.load_state_dict(previous["optimizer"])
        source_generator.set_state(previous["source_rng"])
        time_generator.set_state(previous["time_rng"])
        start, best, history = previous["step"], previous["best"], previous["history"]
    for step in range(start + 1, spec["steps"] + 1):
        si = torch.randint(len(cache["features"]), (32,), generator=source_generator).repeat_interleave(len(cache["train_kappas"]) * 16)
        ki = torch.arange(len(cache["train_kappas"])).repeat_interleave(16).repeat(32)
        ni = torch.randint(noise_count, (len(si),), generator=source_generator)
        loss, derivative = student_loss(actor, cache, method, si, ki, ni, step, time_generator)
        assert_finite("numerical teacher student loss", loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.flow.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        ema_update(ema.flow, actor.flow, .001)
        if step % spec.get("check_every", 5000) == 0 or step == spec["steps"]:
            row = {"step": step, "loss": float(loss.detach()), "derivative_loss": float(derivative.detach())}
            for variant, model in [("raw", actor), ("ema", ema)]:
                validation = student_validation(model, data_root)
                row[variant] = validation["worst_error"]
                if validation["worst_error"] < best:
                    best = validation["worst_error"]
                    torch.save({"kind": "rank_distilled_student.v1", "actor": model.state_dict(), "spec": spec,
                                "norm": cache["norm"], "step": step, "variant": variant, "validation": validation,
                                "objective": method, "recipe": recipe, "actor_coordinates": "ppo_residual"}, folder / "best.pt")
            history.append(row)
            torch.save({"actor": actor.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                        "source_rng": source_generator.get_state(), "time_rng": time_generator.get_state(),
                        "step": step, "best": best, "history": history, "recipe": recipe}, last_path)
            save_json(folder / "progress.json", {"history": history})
            print("rank student", method, step, "validation", row["raw"], row["ema"], flush=True)
    result = {"objective": method, "steps": spec["steps"], "warmup_steps": 0, "history": history,
              "best_validation_worst": best, "new_environment_steps": 0, "original_time_jvp": method == "time_jvp",
              "scientific_stage_passed": False, "final_test_used": False}
    save_json(folder / "summary.json", result)
    return result
