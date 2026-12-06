"""Action-response cues with function-preserving expansion of the student conditioner."""

import copy
import json
from pathlib import Path

import torch

from ..algorithms.best_of_kappa import ConditionalFlow
from ..utils.normalization import NormSnapshot
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual_run import save_json
from .kappa_film_net import FiLMTimeNet
from .kappa_fm_improvements import AnchoredNet
from .kappa_mujoco_data import file_hash
from .kappa_rank_distillation import DistilledStudent, qualified_teacher, student_loss, student_validation


class ResponseStudent(DistilledStudent):
    def __init__(self, spec, network=None):
        if spec.get("feature_mode") != "q_state" or spec.get("condition_arch") != "film" or not spec.get("anchor"):
            raise ValueError("response control requires the anchored FiLM Q-state baseline")
        super().__init__(spec, network)
        old_flow = self.flow
        old_dimension = self.obs_dim + 512
        dimension = old_dimension + 2
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.get("initialization_seed", 17017))
            flow = ConditionalFlow(dimension, 1, hidden=spec["hidden"], kappa_features="log_scale",
                                   method="meanflow", kappa_max=8)
            flow.net = AnchoredNet(FiLMTimeNet(1, 2 * dimension + 3, hidden=spec["hidden"],
                                               condition_hidden=spec["condition_hidden"]), dimension)
        self.flow = flow
        self.copy_baseline_flow(old_flow)
        self.feature_center = torch.zeros(dimension)
        self.feature_scale = torch.ones(dimension)

    def copy_baseline_flow(self, baseline_flow):
        old_dimension = self.obs_dim + 512
        dimension = old_dimension + 2
        old = baseline_flow.state_dict()
        expanded = self.flow.state_dict()
        key = "net.inner.conditioner.0.weight"
        for name, value in old.items():
            if name != key:
                expanded[name] = value
        weight = torch.zeros_like(expanded[key])
        weight[:, :old_dimension] = old[key][:, :old_dimension]
        weight[:, dimension:dimension + 3] = old[key][:, old_dimension:old_dimension + 3]
        weight[:, dimension + 3:dimension + 3 + old_dimension] = old[key][:, old_dimension + 3:]
        expanded[key] = weight
        self.flow.load_state_dict(expanded)

    def _features(self, obs):
        x = obs.double()
        zero = torch.cat([x, x.new_zeros(len(x), 1)], -1)
        first = self.score_network.q1.body(zero)
        second = self.score_network.q2.body(zero)
        center = .5 * (self.score_network.q1.out(first) + self.score_network.q2.out(second))
        probes = x.new_tensor([-1., 1.])[None, :, None].expand(len(x), -1, 1)
        q1, q2 = self.score_network(x, probes)
        delta = .5 * (q1 + q2) - center
        direction = delta / delta.square().sum(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return torch.cat([obs, first.to(obs.dtype), second.to(obs.dtype), direction.to(obs.dtype)], -1)


def load_response_student(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("kind") != "rank_response_student.v1":
        raise ValueError("explicit action-response student checkpoint required")
    model = ResponseStudent(state["spec"])
    model.load_state_dict(state["actor"])
    return model.eval(), NormSnapshot(**state["norm"]), state


def prepare_response_cache(data_root, teacher_path, qualification_path, source_cache_path, output_path, spec):
    teacher, norm, _ = qualified_teacher(data_root, teacher_path, qualification_path)
    source = torch.load(source_cache_path, map_location="cpu", weights_only=False)
    if source.get("kind") != "rank_student_cache.v1" or source["bindings"]["teacher_sha256"] != file_hash(teacher_path):
        raise ValueError("frozen matched-study source cache required")
    bindings = {"source_cache_sha256": file_hash(source_cache_path), "teacher_sha256": file_hash(teacher_path),
                "response_code_sha256": file_hash(__file__), "response_gain": spec["response_gain"]}
    output_path = Path(output_path)
    if output_path.exists():
        cache = torch.load(output_path, map_location="cpu", weights_only=False)
        if cache["response_bindings"] != bindings:
            raise ValueError("response cache source or recipe changed")
        return cache
    model = ResponseStudent(spec, teacher.encoder.score_network)
    obs = norm.normalize(source["obs_raw"])
    with torch.no_grad():
        raw = torch.cat([model._features(x) for x in obs.split(8)])
        model.feature_center[:-2].copy_(source["feature_center"])
        model.feature_scale[:-2].copy_(source["feature_scale"])
        model.feature_center[-2:].copy_(raw[:, -2:].mean(0))
        model.feature_scale[-2:].copy_(raw[:, -2:].std(0, unbiased=False).clamp_min(.1) / spec["response_gain"])
        features = torch.cat([model.features(x) for x in obs.split(8)])
    jacobians = []
    for x in obs:
        with torch.enable_grad():
            jacobians.append(torch.func.jacfwd(lambda xx: model.features(xx[None])[0])(x).detach())
    jacobians = torch.stack(jacobians)
    assert_finite("response feature state Jacobians", jacobians)
    cache = {**source, "kind": "response_student_cache.v1", "response_bindings": bindings,
             "features": features, "feature_jacobians": jacobians,
             "feature_center": model.feature_center, "feature_scale": model.feature_scale}
    # The old state-feature block and every supervised transport value stay fixed.
    assert torch.allclose(features[:, :-2], source["features"], atol=1e-6)
    assert torch.allclose(jacobians[:, :-2], source["feature_jacobians"], atol=1e-6)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, output_path)
    return cache


def train_response(data_root, teacher_path, qualification_path, cache_path, folder, spec, method="endpoint"):
    teacher, _, _ = qualified_teacher(data_root, teacher_path, qualification_path)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache["response_bindings"]["teacher_sha256"] != file_hash(teacher_path):
        raise ValueError("response teacher binding changed")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    actor = ResponseStudent(spec, teacher.encoder.score_network)
    actor.feature_center.copy_(cache["feature_center"])
    actor.feature_scale.copy_(cache["feature_scale"])
    ema = freeze(copy.deepcopy(actor))
    opt = torch.optim.Adam(actor.flow.parameters(), lr=.0003)
    g = torch.Generator().manual_seed(18017)
    time_g = torch.Generator().manual_seed(28017)
    recipe = {"spec": spec, "objective": method, "cache_sha256": file_hash(cache_path), "teacher_sha256": file_hash(teacher_path)}
    start, best, history = 0, float("inf"), []
    last_path = folder / "last.pt"
    if last_path.exists():
        previous = torch.load(last_path, map_location="cpu", weights_only=False)
        if previous["recipe"] != recipe:
            raise ValueError("response resume recipe changed")
        actor.load_state_dict(previous["actor"])
        ema.load_state_dict(previous["ema"])
        opt.load_state_dict(previous["optimizer"])
        g.set_state(previous["source_rng"])
        time_g.set_state(previous["time_rng"])
        start, best, history = previous["step"], previous["best"], previous["history"]
    for step in range(start + 1, spec["steps"] + 1):
        si = torch.randint(len(cache["features"]), (32,), generator=g).repeat_interleave(len(cache["train_kappas"]) * 16)
        ki = torch.arange(len(cache["train_kappas"])).repeat_interleave(16).repeat(32)
        ni = torch.randint(cache["noise"].shape[2], (len(si),), generator=g)
        loss, derivative = student_loss(actor, cache, method, si, ki, ni, step, time_g)
        assert_finite("response student loss", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.flow.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        ema_update(ema.flow, actor.flow, .001)
        if step % spec.get("check_every", 5000) == 0 or step == spec["steps"]:
            row = {"step": step, "loss": float(loss.detach()), "derivative_loss": float(derivative.detach())}
            for variant, model in [("raw", actor), ("ema", ema)]:
                validation = student_validation(model, data_root)
                row[variant] = validation["worst_error"]
                if validation["worst_error"] < best:
                    best = validation["worst_error"]
                    torch.save({"kind": "rank_response_student.v1", "actor": model.state_dict(), "spec": spec, "norm": cache["norm"],
                                "step": step, "variant": variant, "validation": validation, "objective": method,
                                "recipe": recipe, "actor_coordinates": "ppo_residual"}, folder / "best.pt")
            history.append(row)
            torch.save({"actor": actor.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                        "source_rng": g.get_state(), "time_rng": time_g.get_state(), "step": step, "best": best,
                        "history": history, "recipe": recipe}, last_path)
            save_json(folder / "progress.json", {"history": history})
            print("response student", step, row["raw"], row["ema"], flush=True)
    result = {"steps": spec["steps"], "history": history, "best_validation_worst": best,
              "new_environment_steps": 0, "scientific_stage_passed": False, "final_test_used": False}
    save_json(folder / "summary.json", result)
    return result
