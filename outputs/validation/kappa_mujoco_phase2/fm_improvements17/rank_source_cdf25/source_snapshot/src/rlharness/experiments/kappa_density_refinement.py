"""Separate training-budget and empirical-CDF controls for a fixed mixture actor."""

import copy
import json
import math
from pathlib import Path

import torch

from ..utils.normalization import NormSnapshot
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual_run import save_json
from .kappa_mixture_student import GaussianMixtureStudent
from .kappa_mujoco_data import file_hash
from .kappa_rank_distillation import qualified_teacher, student_validation

OBJECTIVES = {"budget": "negative_log_likelihood", "cdf": "negative_log_likelihood_plus_cdf"}


class DensityRefinementStudent(GaussianMixtureStudent):
    def cdf_from_features(self, features, kappa, points):
        if points.ndim != 2 or points.shape[0] != len(features):
            raise ValueError("CDF points must have shape [conditions,points]")
        means, log_std, log_weight = self.parameters_from_features(features, kappa)
        standardized = (points[..., None] - means[:, None]) * (-log_std[:, None]).exp()
        normal = .5 * (1 + torch.erf(standardized / math.sqrt(2)))
        return (normal * log_weight.exp()[:, None]).sum(-1)


def load_refinement(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    variant = state.get("recipe", {}).get("variant")
    if (state.get("kind") != "rank_density_refinement.v1" or variant not in OBJECTIVES
            or state.get("objective") != OBJECTIVES[variant]):
        raise ValueError("explicit density-refinement checkpoint required")
    model = DensityRefinementStudent(state["spec"])
    model.load_state_dict(state["actor"])
    return model.eval(), NormSnapshot(**state["norm"]), state


def empirical_cdf_reference(targets):
    """Mid-CDF handles ties; public-decoder clipping atoms are excluded from this auxiliary loss."""
    if targets.ndim != 4 or targets.shape[-1] != 1 or targets.shape[-2] < 2:
        raise ValueError("teacher targets must be [states,kappas,samples>=2,1]")
    points = targets[..., 0].sort(-1).values.contiguous()
    lower = torch.searchsorted(points, points, right=False)
    upper = torch.searchsorted(points, points, right=True)
    probability = (lower + upper).to(points.dtype) / (2 * points.shape[-1])
    limit = torch.atanh(points.new_tensor(.999))
    valid = (points > -limit) & (points < limit)
    return {"points": points, "probability": probability, "valid": valid}


def prepare_cdf_reference(cache_path, output_path):
    bindings = {"cache_sha256": file_hash(cache_path), "code_sha256": file_hash(__file__)}
    output_path = Path(output_path)
    if output_path.exists():
        reference = torch.load(output_path, map_location="cpu", weights_only=False)
        if reference.get("kind") != "empirical_mid_cdf.v1" or reference["bindings"] != bindings:
            raise ValueError("CDF reference or source inputs changed")
        return reference
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache.get("kind") != "rank_mixture_coverage_cache.v1":
        raise ValueError("fixed coverage cache required")
    reference = {"kind": "empirical_mid_cdf.v1", "bindings": bindings,
                 **empirical_cdf_reference(cache["targets"]), "new_environment_steps": 0}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".partial.pt")
    torch.save(reference, temporary)
    temporary.replace(output_path)
    return reference


def train_refinement(data_root, teacher_path, qualification_path, cache_path, folder, spec, variant,
                     *, parent_last=None, parent_best=None, cdf_path=None):
    if variant not in OBJECTIVES or (variant == "budget") != (parent_last is not None and parent_best is not None):
        raise ValueError("budget requires both parent checkpoints; CDF starts from the original initialization")
    teacher, norm, _ = qualified_teacher(data_root, teacher_path, qualification_path)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if (cache.get("kind") != "rank_mixture_coverage_cache.v1"
            or cache["coverage_bindings"]["teacher_sha256"] != file_hash(teacher_path)):
        raise ValueError("fixed coverage cache and qualified teacher required")
    if (not torch.equal(norm.mean, cache["norm"]["mean"]) or not torch.equal(norm.std, cache["norm"]["std"])
            or norm.clip != cache["norm"]["clip"] or norm.version != cache["norm"]["version"]):
        raise ValueError("frozen normalization changed")
    reference = None
    if variant == "cdf":
        if spec.get("cdf_weight", 0) <= 0 or spec.get("cdf_ramp", 0) <= 0 or cdf_path is None:
            raise ValueError("CDF weight, ramp and reference required")
        reference = prepare_cdf_reference(cache_path, cdf_path)
    recipe = {"spec": spec, "variant": variant, "objective": OBJECTIVES[variant],
              "teacher_sha256": file_hash(teacher_path), "qualification_sha256": file_hash(qualification_path),
              "cache_sha256": file_hash(cache_path), "code_sha256": file_hash(__file__),
              "parent_last_sha256": file_hash(parent_last) if parent_last else None,
              "parent_best_sha256": file_hash(parent_best) if parent_best else None,
              "cdf_reference_sha256": file_hash(cdf_path) if cdf_path else None}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    actor = DensityRefinementStudent(spec, teacher.encoder.score_network)
    actor.feature_center.copy_(cache["feature_center"])
    actor.feature_scale.copy_(cache["feature_scale"])
    ema = freeze(copy.deepcopy(actor))
    opt = torch.optim.Adam(actor.generator.parameters(), lr=spec["lr"])
    source = torch.Generator().manual_seed(18017)
    start, inherited, best, history = 0, 0, float("inf"), []
    if parent_last:
        parent = torch.load(parent_last, map_location="cpu", weights_only=False)
        selected = torch.load(parent_best, map_location="cpu", weights_only=False)
        if (parent["recipe"]["spec"] != {**spec, "steps": parent["step"]}
                or parent["recipe"]["objective"] != "negative_log_likelihood"
                or parent["recipe"]["cache_sha256"] != recipe["cache_sha256"]
                or selected["recipe"] != parent["recipe"] or parent["step"] >= spec["steps"]):
            raise ValueError("continuation changes more than training budget or parent binding")
        start = inherited = parent["step"]
        actor.load_state_dict(parent["actor"])
        ema.load_state_dict(parent["ema"])
        opt.load_state_dict(parent["optimizer"])
        source.set_state(parent["source_rng"])
        best, history = parent["best"], copy.deepcopy(parent["history"])
        if not (folder / "last.pt").exists():
            torch.save({**selected, "kind": "rank_density_refinement.v1", "objective": OBJECTIVES[variant],
                        "spec": spec, "recipe": recipe}, folder / "best.pt")
            save_json(folder / "continuation_manifest.json", {"parent_step": start,
                      "parent_last_sha256": recipe["parent_last_sha256"], "parent_best_sha256": recipe["parent_best_sha256"],
                      "inherits_actor_ema_adam_source_rng_and_previous_best": True, "new_environment_steps": 0})
    last_path = folder / "last.pt"
    if last_path.exists():
        previous = torch.load(last_path, map_location="cpu", weights_only=False)
        if previous["recipe"] != recipe:
            raise ValueError("refinement resume inputs, objective or recipe changed")
        actor.load_state_dict(previous["actor"])
        ema.load_state_dict(previous["ema"])
        opt.load_state_dict(previous["optimizer"])
        source.set_state(previous["source_rng"])
        start, best, history = previous["step"], previous["best"], previous["history"]
    if (folder / "summary.json").exists():
        if start != spec["steps"]:
            raise ValueError("completed refinement has no matching final checkpoint")
        return json.loads((folder / "summary.json").read_text())
    levels = torch.tensor(cache["train_kappas"], dtype=torch.float32)
    for step in range(start + 1, spec["steps"] + 1):
        states = torch.randint(len(cache["features"]), (32,), generator=source)
        si = states.repeat_interleave(len(levels) * 16)
        ki = torch.arange(len(levels)).repeat_interleave(16).repeat(32)
        ni = torch.randint(cache["noise"].shape[2], (len(si),), generator=source)
        features = cache["features"][states].repeat_interleave(len(levels), 0)
        kappa = levels.repeat(32)
        targets = cache["targets"][si, ki, ni, 0].reshape(32 * len(levels), 16)
        nll = -actor.log_prob_from_features(features, kappa, targets).mean()
        auxiliary = nll.new_zeros(())
        if reference is not None:
            points = reference["points"][si, ki, ni].reshape_as(targets)
            probability = reference["probability"][si, ki, ni].reshape_as(targets)
            mask = reference["valid"][si, ki, ni].reshape_as(targets)
            predicted = actor.cdf_from_features(features, kappa, points)
            auxiliary = ((predicted - probability).square() * mask).sum() / mask.sum().clamp_min(1)
        weight = spec["cdf_weight"] * min(1., step / spec["cdf_ramp"]) if reference is not None else 0
        loss = nll + weight * auxiliary
        assert_finite("density refinement loss", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.generator.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        ema_update(ema.generator, actor.generator, .001)
        if step % spec["check_every"] == 0 or step == spec["steps"]:
            row = {"step": step, "negative_log_likelihood": float(nll.detach())}
            if reference is not None:
                row.update({"cdf_loss": float(auxiliary.detach()), "cdf_weight": weight})
            for name, model in [("raw", actor), ("ema", ema)]:
                validation = student_validation(model, data_root)
                row[name] = validation["worst_error"]
                if validation["worst_error"] < best:
                    best = validation["worst_error"]
                    torch.save({"kind": "rank_density_refinement.v1", "objective": OBJECTIVES[variant],
                                "actor": model.state_dict(), "spec": spec, "norm": cache["norm"], "recipe": recipe,
                                "step": step, "variant": name, "validation": validation,
                                "actor_coordinates": "ppo_residual"}, folder / "best.pt")
            history.append(row)
            torch.save({"actor": actor.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                        "source_rng": source.get_state(), "step": step, "best": best, "history": history,
                        "recipe": recipe}, last_path)
            save_json(folder / "progress.json", {"history": history})
            print("density refinement", variant, step, row["raw"], row["ema"], flush=True)
    result = {"steps": spec["steps"], "inherited_updates": inherited,
              "extra_gradient_updates": spec["steps"] - inherited, "history": history,
              "objective": OBJECTIVES[variant], "best_validation_worst": best, "new_environment_steps": 0,
              "scientific_stage_passed": False, "final_test_used": False}
    save_json(folder / "summary.json", result)
    return result
