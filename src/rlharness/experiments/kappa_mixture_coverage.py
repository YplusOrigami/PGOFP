"""Coverage-only extension of the frozen step21 conditional-density experiment.

The training loop is copied from step21 without changing its sampling, objective,
optimizer, EMA or selection. Its explicit cache schema has no unused Jacobians.
"""

import copy
import json
from pathlib import Path

import numpy as np
import torch

from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual_run import save_json
from .kappa_mixture_student import GaussianMixtureStudent
from .kappa_mujoco_data import file_hash, load_dataset
from .kappa_rank_distillation import effective_latent, qualified_teacher, student_validation


@torch.no_grad()
def prepare_coverage_cache(data_root, teacher_path, qualification_path, source_path, output_path, spec):
    teacher, norm, _ = qualified_teacher(data_root, teacher_path, qualification_path)
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    if source.get("kind") != "response_student_cache.v1":
        raise ValueError("original response-feature supervision cache required")
    total = spec["coverage_states"]
    bindings = {"source_cache_sha256": file_hash(source_path), "teacher_sha256": file_hash(teacher_path),
                "qualification_sha256": file_hash(qualification_path), "dataset_sha256": file_hash(Path(data_root) / "data.npz"),
                "code_sha256": file_hash(__file__), "total_states": total, "state_seed": 61017, "noise_seed": 63017}
    output_path = Path(output_path)
    if output_path.exists():
        cache = torch.load(output_path, map_location="cpu", weights_only=False)
        if cache.get("kind") != "rank_mixture_coverage_cache.v1" or cache["coverage_bindings"] != bindings:
            raise ValueError("coverage cache inputs or source changed")
        return cache
    arrays, metadata, data_norm = load_dataset(Path(data_root) / "data.npz")
    if not torch.equal(norm.mean, data_norm.mean) or not torch.equal(norm.std, data_norm.std):
        raise ValueError("coverage must retain Dtrain normalization")
    old = len(source["indices"])
    old_indices = torch.as_tensor(source["indices"], dtype=torch.long)
    if total <= old:
        raise ValueError("coverage extension must add training states")
    if not set(source["indices"].tolist()).issubset(set(metadata["splits"]["train"].tolist())):
        raise ValueError("original bank contains non-training states")
    pool = np.setdiff1d(metadata["splits"]["train"], old_indices.numpy())
    extra = np.random.default_rng(61017).choice(pool, total - old, replace=False)
    extra_obs = torch.as_tensor(arrays["obs"][extra]).to(source["obs_raw"])
    noise = torch.randn(total - old, len(source["train_kappas"]), source["noise"].shape[2], 1,
                        generator=torch.Generator().manual_seed(63017))
    targets = torch.empty_like(noise)
    model = GaussianMixtureStudent(spec, teacher.encoder.score_network)
    model.feature_center.copy_(source["feature_center"])
    model.feature_scale.copy_(source["feature_scale"])
    features = []
    for i, raw in enumerate(extra_obs):
        obs = norm.normalize(raw[None])
        features.append(model.features(obs)[0])
        encoded = teacher.encoder.features(obs)
        if i == 0:
            checked_encoding, checked_jacobian = teacher.encoding_with_state_jacobian(obs)
        for j, k in enumerate(source["train_kappas"]):
            target = teacher.latent_from_features(encoded, k, noise[i, j]).float()
            targets[i, j] = effective_latent(target)
            if i == 0:
                original_target, _ = teacher.transport_with_jacobian(checked_encoding, checked_jacobian, k, noise[i, j])
                assert torch.equal(targets[i, j], original_target), "original teacher target formula changed"
        if (i + 1) % 128 == 0:
            print("coverage cache", i + 1, "/", total - old, flush=True)
    cache = {"kind": "rank_mixture_coverage_cache.v1", "coverage_bindings": bindings,
             "indices": torch.cat([old_indices, torch.as_tensor(extra)]),
             "obs_raw": torch.cat([source["obs_raw"], extra_obs]), "norm": source["norm"],
             "features": torch.cat([source["features"], torch.stack(features)]),
             "feature_center": source["feature_center"], "feature_scale": source["feature_scale"],
             "train_kappas": source["train_kappas"], "noise": torch.cat([source["noise"], noise]),
             "targets": torch.cat([source["targets"], targets]), "derivative_labels_generated": False,
             "target_formula_bit_exact_checked": True,
             "original_states": old, "new_environment_steps": 0, "final_test_used": False}
    assert_finite("extended cache", cache["features"], cache["targets"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".partial.pt")
    torch.save(cache, temporary)
    temporary.replace(output_path)
    return cache


def train_coverage(data_root, teacher_path, qualification_path, cache_path, folder, spec):
    teacher, norm, _ = qualified_teacher(data_root, teacher_path, qualification_path)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache.get("kind") != "rank_mixture_coverage_cache.v1" or cache["coverage_bindings"]["teacher_sha256"] != file_hash(teacher_path):
        raise ValueError("explicit extended-state mixture cache and qualified teacher required")
    if (not torch.equal(norm.mean, cache["norm"]["mean"]) or not torch.equal(norm.std, cache["norm"]["std"])
            or norm.clip != cache["norm"]["clip"] or norm.version != cache["norm"]["version"]):
        raise ValueError("mixture normalization must match frozen teacher")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    recipe = {"spec": spec, "objective": "negative_log_likelihood", "teacher_sha256": file_hash(teacher_path),
              "qualification_sha256": file_hash(qualification_path), "cache_sha256": file_hash(cache_path),
              "code_sha256": file_hash(__file__)}
    actor = GaussianMixtureStudent(spec, teacher.encoder.score_network)
    actor.feature_center.copy_(cache["feature_center"])
    actor.feature_scale.copy_(cache["feature_scale"])
    ema = freeze(copy.deepcopy(actor))
    opt = torch.optim.Adam(actor.generator.parameters(), lr=spec["lr"])
    source = torch.Generator().manual_seed(18017)
    start, best, history = 0, float("inf"), []
    if (folder / "last.pt").exists():
        state = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        if state["recipe"] != recipe:
            raise ValueError("mixture resume recipe or frozen inputs changed")
        actor.load_state_dict(state["actor"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        source.set_state(state["source_rng"])
        start, best, history = state["step"], state["best"], state["history"]
    if (folder / "summary.json").exists():
        if start != spec["steps"]:
            raise ValueError("completed mixture summary has no matching final checkpoint")
        return json.loads((folder / "summary.json").read_text())
    levels = torch.tensor(cache["train_kappas"], dtype=torch.float32)
    for step in range(start + 1, spec["steps"] + 1):
        states = torch.randint(len(cache["features"]), (32,), generator=source)
        si = states.repeat_interleave(len(levels) * 16)
        ki = torch.arange(len(levels)).repeat_interleave(16).repeat(32)
        ni = torch.randint(cache["noise"].shape[2], (len(si),), generator=source)
        features = cache["features"][states].repeat_interleave(len(levels), 0)
        targets = cache["targets"][si, ki, ni, 0].reshape(32 * len(levels), 16)
        # Reuse precisely the old selected labels, without density-squared L2
        # weights: ordinary likelihood is the defining objective of this family.
        loss = -actor.log_prob_from_features(features, levels.repeat(32), targets).mean()
        assert_finite("conditional mixture NLL", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.generator.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        ema_update(ema.generator, actor.generator, .001)
        if step % spec["check_every"] == 0 or step == spec["steps"]:
            row = {"step": step, "negative_log_likelihood": float(loss.detach())}
            for variant, model in [("raw", actor), ("ema", ema)]:
                validation = student_validation(model, data_root)
                row[variant] = validation["worst_error"]
                if validation["worst_error"] < best:
                    best = validation["worst_error"]
                    torch.save({"kind": "rank_gaussian_mixture.v1", "objective": "negative_log_likelihood",
                                "actor": model.state_dict(), "spec": spec, "norm": cache["norm"], "recipe": recipe,
                                "step": step, "variant": variant, "validation": validation,
                                "actor_coordinates": "ppo_residual"}, folder / "best.pt")
            history.append(row)
            torch.save({"actor": actor.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                        "source_rng": source.get_state(), "step": step, "best": best, "history": history,
                        "recipe": recipe}, folder / "last.pt")
            save_json(folder / "progress.json", {"history": history})
            print("mixture student", step, row["raw"], row["ema"], flush=True)
    result = {"steps": spec["steps"], "objective": "negative_log_likelihood", "history": history,
              "best_validation_worst": best, "new_environment_steps": 0,
              "scientific_stage_passed": False, "final_test_used": False}
    save_json(folder / "summary.json", result)
    return result
