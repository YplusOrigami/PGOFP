#!/usr/bin/env python3
"""Step21 integrity, marginal fit and complete-policy latency diagnostics."""

import json
import math
import re
import shutil

import numpy as np
import torch
from audit_kappa_rank_student_round import timing
from improve_kappa_fm import DATA, ROOT, now
from run_kappa_mixture_student import CACHE, FOLDER, QUALIFICATION, TEACHER, register

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mixture_student import load_mixture_student
from rlharness.experiments.kappa_mujoco_actor import empirical_ks
from rlharness.experiments.kappa_mujoco_data import file_hash, load_dataset
from rlharness.experiments.kappa_rank_distillation import effective_latent, qualified_teacher
from rlharness.experiments.kappa_response_student import load_response_student


def verify(p, tests_log, lint_log, folder=FOLDER, cache_path=CACHE,
           code_path="src/rlharness/experiments/kappa_mixture_student.py"):
    for f, sha in p["inputs"].items():
        assert file_hash(f) == sha, f
    for f, sha in p["sources"].items():
        assert file_hash(folder / "source_snapshot" / f) == sha, f
        assert file_hash(f) == sha, f
    actor, norm, state = load_mixture_student(folder / "best.pt")
    teacher, teacher_norm, _ = qualified_teacher(DATA, TEACHER, QUALIFICATION)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    last = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
    q = json.loads((folder / "qualification.json").read_text())
    assert q["checkpoint_sha256"] == file_hash(folder / "best.pt")
    assert last["step"] == p["spec"]["steps"] == 20000
    assert last["recipe"] == state["recipe"]
    assert state["spec"] == state["recipe"]["spec"] == p["spec"]
    assert state["objective"] == state["recipe"]["objective"] == "negative_log_likelihood"
    assert state["recipe"]["cache_sha256"] == file_hash(cache_path)
    assert state["recipe"]["teacher_sha256"] == file_hash(TEACHER)
    assert state["recipe"]["qualification_sha256"] == file_hash(QUALIFICATION)
    assert state["recipe"]["code_sha256"] == file_hash(code_path)
    for key in ["mean", "std"]:
        assert torch.equal(getattr(norm, key), getattr(teacher_norm, key))
    assert norm.clip == teacher_norm.clip and norm.version == teacher_norm.version
    for key in ["feature_center", "feature_scale"]:
        assert torch.equal(getattr(actor, key), cache[key])
    teacher_weights = teacher.encoder.score_network.state_dict()
    assert all(torch.equal(v, teacher_weights[k]) for k, v in actor.score_network.state_dict().items())
    assert all(not x.requires_grad for x in actor.score_network.parameters())
    parent = torch.load(ROOT / "rank_response20_sobolev/last.pt", map_location="cpu", weights_only=False)
    assert torch.equal(last["source_rng"], parent["source_rng"])
    noise = torch.tensor([[-1.], [.3], [2.]])
    assert torch.equal(actor.sample(torch.zeros(3, 9), 1, noise=noise), noise.tanh())
    assert sum(x.numel() for x in actor.generator.parameters()) == 271356
    if not q["distribution"]["passed"] or not q["teacher_agreement"]["passed"]:
        assert not q["passed"] and q["performance"] is None and q["new_environment_steps"] == 0
    else:
        performance = q["performance"]
        assert performance["episodes"] == 100 and performance["gamma"] == .99 and performance["cap"] is None
        assert [r["seed"] for r in performance["rows"]] == list(range(2100000, 2100100))
        assert performance["steps"] == q["new_environment_steps"]
        assert q["passed"] == (performance["return_mean"] >= q["teacher_return"] - q["margin"])
    text = tests_log.read_text()
    match = re.search(r"(\d+) passed, (\d+) deselected", text)
    assert match and not re.search(r"\d+ failed", text)
    assert "All checks passed!" in lint_log.read_text()
    checks = folder / "checks"
    checks.mkdir(exist_ok=True)
    shutil.copy2(tests_log, checks / "regression.log")
    shutil.copy2(lint_log, checks / "lint.log")
    save_json(checks / "verification.json", {"time": now(), "regression_passed": int(match[1]),
              "slow_deselected": int(match[2]), "input_source_teacher_cache_normalizer_encoder_verified": True,
              "same_source_rng_as_response_baseline": True, "kappa1_exact": True, "updates": last["step"],
              "generator_parameters": 271356, "checkpoint_sha256": file_hash(folder / "best.pt"),
              "cache_sha256": file_hash(cache_path), "new_environment_steps": q["new_environment_steps"],
              "scientific_stage_passed": False, "formal_independent_runs": 0, "final_test_used": False})
    return actor, norm, teacher, cache


@torch.no_grad()
def fit(actor, norm, teacher, cache):
    arrays, metadata, _ = load_dataset(DATA / "data.npz")
    train = np.random.default_rng(55017).choice(len(cache["indices"]), 32, replace=False)
    validation = np.random.default_rng(12017).choice(metadata["splits"]["validation"], 16, replace=False)
    rows = []
    for split, positions in [("train_cached_noise", train), ("train_fresh_noise", train), ("validation_fresh_noise", validation)]:
        for position, index in enumerate(positions):
            raw = (cache["obs_raw"][index:index + 1] if split.startswith("train")
                   else torch.as_tensor(arrays["obs"][index:index + 1]))
            obs = norm.normalize(raw)
            encoded, features = teacher.encoder.features(obs), actor.features(obs)
            for j, k in enumerate(cache["train_kappas"]):
                noise = (cache["noise"][index, j] if split == "train_cached_noise" else
                         torch.randn(2048, 1, generator=torch.Generator().manual_seed(56017 + position)))
                if split == "train_cached_noise":
                    target = cache["targets"][index, j]
                elif k == 1:
                    target = effective_latent(noise)
                else:
                    target = effective_latent(teacher.latent_from_features(encoded, k, noise).float())
                generated = torch.atanh(actor.sample(obs.expand(len(noise), -1), k, noise=noise).clamp(-.999, .999))
                means, log_std, log_weight = actor.parameters_from_features(features, k)
                entropy = -(log_weight.exp() * log_weight).sum()
                rows.append({"split": split, "index": int(cache["indices"][index]) if split.startswith("train") else int(index),
                             "kappa": k, "latent_ks": empirical_ks(generated[:, 0].numpy(), target[:, 0].numpy()),
                             "negative_log_likelihood": float(-actor.log_prob_from_features(features, k, target[:, 0][None]).mean()),
                             "effective_components": math.exp(float(entropy)), "min_std": float(log_std.exp().min()),
                             "max_abs_mean": float(means.abs().max())})
            print("mixture fit", split, position + 1, "/", len(positions), flush=True)
    summaries = []
    for split in ["train_cached_noise", "train_fresh_noise", "validation_fresh_noise"]:
        group = [r for r in rows if r["split"] == split and r["kappa"] > 1]
        summaries.append({"split": split, "conditions": len(group), "median_ks": float(np.median([r["latent_ks"] for r in group])),
                          "worst_ks": max(r["latent_ks"] for r in group),
                          "mean_nll": float(np.mean([r["negative_log_likelihood"] for r in group])),
                          "median_effective_components": float(np.median([r["effective_components"] for r in group])),
                          "minimum_std": min(r["min_std"] for r in group)})
    return {"rows": rows, "summaries": summaries, "no_coupled_transport_rmse_claim": True,
            "diagnostic_only": True, "new_environment_steps": 0, "final_test_used": False}


def main(tests_log, lint_log):
    torch.set_num_threads(1)
    p = register()
    assert (FOLDER / "qualification.json").exists()
    actor, norm, teacher, cache = verify(p, tests_log, lint_log)
    inputs = [FOLDER / "preregistered.json", FOLDER / "best.pt", FOLDER / "last.pt", FOLDER / "qualification.json",
              ROOT / "rank_students15/round_audit/results.json", ROOT / "rank_students15/round_audit/completion.json",
              ROOT / "rank_response20_sobolev/best.pt"]
    sources = ["scripts/audit_kappa_mixture_student.py", "scripts/audit_kappa_rank_student_round.py"]
    protocol = {"time": now(), "diagnostic_only": True,
                "plan": "follow the step21 preregistered fit and timing protocol after all training/tests finish",
                "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in sources}}
    path = FOLDER / "diagnostic_preregistered.json"
    if path.exists():
        old = json.loads(path.read_text())
        protocol["time"] = old["time"]
        assert protocol == old
    else:
        save_json(path, protocol)
        for f in sources:
            target = FOLDER / "diagnostic_source_snapshot" / f
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, target)
    if not (FOLDER / "diagnostic.json").exists():
        fitting = fit(actor, norm, teacher, cache)
        save_json(FOLDER / "fitting.json", fitting)
        parent = load_response_student(ROOT / "rank_response20_sobolev/best.pt")[0]
        latency = timing({"response_sobolev": parent, "mixture": actor}, teacher, norm, cache["obs_raw"][:10])
        save_json(FOLDER / "latency.json", latency)
        save_json(FOLDER / "diagnostic.json", {"time": now(), "fitting": fitting, "latency": latency,
                  "new_environment_steps": 0, "diagnostic_only": True, "final_test_used": False})
    from report_kappa_mixture_student import report
    report()
    print("mixture full integrity/fit/latency audit completed", flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-log", type=Path, required=True)
    parser.add_argument("--lint-log", type=Path, required=True)
    args = parser.parse_args()
    main(args.tests_log, args.lint_log)
