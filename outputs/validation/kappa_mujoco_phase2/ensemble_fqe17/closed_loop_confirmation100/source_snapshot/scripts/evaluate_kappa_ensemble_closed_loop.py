#!/usr/bin/env python3
"""Paired closed-loop validation of the frozen, ranking-qualified mean FQE teacher."""

import argparse
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from evaluate_kappa_coverage_closed_loop import validate_result
from run_kappa_ensemble_fqe import PARENT
from run_kappa_ensemble_fqe import ROOT as ENSEMBLE_ROOT
from run_kappa_ensemble_fqe import register as verify_ensemble

from rlharness.algorithms.best_of_kappa import best_of_kappa
from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_ensemble_fqe import load_ensemble
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_paired_evaluation import paired_comparison

ROOT = ENSEMBLE_ROOT / "closed_loop_validation"
CHECKPOINT = ENSEMBLE_ROOT / "mean/qualified_ensemble.pt"
SEEDS = list(range(1800000, 1800020))
SOURCES = (
    "scripts/evaluate_kappa_ensemble_closed_loop.py", "scripts/run_kappa_ensemble_fqe.py",
    "scripts/evaluate_kappa_coverage_closed_loop.py", "scripts/run_kappa_mujoco_phase2.py",
    "src/rlharness/experiments/kappa_ensemble_fqe.py",
    "src/rlharness/experiments/kappa_paired_evaluation.py",
    "src/rlharness/experiments/kappa_mujoco_data.py",
    "src/rlharness/experiments/kappa_residual_q.py",
    "src/rlharness/algorithms/best_of_kappa/sampling.py",
)


def preregister():
    verify_ensemble()
    scorer, _, state = load_ensemble(CHECKPOINT, PARENT)
    if scorer.rule != "mean" or not state["qualification"]["passed"]:
        raise ValueError("frozen ranking-qualified mean scorer required")
    if state["qualification"]["critic_checkpoint_sha256"] != file_hash(ENSEMBLE_ROOT / "mean/best_ensemble.pt"):
        raise ValueError("qualified scorer differs from selected best checkpoint")
    ROOT.mkdir(exist_ok=True)
    inherited = {
        "reference": PARENT / "direct_validation/reference.json",
        "min_teacher": PARENT / "direct_validation/fqe_residual_ln.json",
    }
    for name, path in inherited.items():
        result = json.loads(path.read_text())
        validate_result(result)
        if name == "reference" and result["reference_sha256"] != file_hash(PARENT / "reference.pt"):
            raise ValueError("inherited reference differs")
        if name == "min_teacher" and (
            result["scorer_sha256"] != file_hash(PARENT / "fqe_residual_ln/best.pt") or result["kappa"] != 4
        ):
            raise ValueError("inherited min teacher differs")
    previous = json.loads((PARENT / "results.json").read_text())
    for name in ("scripts/run_kappa_mujoco_phase2.py", "src/rlharness/experiments/kappa_mujoco_data.py",
                 "src/rlharness/experiments/kappa_residual_q.py"):
        if previous["source_sha256"][name] != file_hash(name):
            raise ValueError(f"inherited evaluation code changed: {name}")
    if previous["execution"]["torch"] != torch.__version__ or previous["execution"]["python"] != platform.python_version():
        raise ValueError("inherited evaluation runtime changed")
    inputs = [CHECKPOINT, ENSEMBLE_ROOT / "mean/best_ensemble.pt", ENSEMBLE_ROOT / "mean/qualification.json",
              ENSEMBLE_ROOT / "results.json", ENSEMBLE_ROOT / "preregistered.json",
              PARENT / "protocol.json", PARENT / "reference.pt", PARENT / "fqe_residual_ln/best.pt",
              *inherited.values()]
    path = ROOT / "preregistered.json"
    if path.exists():
        registration = json.loads(path.read_text())
        for name, sha in registration["input_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"registered teacher-validation input changed: {name}")
        for name, sha in registration["source_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"registered teacher-validation source changed: {name}")
        return registration
    registration = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "mean_ensemble_teacher_closed_loop_development_validation",
        "episode_seeds": SEEDS, "episodes": 20, "kappa": 4, "gamma": 0.99,
        "max_episode_steps": 1000, "aggregation": "mean", "selected_training_step": state["step"],
        "primary_contrast": "mean teacher minus reference, raw episodic return",
        "secondary_contrast": "mean teacher minus same-architecture min teacher",
        "secondary_metrics": ["discounted return", "length", "true termination rate"],
        "bootstrap_seed": 22017, "bootstrap_repeats": 5000,
        "direct_teacher_gate": "paired mean-teacher minus PPO raw-return bootstrap 95% lower bound > 0",
        "scope": "one frozen teacher, no optimizer updates, checkpoint/aggregation/seed changes or actor training",
        "max_new_environment_steps": 20000,
        "inherited_evaluations": ["reference", "min_teacher"],
        "no_redraw": "reuse completed evaluations after checks; no adaptive addition of seeds",
        "final_test_used": False,
        "limitation": "one development training seed and reused validation episodes; no independent final-test claim",
        "input_sha256": {str(path): file_hash(path) for path in inputs},
        "source_sha256": {name: file_hash(name) for name in SOURCES},
    }
    save_json(path, registration)
    for name in SOURCES:
        target = ROOT / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, target)
    for name, path in inherited.items():
        shutil.copy2(path, ROOT / f"{name}.json")
    return registration


def evaluate():
    p = preregister()
    path = ROOT / "mean_teacher.json"
    if path.exists():
        cached = json.loads(path.read_text())
        validate_result(cached)
        if cached["scorer_sha256"] != file_hash(CHECKPOINT) or cached["aggregation"] != "mean":
            raise ValueError("cached teacher checkpoint or aggregation changed")
        return cached
    protocol = json.loads((PARENT / "protocol.json").read_text())
    reference = load_reference(PARENT, protocol)
    scorer, _, _ = load_ensemble(CHECKPOINT, PARENT)

    def act(obs, generator):
        candidates = reference.sample(obs, p["kappa"], generator)
        scores = scorer.min_q(obs, candidates)  # Explicit adapter returns the registered mean.
        return best_of_kappa(candidates, scores, [p["kappa"]], generator)[0][:, 0]

    result = evaluate_policy(protocol["env_id"], act, episodes=p["episodes"],
                             seed_base=p["episode_seeds"][0], gamma=p["gamma"])
    result.update({"aggregation": "mean", "kappa": 4, "scorer_sha256": file_hash(CHECKPOINT),
                   "reference_sha256": file_hash(PARENT / "reference.pt"),
                   "split": "validation_environment_seeds", "ranking_qualified": True})
    validate_result(result)
    save_json(path, result)
    print("Mean teacher return", result["return_mean"], "steps", result["steps"], flush=True)
    return result


def report():
    p = preregister()
    models = {name: json.loads((ROOT / f"{name}.json").read_text())
              for name in ("reference", "min_teacher", "mean_teacher")}
    for model in models.values():
        validate_result(model)
    comparisons = {f"mean_minus_{name}": paired_comparison(
        models["mean_teacher"], models[name], seed=p["bootstrap_seed"], repeats=p["bootstrap_repeats"],
    ) for name in ("reference", "min_teacher")}
    gate = comparisons["mean_minus_reference"]["metrics"]["return"]["paired_bootstrap_95ci"][0] > 0
    summaries = {name: {
        "return_mean": model["return_mean"],
        "discounted_return_mean": float(np.mean([row["discounted_return"] for row in model["rows"]])),
        "failure_rate": model["failure_rate"], "length_mean": model["length_mean"], "steps": model["steps"],
    } for name, model in models.items()}
    result = {
        "kind": p["kind"], "status": "complete", "models": summaries, "comparisons": comparisons,
        "ranking_gate_passed": True, "direct_teacher_gate_passed": bool(gate),
        "scientific_stage_passed": False, "formal_independent_runs": 0, "final_test_used": False,
        "ledger": {"new_policy_evaluation_steps": models["mean_teacher"]["steps"],
                   "inherited_evaluation_steps_not_repeated": sum(models[n]["steps"] for n in ("reference", "min_teacher")),
                   "new_training_steps": 0, "new_mc_steps": 0, "final_test_steps": 0},
        "preregistration_sha256": file_hash(ROOT / "preregistered.json"),
        "episode_artifact_sha256": {name: file_hash(ROOT / f"{name}.json") for name in models},
        "limitation": p["limitation"],
    }
    save_json(ROOT / "results.json", result)
    print(json.dumps({"models": summaries, "raw_return_comparisons": {
        name: value["metrics"]["return"] for name, value in comparisons.items()
    }, "direct_teacher_gate_passed": gate, "ledger": result["ledger"]}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["register", "evaluate", "report", "all"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    preregister()
    if args.stage in ("evaluate", "all"):
        evaluate()
    if args.stage in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
