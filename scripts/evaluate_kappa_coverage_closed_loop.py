#!/usr/bin/env python3
"""Preregistered closed-loop diagnosis of frozen, ranking-unqualified coverage scorers."""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from run_kappa_failure_coverage import BASE, TRIAL, register, verify_arm_inputs
from run_kappa_mujoco_phase2 import direct_validation

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_paired_evaluation import paired_comparison

PARENT = BASE / "pilot17"
COVERAGE = BASE / "failure_coverage17"
ROOT = COVERAGE / "closed_loop_diagnostic"
SEEDS = list(range(1800000, 1800020))
SOURCES = (
    "scripts/evaluate_kappa_coverage_closed_loop.py",
    "src/rlharness/experiments/kappa_paired_evaluation.py",
    "tests/unit/test_kappa_paired_evaluation.py",
    "scripts/run_kappa_mujoco_phase2.py",
    "src/rlharness/experiments/kappa_mujoco_data.py",
    "src/rlharness/experiments/kappa_residual_q.py",
    "src/rlharness/algorithms/best_of_kappa/__init__.py",
)


def validate_result(result):
    if sorted(row["seed"] for row in result["rows"]) != SEEDS:
        raise ValueError("closed-loop episode seeds changed or duplicated")
    if result["episodes"] != 20 or result["gamma"] != 0.99 or result["cap"] is not None:
        raise ValueError("closed-loop episode protocol changed")
    returns = np.array([row["return"] for row in result["rows"]])
    if not np.isfinite(returns).all() or not np.isclose(result["return_mean"], returns.mean(), atol=1e-8):
        raise ValueError("invalid cached episode returns")
    if sum(row["length"] for row in result["rows"]) != result["steps"]:
        raise ValueError("closed-loop environment step ledger mismatch")
    if any(not 0 < row["length"] <= 1000 or row["externally_capped"] for row in result["rows"]):
        raise ValueError("closed-loop episode length protocol changed")
    if any(not (row["terminated"] or row["truncated"]) for row in result["rows"]):
        raise ValueError("closed-loop episode was not completed")
    if not np.isclose(result["failure_rate"], np.mean([row["terminated"] for row in result["rows"]])):
        raise ValueError("cached failure-rate summary differs from episodes")


def preregister():
    register(PARENT, COVERAGE)
    ROOT.mkdir(exist_ok=True)
    inherited = {
        "reference": PARENT / "direct_validation/reference.json",
        "baseline": PARENT / f"direct_validation/{TRIAL}.json",
    }
    for path in inherited.values():
        validate_result(json.loads(path.read_text()))
    reference = json.loads(inherited["reference"].read_text())
    baseline = json.loads(inherited["baseline"].read_text())
    if reference["reference_sha256"] != file_hash(PARENT / "reference.pt"):
        raise ValueError("inherited reference evaluation policy differs")
    if baseline["scorer_sha256"] != file_hash(PARENT / f"{TRIAL}/best.pt") or baseline["kappa"] != 4:
        raise ValueError("inherited baseline scorer differs")
    previous = json.loads((PARENT / "results.json").read_text())
    for name in ("scripts/run_kappa_mujoco_phase2.py", "src/rlharness/experiments/kappa_mujoco_data.py",
                 "src/rlharness/experiments/kappa_residual_q.py"):
        if previous["source_sha256"][name] != file_hash(name):
            raise ValueError(f"inherited evaluation source changed: {name}")
    inputs = [PARENT / "reference.pt", PARENT / f"{TRIAL}/best.pt", *inherited.values()]
    for arm in ("uniform", "failure"):
        folder = COVERAGE / arm
        verify_arm_inputs(folder)
        inputs.extend(folder / name for name in (
            "sealed_inputs.json", "reference.pt", "protocol.json", f"{TRIAL}/best.pt",
            f"{TRIAL}/qualification.json",
        ))
    inputs += [COVERAGE / "results.json", COVERAGE / "preregistered.json"]
    path = ROOT / "preregistered.json"
    if path.exists():
        registration = json.loads(path.read_text())
        for name, sha in registration["input_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"registered diagnostic input changed: {name}")
        for name, sha in registration["source_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"registered diagnostic source changed: {name}")
        return registration
    registration = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "coverage_closed_loop_development_diagnostic",
        "diagnostic_only": True, "env_id": "InvertedDoublePendulum-v5",
        "episode_seeds": SEEDS, "episodes_per_policy": 20, "kappa": 4,
        "gamma": 0.99, "max_episode_steps": 1000,
        "primary_contrast": "failure minus uniform, mean raw episodic return",
        "secondary_contrasts": ["failure minus baseline", "failure minus reference"],
        "secondary_metrics": ["discounted return", "episode length", "true termination rate"],
        "bootstrap_seed": 22017, "bootstrap_repeats": 5000,
        "evaluation": "same per-step action RNG convention as original evaluation; paired environment seeds",
        "inherited_policies": ["reference", "baseline same residual-LayerNorm architecture"],
        "new_policies": ["uniform", "failure"], "max_new_environment_steps": 40000,
        "no_redraw": "reuse completed evaluations after hash and protocol checks; no adaptive seed extension",
        "scope": "diagnosis only; no optimizer updates, model selection, gate changes or scientific actor training",
        "final_test_used": False,
        "uncertainty": "single development training seed; unadjusted episode bootstrap, not across training seeds",
        "input_sha256": {str(p): file_hash(p) for p in inputs},
        "source_sha256": {name: file_hash(name) for name in SOURCES},
    }
    save_json(path, registration)
    for name in SOURCES:
        destination = ROOT / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, destination)
    for name, source in inherited.items():
        shutil.copy2(source, ROOT / f"{name}.json")
    return registration


def evaluate(arm):
    preregister()
    folder = COVERAGE / arm
    cached_reference = folder / "direct_validation/reference.json"
    cached_reference.parent.mkdir(exist_ok=True)
    source = ROOT / "reference.json"
    if cached_reference.exists():
        if file_hash(cached_reference) != file_hash(source):
            raise ValueError("arm reference cache differs from frozen shared reference")
    else:
        shutil.copy2(source, cached_reference)
    result = direct_validation(folder, TRIAL, diagnostic=True)
    validate_result(result)
    if result["kappa"] != 4 or not result["diagnostic_only"]:
        raise ValueError("unqualified model must remain diagnostic-only")
    # Keep the evaluation artifact in the registered diagnostic folder as well.
    shutil.copy2(folder / f"direct_validation/{TRIAL}.json", ROOT / f"{arm}.json")


def report():
    registration = preregister()
    models = {name: json.loads((ROOT / f"{name}.json").read_text())
              for name in ("reference", "baseline", "uniform", "failure")}
    for model in models.values():
        validate_result(model)
    comparisons = {
        f"failure_minus_{name}": paired_comparison(
            models["failure"], models[name], seed=registration["bootstrap_seed"],
            repeats=registration["bootstrap_repeats"],
        ) for name in ("uniform", "baseline", "reference")
    }
    summaries = {
        name: {"return_mean": r["return_mean"],
               "discounted_return_mean": float(np.mean([x["discounted_return"] for x in r["rows"]])),
               "failure_rate": r["failure_rate"], "length_mean": r["length_mean"], "steps": r["steps"]}
        for name, r in models.items()
    }
    result = {
        "kind": registration["kind"], "status": "complete", "diagnostic_only": True,
        "models": summaries, "comparisons": comparisons,
        "primary_contrast": registration["primary_contrast"],
        "scientific_stage_passed": False, "ranking_gate_unchanged": True,
        "final_test_used": False, "formal_independent_runs": 0,
        "ledger": {"new_policy_evaluation_steps": sum(models[a]["steps"] for a in ("uniform", "failure")),
                   "inherited_policy_evaluation_steps_not_repeated": sum(models[a]["steps"] for a in ("reference", "baseline")),
                   "new_training_steps": 0, "new_mc_steps": 0, "final_test_steps": 0},
        "preregistration_sha256": file_hash(ROOT / "preregistered.json"),
        "episode_artifact_sha256": {name: file_hash(ROOT / f"{name}.json") for name in models},
        "limitation": registration["uncertainty"],
    }
    save_json(ROOT / "results.json", result)
    print(json.dumps({"models": summaries, "raw_return_comparisons": {
        name: value["metrics"]["return"] for name, value in comparisons.items()
    }, "ledger": result["ledger"]}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["register", "evaluate", "report", "all"], required=True)
    parser.add_argument("--arm", choices=["uniform", "failure", "both"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(1)
    preregister()
    if args.stage in ("evaluate", "all"):
        for arm in (("uniform", "failure") if args.arm == "both" else (args.arm,)):
            evaluate(arm)
    if args.stage in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
