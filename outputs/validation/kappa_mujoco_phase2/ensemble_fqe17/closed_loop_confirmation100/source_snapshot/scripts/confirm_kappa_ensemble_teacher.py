#!/usr/bin/env python3
"""One independent fixed-size confirmation; exploratory episodes are never pooled."""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from evaluate_kappa_ensemble_closed_loop import preregister as verify_exploration
from run_kappa_ensemble_fqe import PARENT
from run_kappa_ensemble_fqe import ROOT as ENSEMBLE_ROOT

from rlharness.algorithms.best_of_kappa import best_of_kappa
from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_ensemble_fqe import load_ensemble
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_paired_evaluation import paired_comparison

ROOT = ENSEMBLE_ROOT / "closed_loop_confirmation100"
SEEDS = list(range(2100000, 2100100))
POLICIES = ("reference", "min", "mean")
SOURCES = (
    "scripts/confirm_kappa_ensemble_teacher.py", "scripts/evaluate_kappa_ensemble_closed_loop.py",
    "src/rlharness/experiments/kappa_ensemble_fqe.py",
    "src/rlharness/experiments/kappa_mujoco_data.py",
    "src/rlharness/experiments/kappa_paired_evaluation.py",
    "src/rlharness/algorithms/best_of_kappa/sampling.py",
)


def validate(result):
    if sorted(r["seed"] for r in result["rows"]) != SEEDS or result["episodes"] != 100:
        raise ValueError("confirmation seeds changed, missing or duplicated")
    if result["gamma"] != 0.99 or result["cap"] is not None:
        raise ValueError("confirmation gamma/cap changed")
    for row in result["rows"]:
        if (not 0 < row["length"] <= 1000 or row["externally_capped"]
                or not (row["terminated"] or row["truncated"])
                or not np.isfinite([row["return"], row["discounted_return"]]).all()):
            raise ValueError("incomplete or invalid confirmation episode")
    if sum(r["length"] for r in result["rows"]) != result["steps"]:
        raise ValueError("confirmation step ledger mismatch")
    if not np.isclose(result["return_mean"], np.mean([r["return"] for r in result["rows"]])):
        raise ValueError("confirmation summary mismatch")


def checkpoint(name):
    return ENSEMBLE_ROOT / name / ("qualified_ensemble.pt" if name == "mean" else "best_ensemble.pt")


def preregister():
    verify_exploration()
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "preregistered.json"
    if path.exists():
        p = json.loads(path.read_text())
        for name, sha in p["input_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"confirmation input changed: {name}")
        for name, sha in p["source_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"confirmation source changed: {name}")
        return p
    old_path = ENSEMBLE_ROOT / "closed_loop_validation/results.json"
    old = json.loads(old_path.read_text())
    previous = old["comparisons"]["mean_minus_reference"]["metrics"]["return"]
    assert not old["direct_teacher_gate_passed"]
    inputs = [old_path, ENSEMBLE_ROOT / "closed_loop_validation/preregistered.json",
              ENSEMBLE_ROOT / "mean/qualification.json", ENSEMBLE_ROOT / "results.json",
              PARENT / "protocol.json", PARENT / "reference.pt", checkpoint("min"), checkpoint("mean")]
    p = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "independent_mean_teacher_confirmation100",
        "reason": "Reused 20-seed exploratory interval included zero; freeze policies before a single fresh block.",
        "exploratory_result": previous, "exploratory_gate_passed": False,
        "episode_seeds": SEEDS, "policies": list(POLICIES), "episodes_per_policy": 100,
        "gamma": 0.99, "kappa": 4, "max_episode_steps": 1000,
        "primary_contrast": "mean teacher minus original PPO, raw episodic return",
        "secondary_contrast": "mean teacher minus min teacher",
        "bootstrap_seed": 33017, "bootstrap_repeats": 10000,
        "confirmation_gate": "fresh-block primary paired bootstrap 95% lower bound > 0",
        "pooling": "never combine exploratory or historical episodes with the fresh 100-seed inference",
        "stopping": "exactly one 100-seed block; no retries, extra seeds or model/checkpoint/aggregation changes",
        "scope": "validation only; no fitting, normalization updates, policy selection or actor training",
        "max_new_environment_steps": 300000,
        "final_test_used": False, "final_test_seed_block_not_used": 1900000,
        "limitations": "one training seed; paired episode uncertainty, no independent training-pipeline claim",
        "input_sha256": {str(p): file_hash(p) for p in inputs},
        "source_sha256": {name: file_hash(name) for name in SOURCES},
    }
    save_json(path, p)
    for name in SOURCES:
        target = ROOT / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, target)
    return p


def evaluate(name):
    p = preregister()
    path = ROOT / f"{name}.json"
    scorer_hash = file_hash(PARENT / "reference.pt") if name == "reference" else file_hash(checkpoint(name))
    if path.exists():
        cached = json.loads(path.read_text())
        validate(cached)
        if cached["policy_sha256"] != scorer_hash or cached["policy"] != name:
            raise ValueError("confirmation cache policy mismatch")
        return
    protocol = json.loads((PARENT / "protocol.json").read_text())
    reference = load_reference(PARENT, protocol)
    scorer = None if name == "reference" else load_ensemble(checkpoint(name), PARENT)[0]
    if scorer is not None and scorer.rule != name:
        raise ValueError("confirmation scorer aggregation mismatch")

    def act(obs, generator):
        if scorer is None:
            return reference.sample(obs, 1, generator)[:, 0]
        candidates = reference.sample(obs, 4, generator)
        return best_of_kappa(candidates, scorer.min_q(obs, candidates), [4], generator)[0][:, 0]

    result = evaluate_policy(protocol["env_id"], act, episodes=100, seed_base=SEEDS[0], gamma=p["gamma"])
    result.update({"policy": name, "policy_sha256": scorer_hash, "split": "fresh_validation_confirmation",
                   "aggregation": name if name != "reference" else None})
    validate(result)
    save_json(path, result)
    print(name, "return", result["return_mean"], "steps", result["steps"], flush=True)


def report():
    p = preregister()
    models = {name: json.loads((ROOT / f"{name}.json").read_text()) for name in POLICIES}
    for model in models.values():
        validate(model)
    comparisons = {f"mean_minus_{name}": paired_comparison(
        models["mean"], models[name], seed=p["bootstrap_seed"], repeats=p["bootstrap_repeats"],
    ) for name in ("reference", "min")}
    primary = comparisons["mean_minus_reference"]["metrics"]["return"]
    summaries = {name: {
        "return_mean": r["return_mean"], "failure_rate": r["failure_rate"],
        "discounted_return_mean": float(np.mean([x["discounted_return"] for x in r["rows"]])),
        "length_mean": r["length_mean"], "steps": r["steps"],
    } for name, r in models.items()}
    result = {
        "kind": p["kind"], "status": "complete", "models": summaries, "comparisons": comparisons,
        "ranking_gate_passed": True, "fresh_confirmation_gate_passed": primary["paired_bootstrap_95ci"][0] > 0,
        "exploratory20_gate_passed": False, "exploratory_and_confirmation_not_pooled": True,
        "scientific_stage_passed": False, "formal_independent_runs": 0, "final_test_used": False,
        "ledger": {"new_policy_evaluation_steps": sum(r["steps"] for r in models.values()),
                   "new_training_steps": 0, "new_mc_steps": 0, "final_test_steps": 0},
        "preregistration_sha256": file_hash(ROOT / "preregistered.json"),
        "episode_artifact_sha256": {name: file_hash(ROOT / f"{name}.json") for name in models},
        "limitations": p["limitations"],
    }
    save_json(ROOT / "results.json", result)
    print(json.dumps({"models": summaries, "primary": primary,
                      "confirmation_gate_passed": result["fresh_confirmation_gate_passed"]}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["register", "evaluate", "report", "all"], required=True)
    parser.add_argument("--policy", choices=[*POLICIES, "all"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    preregister()
    if args.stage in ("evaluate", "all"):
        for name in (POLICIES if args.policy == "all" else (args.policy,)):
            evaluate(name)
    if args.stage in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
