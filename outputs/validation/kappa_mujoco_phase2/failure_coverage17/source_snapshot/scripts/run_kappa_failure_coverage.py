#!/usr/bin/env python3
"""Bounded matched-data FQE experiment: failure starts versus uniform training starts."""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_failure_coverage import (
    collect_branches,
    inherit_probe,
    start_pool,
    write_augmented_dataset,
)
from rlharness.experiments.kappa_mujoco_data import file_hash, load_dataset
from rlharness.experiments.kappa_mujoco_fqe import fit_fqe, load_reference, qualify_fqe

BASE = Path("outputs/validation/kappa_mujoco_phase2")
ARMS = ("uniform", "failure")
TRIAL = "fqe_residual_ln"
SOURCES = (
    "src/rlharness/experiments/kappa_failure_coverage.py",
    "scripts/run_kappa_failure_coverage.py",
    "src/rlharness/experiments/kappa_mujoco_data.py",
    "src/rlharness/experiments/kappa_mujoco_fqe.py",
    "src/rlharness/experiments/kappa_residual_q.py",
    "tests/integration/test_kappa_failure_coverage.py",
)
PARENT_INPUTS = (
    "protocol.json", "reference.pt", "reference_manifest.json", "data.npz", "data.pt",
    "mc_probe.npz", "mc_probe.json", f"{TRIAL}/best.pt", f"{TRIAL}/qualification.json",
)
SEALED_INPUTS = (
    "protocol.json", "reference.pt", "reference_manifest.json", "data.npz", "data.pt",
    "mc_probe.npz", "mc_probe.json", "branch_provenance.npz", "data_report.json",
)


def verify_arm_inputs(folder):
    sealed = json.loads((folder / "sealed_inputs.json").read_text())
    for name, expected in sealed.items():
        if file_hash(folder / name) != expected:
            raise ValueError(f"fixed arm input changed: {folder.name}/{name}")


def register(parent, root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "preregistered.json"
    if path.exists():
        registration = json.loads(path.read_text())
        if registration["parent"] != str(parent.resolve()):
            raise ValueError("coverage parent changed")
        for name, expected in registration["parent_sha256"].items():
            if file_hash(parent / name) != expected:
                raise ValueError(f"coverage parent changed: {name}")
        for name, expected in registration["source_sha256"].items():
            if file_hash(name) != expected:
                raise ValueError(f"registered coverage source changed: {name}")
        return registration
    arrays, data, _ = load_dataset(parent / "data.npz")
    pool = start_pool(arrays, data["splits"]["train"], "failure", 32)
    registration = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "parent": str(parent.resolve()), "kind": "matched_failure_coverage_development",
        "arms": list(ARMS), "additional_transitions_per_arm": 10000,
        "branch_horizon": 64, "failure_window": 32,
        "failure_source_states": len(pool),
        "failure_source_parent_trajectories": len(np.unique(arrays["trajectory_id"][pool])),
        "start_seed": 27017, "action_seed": 28017,
        "training_seed": 17, "fqe_steps_per_arm": 50000,
        "learning_rate": 0.0001, "action_features": "ppo_residual", "layer_norm": True,
        "critic_observation_clip": "dataset",
        "normalization": "freeze original training-only mean, std and clip; PPO normalization unchanged",
        "single_intervention": "distribution of training-only simulator branch starts",
        "matched_control": "same number of extra transitions from uniformly sampled training states",
        "policy": "unchanged frozen PPO for every collected action and FQE continuation",
        "validation": "unchanged original validation trajectories and MC cache; no new diagnostic rollouts",
        "checkpoint_selection": "original validation online-critic Bellman residual every 5000 updates",
        "gates": {"reliable_pair_accuracy": 0.7, "reliable_pair_coverage": 0.1},
        "scope": "one two-arm development experiment, no tuning of mixture/window/learning rate",
        "if_failed": "report failed gate without scientific actor training or test evaluation",
        "limitation": "branches share training failure parents; not independent new policy training seeds",
        "parent_sha256": {name: file_hash(parent / name) for name in PARENT_INPUTS},
        "source_sha256": {name: file_hash(name) for name in SOURCES},
    }
    save_json(path, registration)
    for name in SOURCES:
        destination = root / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, destination)
    return registration


def prepare_arm(parent, root, arm, registration):
    folder = root / arm
    existing = folder / "data_report.json"
    if existing.exists():
        verify_arm_inputs(folder)
        report = json.loads(existing.read_text())
        if report["dataset_sha256"] != file_hash(folder / "data.npz") or report[
            "dataset_sidecar_sha256"
        ] != file_hash(folder / "data.pt"):
            raise ValueError("augmented dataset changed")
        return report
    arrays, data, _ = load_dataset(parent / "data.npz")
    protocol = json.loads((parent / "protocol.json").read_text())
    reference = load_reference(parent, protocol)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("reference.pt", "reference_manifest.json"):
        shutil.copy2(parent / name, folder / name)
    protocol.update({
        "kind": "mujoco_phase2_coverage_development", "coverage_arm": arm,
        "data_steps": len(arrays["obs"]) + registration["additional_transitions_per_arm"],
        "fqe_lr": registration["learning_rate"], "fqe_steps": registration["fqe_steps_per_arm"],
        "normalization": registration["normalization"],
        "coverage_preregistration_sha256": file_hash(root / "preregistered.json"),
    })
    save_json(folder / "protocol.json", protocol)
    branches, collection = collect_branches(
        protocol["env_id"], arrays, data["splits"]["train"], reference,
        mode=arm, steps=registration["additional_transitions_per_arm"],
        horizon=registration["branch_horizon"], window=registration["failure_window"],
        start_seed=registration["start_seed"], action_seed=registration["action_seed"],
    )
    report = write_augmented_dataset(parent, folder, branches, collection)
    inherit_probe(parent, folder)
    save_json(folder / "sealed_inputs.json", {name: file_hash(folder / name) for name in SEALED_INPUTS})
    print(arm, "collected", report["new_collection_steps"], "new transitions; true terminals",
          collection["true_terminal_transitions"], "branches", collection["branches"], flush=True)
    return report


def report_experiment(parent, root, registration):
    reports = {}
    for arm in ARMS:
        folder = root / arm
        collection_path = folder / "data_report.json"
        if not collection_path.exists():
            continue
        verify_arm_inputs(folder)
        collection = json.loads(collection_path.read_text())
        arrays, data, norm = load_dataset(folder / "data.npz")
        base_arrays, base_data, base_norm = load_dataset(parent / "data.npz")
        n = len(base_arrays["obs"])
        for key in base_arrays:
            value = arrays[key]
            if value.ndim and len(value) == len(arrays["obs"]):
                value = value[:n]
            assert np.array_equal(value, base_arrays[key]), key
        for split in ("validation", "test"):
            assert np.array_equal(data["splits"][split], base_data["splits"][split])
        assert torch.equal(norm.mean, base_norm.mean) and torch.equal(norm.std, base_norm.std)
        assert norm.clip == base_norm.clip == 10
        assert file_hash(folder / "mc_probe.npz") == registration["parent_sha256"]["mc_probe.npz"]
        assert file_hash(folder / "reference.pt") == registration["parent_sha256"]["reference.pt"]
        with np.load(folder / "branch_provenance.npz", allow_pickle=False) as provenance:
            assert np.isin(provenance["parent_transition_index"], base_data["splits"]["train"]).all()
        q = folder / TRIAL / "qualification.json"
        summary = folder / TRIAL / "summary.json"
        qualification = json.loads(q.read_text()) if q.exists() else None
        training = json.loads(summary.read_text()) if summary.exists() else None
        if qualification:
            assert qualification["critic_checkpoint_sha256"] == file_hash(folder / TRIAL / "best.pt")
            assert qualification["ranking_gate"] == registration["gates"]["reliable_pair_accuracy"]
            assert qualification["coverage_gate"] == registration["gates"]["reliable_pair_coverage"]
        reports[arm] = {"data": collection, "training": training, "qualification": qualification}
    prior = json.loads((parent / TRIAL / "qualification.json").read_text())
    accuracy = {
        arm: r["qualification"]["reliable_pair_accuracy"]
        for arm, r in reports.items() if r["qualification"]
    }
    result = {
        "kind": registration["kind"], "arms": reports,
        "baseline_no_extra_data": prior,
        "failure_minus_uniform_accuracy_percentage_points": (
            100 * (accuracy["failure"] - accuracy["uniform"])
            if len(accuracy) == 2 else None
        ),
        "status": "complete" if len(accuracy) == 2 else "in_progress",
        "scientific_stage_passed": False, "formal_independent_runs": 0,
        "final_test_used": False,
        "validation_and_test_prefix_and_splits_unchanged": True,
        "frozen_base_train_normalization_unchanged": True,
        "ledger": {
            "base_collection_steps_reused_once": len(load_dataset(parent / "data.npz")[0]["obs"]),
            "new_collection_steps": sum(r["data"]["new_collection_steps"] for r in reports.values()),
            "new_mc_validation_steps": 0, "new_closed_loop_evaluation_steps": 0,
            "offline_gradient_environment_steps": 0, "final_test_steps": 0,
        },
        "preregistration_sha256": file_hash(root / "preregistered.json"),
        "limitation": "one development seed, shared training parents and reused validation; no final-test claim",
    }
    save_json(root / "results.json", result)
    print("Coverage experiment:", result["status"], "accuracies:", accuracy, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, default=BASE / "pilot17")
    parser.add_argument("--root", type=Path, default=BASE / "failure_coverage17")
    parser.add_argument("--stage", choices=["prepare", "train", "qualify", "report", "all"], required=True)
    parser.add_argument("--arm", choices=[*ARMS, "both"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(1)
    registration = register(args.parent, args.root)
    arms = ARMS if args.arm == "both" else (args.arm,)
    for arm in arms:
        if args.stage in ("prepare", "all"):
            prepare_arm(args.parent, args.root, arm, registration)
        if args.stage in ("train", "all"):
            verify_arm_inputs(args.root / arm)
            fit_fqe(args.root / arm, registration["fqe_steps_per_arm"], trial=TRIAL,
                    learning_rate=registration["learning_rate"], action_features="ppo_residual", layer_norm=True)
        if args.stage in ("qualify", "all"):
            qualify_fqe(args.root / arm, trial=TRIAL)
    report_experiment(args.parent, args.root, registration)


if __name__ == "__main__":
    main()
