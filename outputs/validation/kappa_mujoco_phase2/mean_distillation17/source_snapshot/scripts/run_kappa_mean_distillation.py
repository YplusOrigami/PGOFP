#!/usr/bin/env python3
"""One gated development pipeline: qualified mean scorer -> FM -> scalar students."""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from confirm_kappa_ensemble_teacher import ROOT as CONFIRMATION
from confirm_kappa_ensemble_teacher import preregister as verify_confirmation
from run_kappa_ensemble_fqe import PARENT
from run_kappa_ensemble_fqe import ROOT as ENSEMBLE

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import (
    distribution_validation,
    evaluate_generator,
    load_actor_scorer,
    load_generator,
    prepare_label_bank,
    prepare_transport_cache,
    train_fm,
    train_student,
)
from rlharness.experiments.kappa_mujoco_data import file_hash

ROOT = ENSEMBLE.parent / "mean_distillation17"
SOURCES = (
    "scripts/run_kappa_mean_distillation.py",
    "src/rlharness/experiments/kappa_mujoco_actor.py",
    "src/rlharness/experiments/kappa_reference_coordinates.py",
    "src/rlharness/experiments/kappa_student_loss.py",
    "src/rlharness/algorithms/best_of_kappa/policy.py",
    "src/rlharness/algorithms/best_of_kappa/coupling.py",
    "tests/unit/test_kappa_reference_coordinates.py",
)


def register():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "preregistered.json"
    if path.exists():
        p = json.loads(path.read_text())
        for name, sha in p["input_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"registered distillation input changed: {name}")
        for name, sha in p["source_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"registered distillation source changed: {name}")
        sealed = json.loads((ROOT / "sealed_inputs.json").read_text())
        for name, sha in sealed.items():
            if file_hash(ROOT / name) != sha:
                raise ValueError(f"fixed distillation input changed: {name}")
        return p
    verify_confirmation()
    confirmation = json.loads((CONFIRMATION / "results.json").read_text())
    if not confirmation["fresh_confirmation_gate_passed"]:
        raise ValueError("independent direct-teacher confirmation required before FM")
    qualified = ENSEMBLE / "mean/qualified_ensemble.pt"
    protocol = json.loads((PARENT / "protocol.json").read_text())
    protocol.update({
        "kind": "mean_scorer_residual_distillation_development", "actor_coordinates": "ppo_residual",
        "scorer_backend": "ensemble", "scorer_checkpoint": str(qualified.resolve()),
        "scorer_checkpoint_sha256": file_hash(qualified), "scorer_aggregation": "mean",
        "scorer_data_root": str(PARENT.resolve()),
        "policy_eval_episodes": 100, "policy_eval_seed_base": 2100000,
    })
    for name in ("data.npz", "data.pt", "reference.pt", "reference_manifest.json", "calibration.json"):
        shutil.copy2(PARENT / name, ROOT / name)
    save_json(ROOT / "protocol.json", protocol)
    inputs = [PARENT / name for name in ("data.npz", "data.pt", "reference.pt", "calibration.json")]
    inputs += [qualified, ENSEMBLE / "mean/qualification.json", CONFIRMATION / "results.json",
               CONFIRMATION / "mean.json", CONFIRMATION / "preregistered.json"]
    p = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": protocol["kind"], "development_seed": 17,
        "scope": "one FM fit; only after FM qualifies, matched endpoint/Sobolev students and time-JVP baseline",
        "coordinates": "frozen PPO residual, decoded to original actions for every distribution/return evaluation",
        "residual_limit": "atanh(.999); record clipping; no analytic Best-of-kappa law used",
        "kappa1_anchor": "known native Gaussian identity in residual coordinates",
        "fm": {"steps": 20000, "hidden": [128, 128, 128], "lr": 0.0003,
               "states": 512, "labels_per_state_kappa": 4096, "heun_steps": 32,
               "time_sampling": "endpoint_mixture", "raw_and_ema_selection": True},
        "students": {"methods": ["endpoint", "sobolev"], "matched_cache": True,
                     "noise_samples_per_state_kappa": 256, "warmup_kappa1": 5000,
                     "initial_steps": 20000, "initial_lr": 0.0003,
                     "refine_steps": 20000, "refine_lr": 0.0001,
                     "jacobian_weight": 0.05, "ramp_steps": 2000, "state_jacobian_group_average": True},
        "time_jvp_baseline_steps": 20000,
        "distribution_gate": "all 16 validation states x kappa[1,2,3,4,6,8], 8192 samples, action/score KS < .05",
        "return_gate": "mean validation return >= confirmed direct mean teacher minus .05*(calibration PPO-random)",
        "closed_loop_evaluation": "same 100 development validation seeds as frozen teacher; not independent confirmation of students",
        "checkpoint_selection": "fixed 8-state/1024-sample worst action/score KS, raw or EMA, every 5000 updates",
        "stopping": "FM gate failure stops student training; no threshold changes, final tests or independent pipeline claims",
        "latency": "include frozen PPO evaluation; student is one residual-generator evaluation plus frozen reference",
        "new_training_environment_steps": 0,
        "input_sha256": {str(name): file_hash(name) for name in inputs},
        "source_sha256": {name: file_hash(name) for name in SOURCES},
    }
    save_json(path, p)
    save_json(ROOT / "sealed_inputs.json", {
        name: file_hash(ROOT / name) for name in
        ("protocol.json", "data.npz", "data.pt", "reference.pt", "reference_manifest.json", "calibration.json")
    })
    for name in SOURCES:
        dest = ROOT / "source_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, dest)
    load_actor_scorer(ROOT)
    return p


def qualify_generator(folder, *, teacher=False):
    register()
    path = ROOT / folder / "best.pt"
    out = ROOT / folder / "qualification.json"
    if out.exists():
        saved = json.loads(out.read_text())
        if saved["teacher_sha256" if teacher else "actor_sha256"] != file_hash(path):
            raise ValueError("qualified generator changed")
        return saved
    actor, _, _ = load_generator(path)
    distribution = distribution_validation(actor, ROOT, samples=8192, states=16)
    calibration = json.loads((ROOT / "calibration.json").read_text())
    margin = .05 * (calibration["reference"]["return_mean"] - calibration["random"]["return_mean"])
    direct = json.loads((CONFIRMATION / "mean.json").read_text())
    performance = None
    if distribution["passed"]:
        performance = evaluate_generator(ROOT, path, episodes=100, seed_base=2100000)
    passed = bool(distribution["passed"] and performance["return_mean"] >= direct["return_mean"] - margin)
    result = {"passed": passed, "distribution": distribution, "validation_return": performance,
              "return_tolerance": margin, "direct_teacher_return": direct["return_mean"],
              "teacher_sha256" if teacher else "actor_sha256": file_hash(path),
              "actor_coordinates": "ppo_residual", "validation_only": True}
    save_json(out, result)
    print(folder, "distribution", distribution["worst_error"], "qualified", passed, flush=True)
    return result


def require_fm():
    q = ROOT / "fm/qualification.json"
    if not q.exists() or not json.loads(q.read_text())["passed"]:
        raise ValueError("FM distribution and return gates must pass before students")


def student(kind):
    register()
    require_fm()
    label = "student_" + kind
    train_student(ROOT, sobolev=kind == "sobolev", out_name=label + "_initial")
    train_student(ROOT, sobolev=kind == "sobolev", out_name=label,
                  initial_checkpoint=ROOT / (label + "_initial/best.pt"), learning_rate=0.0001)
    qualify_generator(label)


def report():
    register()

    def read(name):
        path = ROOT / name
        return json.loads(path.read_text()) if path.exists() else None

    fm = read("fm/qualification.json")
    students = {name: read("student_" + name + "/qualification.json") for name in ("endpoint", "sobolev")}
    jvp = read("jvp/qualification.json")
    evaluations = [fm, *students.values(), jvp]
    result = {
        "status": "fm_not_qualified" if fm and not fm["passed"] else "development_in_progress",
        "fm_training": read("fm/summary.json"), "fm_qualification": fm, "students": students,
        "time_jvp_baseline": read("jvp/summary.json"),
        "time_jvp_qualification": jvp,
        "scientific_stage_passed": False, "formal_independent_runs": 0, "final_test_used": False,
        "ledger": {"new_collection_steps": 0, "offline_training_environment_steps": 0,
                   "policy_validation_steps": sum(q["validation_return"]["steps"] for q in evaluations
                                                  if q and q["validation_return"]),
                   "final_test_steps": 0},
        "preregistration_sha256": file_hash(ROOT / "preregistered.json"),
    }
    if fm and fm["passed"] and all(q and q["passed"] for q in students.values()):
        result["status"] = "single_pipeline_distillation_qualified"
    save_json(ROOT / "results.json", result)
    print("Distillation status:", result["status"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "fm", "qualify_fm", "cache", "student", "jvp", "report", "all"], required=True)
    parser.add_argument("--student", choices=["endpoint", "sobolev"], default="sobolev")
    args = parser.parse_args()
    torch.set_num_threads(1)
    register()
    if args.stage in ("prepare", "all"):
        prepare_label_bank(ROOT)
    if args.stage in ("fm", "all"):
        train_fm(ROOT)
    if args.stage in ("qualify_fm", "all"):
        q = qualify_generator("fm", teacher=True)
        if not q["passed"]:
            report()
            return
    if args.stage in ("cache", "all"):
        require_fm()
        prepare_transport_cache(ROOT)
    if args.stage in ("student", "all"):
        for name in (("endpoint", "sobolev") if args.stage == "all" else (args.student,)):
            student(name)
    if args.stage in ("jvp", "all"):
        require_fm()
        train_fm(ROOT, method="meanflow")
        qualify_generator("jvp")
    if args.stage in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
