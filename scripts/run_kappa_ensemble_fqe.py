#!/usr/bin/env python3
"""Fixed-data matched experiment on the ensemble reduction used by FQE and scoring."""

import argparse
import copy
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_ensemble_fqe import fit_ensemble, load_ensemble
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_mujoco_fqe import get_probe, load_fqe, score_fqe_probe

BASE = Path("outputs/validation/kappa_mujoco_phase2")
PARENT = BASE / "pilot17"
ROOT = BASE / "ensemble_fqe17"
SOURCES = (
    "src/rlharness/experiments/kappa_ensemble_fqe.py", "scripts/run_kappa_ensemble_fqe.py",
    "tests/unit/test_kappa_ensemble_fqe.py", "tests/unit/test_kappa_fqe_clipping.py",
    "src/rlharness/experiments/kappa_mujoco_fqe.py", "src/rlharness/experiments/kappa_residual_q.py",
    "src/rlharness/algorithms/best_of_kappa/learner.py",
)


@torch.no_grad()
def diagnose():
    probe, _ = get_probe(PARENT)
    obs, actions = torch.as_tensor(probe["obs"]), torch.as_tensor(probe["actions"])
    reports = {}

    class FixedHeads:
        def __init__(self, first, second):
            self.first, self.second = first, second

        def __call__(self, *_):
            return self.first, self.second

    for name, parent in [("baseline", PARENT), ("failure", BASE / "failure_coverage17/failure")]:
        critic, norm, _ = load_fqe(parent / "fqe_residual_ln/best.pt", parent)
        q1, q2 = critic(obs, actions)
        network64 = copy.deepcopy(critic.network).double()
        a64, b64 = network64(norm.normalize(obs).double(), critic.action_features(obs, actions).double())
        scores = {}
        for label, a, b in [("min", q1, q2), ("head1", q1, q1), ("head2", q2, q2),
                            ("mean", (q1 + q2) / 2, (q1 + q2) / 2), ("min_network64", a64, b64)]:
            report = score_fqe_probe(FixedHeads(a, b), norm, probe)
            scores[label] = {key: report[key] for key in ("reliable_pair_accuracy", "value_rmse")}
        reports[name] = {
            "scoring_diagnostics_only": scores,
            "states_with_min_head_switches": sum(int(len(torch.unique((q1[i] < q2[i]).int())) > 1)
                                                 for i in range(len(obs))),
            "max_abs_score32_minus_network64": float((torch.minimum(q1, q2).double()
                                                       - torch.minimum(a64, b64)).abs().max()),
        }
    return {"models": reports, "new_environment_steps": 0,
            "precision_scope": "double critic network on fixed float32 features, not full PPO/input precision",
            "interpretation": "development hypothesis only; no gate or checkpoint change from these diagnostics"}


def register():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "preregistered.json"
    if path.exists():
        registration = json.loads(path.read_text())
        for name, sha in registration["input_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"registered ensemble input changed: {name}")
        for name, sha in registration["source_sha256"].items():
            if file_hash(name) != sha:
                raise ValueError(f"registered ensemble source changed: {name}")
        return registration
    save_json(ROOT / "initial_diagnostics.json", diagnose())
    inputs = [PARENT / name for name in (
        "protocol.json", "reference.pt", "data.npz", "data.pt", "mc_probe.npz", "mc_probe.json",
        "fqe_residual_ln/best.pt", "fqe_residual_ln/last.pt", "fqe_residual_ln/qualification.json",
    )]
    # These historical artifacts support only the pre-training diagnostic, not training labels.
    failure = BASE / "failure_coverage17/failure"
    inputs.extend(failure / name for name in ("protocol.json", "reference.pt", "data.npz", "data.pt",
                                             "fqe_residual_ln/best.pt"))
    inputs.append(ROOT / "initial_diagnostics.json")
    registration = {
        "registered_at_utc": datetime.now(timezone.utc).isoformat(),
        "kind": "ensemble_reduction_development_experiment", "seed": 17,
        "arms": ["min", "mean"], "steps_per_arm": 50000, "learning_rate": 0.0001,
        "data_root": str(PARENT.resolve()), "data": "original 50343 transitions, no coverage additions",
        "single_changed_configuration": "min versus mean, used consistently in continuation targets and scoring",
        "fixed": "PPO, D-train normalization, residual inputs, LayerNorm, hidden widths, optimizer, batches and seeds",
        "selection": "minimum fixed validation online-critic Bellman residual under each registered operator",
        "checkpoint_checks_every": 5000, "rank_gate": 0.7, "coverage_gate": 0.1,
        "validation": "original frozen MC cache; no resampling or sealed test evaluation",
        "control_requirement": "min arm must reproduce historical min critic, target, RNG and best checkpoint exactly",
        "scope": "two 50k fits, no aggregation/step/LR scan and no closed-loop evaluation in this round",
        "checkpoint_safety": "explicit best_ensemble/qualified_ensemble filenames and aggregation-aware loader",
        "new_environment_steps": 0, "formal_actor_training": False,
        "limitation": "one development training seed and repeatedly used validation probes",
        "input_sha256": {str(p): file_hash(p) for p in inputs},
        "source_sha256": {name: file_hash(name) for name in SOURCES},
    }
    save_json(path, registration)
    for name in SOURCES:
        dest = ROOT / "source_snapshot" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(name, dest)
    return registration


@torch.no_grad()
def qualify(rule):
    p = register()
    folder = ROOT / rule
    scorer, norm, state = load_ensemble(folder / "best_ensemble.pt", PARENT)
    if state["aggregation"] != rule:
        raise ValueError("checkpoint reduction does not match arm")
    probe, _ = get_probe(PARENT)
    result = score_fqe_probe(scorer, norm, probe)
    first, second = scorer.base(torch.as_tensor(probe["obs"]), torch.as_tensor(probe["actions"]))
    for i, row in enumerate(result["rows"]):
        row["critic_disagreement"] = float((first[i] - second[i]).abs().mean())
    passed = (result["reliable_pair_accuracy"] is not None
              and result["reliable_pair_accuracy"] >= p["rank_gate"]
              and result["reliable_pair_coverage"] >= p["coverage_gate"])
    result.update({"passed": bool(passed), "aggregation": rule, "best_step": state["step"],
                   "rank_gate": p["rank_gate"], "coverage_gate": p["coverage_gate"],
                   "critic_checkpoint_sha256": file_hash(folder / "best_ensemble.pt"),
                   "mc_environment_steps": 0, "mc_reused": True,
                   "requires_aggregation_aware_loader": True})
    save_json(folder / "qualification.json", result)
    qualified = folder / "qualified_ensemble.pt"
    if passed:
        torch.save({**state, "qualification": result}, qualified)
    else:
        qualified.unlink(missing_ok=True)
    print(rule, "ranking", result["reliable_pair_accuracy"], "passed", passed, flush=True)


def report():
    register()
    control = torch.load(ROOT / "min/last_ensemble.pt", map_location="cpu", weights_only=False)
    previous = torch.load(PARENT / "fqe_residual_ln/last.pt", map_location="cpu", weights_only=False)
    for group in ("critic", "target"):
        assert all(torch.equal(value, control[group][key]) for key, value in previous[group].items())
    assert torch.equal(previous["batch_rng"], control["batch_rng"])
    assert torch.equal(previous["source_rng"], control["source_rng"])
    old_best = torch.load(PARENT / "fqe_residual_ln/best.pt", map_location="cpu", weights_only=False)
    new_best = torch.load(ROOT / "min/best_ensemble.pt", map_location="cpu", weights_only=False)
    assert old_best["step"] == new_best["step"]
    assert all(torch.equal(value, new_best["critic"][key]) for key, value in old_best["critic"].items())
    runs = {rule: {"training": json.loads((ROOT / rule / "summary.json").read_text()),
                   "qualification": json.loads((ROOT / rule / "qualification.json").read_text())}
            for rule in ("min", "mean")}
    result = {"kind": "ensemble_reduction_development_experiment", "status": "complete",
              "runs": runs, "historical_min_control_exactly_reproduced": True,
              "formal_independent_runs": 0, "scientific_stage_passed": False, "final_test_used": False,
              "ledger": {"new_collection_steps": 0, "new_mc_steps": 0, "new_closed_loop_steps": 0,
                         "offline_gradient_environment_steps": 0, "final_test_steps": 0},
              "preregistration_sha256": file_hash(ROOT / "preregistered.json"),
              "limitation": "one development seed; no independent final-test or full pipeline claim"}
    save_json(ROOT / "results.json", result)
    print("Historical min control reproduced exactly; experiment complete.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare", "train", "qualify", "report", "all"], required=True)
    parser.add_argument("--arm", choices=["min", "mean", "both"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(1)
    p = register()
    for rule in (("min", "mean") if args.arm == "both" else (args.arm,)):
        if args.stage in ("train", "all"):
            fit_ensemble(PARENT, ROOT / rule, rule, steps=p["steps_per_arm"], learning_rate=p["learning_rate"])
        if args.stage in ("qualify", "all"):
            qualify(rule)
    if args.stage in ("qualify", "report", "all") and args.arm == "both":
        report()


if __name__ == "__main__":
    main()
