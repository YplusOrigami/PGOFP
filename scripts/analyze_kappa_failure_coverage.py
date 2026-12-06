#!/usr/bin/env python3
"""Post-hoc diagnostic decomposition; never changes the preregistered ranking gate."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from run_kappa_failure_coverage import BASE, TRIAL, register, verify_arm_inputs
from scipy.stats import t as student_t

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_mujoco_fqe import get_probe, load_fqe, score_fqe_probe
from rlharness.experiments.kappa_residual_q import critic_condition


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    root, parent = BASE / "failure_coverage17", BASE / "pilot17"
    register(parent, root)
    probe, _ = get_probe(parent)
    returns = probe["returns"]
    n = returns.shape[-1]
    critical = student_t.ppf(0.975, n - 1)
    # Exploratory effect-size bins; the original CI-based qualification remains untouched.
    edges = np.array([0, 1e-4, 1e-3, 1e-2, 0.1, 1, float("inf")])
    reports = {}
    for name, folder in [("baseline", parent), ("uniform", root / "uniform"), ("failure", root / "failure")]:
        if name != "baseline":
            verify_arm_inputs(folder)
        critic, norm, _ = load_fqe(folder / TRIAL / "best.pt", folder)
        obs = torch.as_tensor(probe["obs"], dtype=torch.float32)
        actions = torch.as_tensor(probe["actions"], dtype=torch.float32)
        scores = critic.min_q(critic_condition(critic, norm, obs), actions).numpy()
        qualification = json.loads((folder / TRIAL / "qualification.json").read_text())
        diagnostic = score_fqe_probe(critic, norm, probe)
        assert diagnostic["reliable_pair_accuracy"] == qualification["reliable_pair_accuracy"]
        bins = [{"lower_inclusive": float(lo), "upper_exclusive": float(hi) if np.isfinite(hi) else None,
                 "reliable_pairs": 0, "correct_pairs": 0}
                for lo, hi in pairwise(edges)]
        for i in range(len(returns)):
            for a in range(returns.shape[1]):
                for b in range(a):
                    difference = returns[i, a] - returns[i, b]
                    gap = float(difference.mean())
                    se = float(difference.std(ddof=1) / np.sqrt(n))
                    if abs(gap) <= critical * se:
                        continue
                    bucket = bins[min(np.searchsorted(edges, abs(gap), side="right") - 1, len(bins) - 1)]
                    bucket["reliable_pairs"] += 1
                    bucket["correct_pairs"] += int(np.sign(scores[i, a] - scores[i, b]) == np.sign(gap))
        assert sum(b["reliable_pairs"] for b in bins) == qualification["reliable_pairs"]
        assert sum(b["correct_pairs"] for b in bins) == sum(r["correct_pairs"] for r in qualification["rows"])
        groups = {}
        for group, rows in [("preterminal_probes", qualification["rows"][:8]),
                            ("uniform_probes", qualification["rows"][8:])]:
            pairs = sum(row["reliable_pairs"] for row in rows)
            correct = sum(row["correct_pairs"] for row in rows)
            groups[group] = {
                "pairs": pairs, "correct": correct, "accuracy": correct / pairs,
                "mean_selected_action_mc_regret": float(np.mean([r["selected_action_mc_regret"] for r in rows])),
            }
        reports[name] = {
            "accuracy": qualification["reliable_pair_accuracy"],
            "max_selected_action_mc_regret": max(r["selected_action_mc_regret"] for r in qualification["rows"]),
            "groups": groups, "effect_size_bins_posthoc": bins, "per_state": qualification["rows"],
            "checkpoint_sha256": file_hash(folder / TRIAL / "best.pt"),
        }
    save_json(root / "diagnostics.json", {
        "purpose": "descriptive error decomposition, not an alternative gate or checkpoint selection",
        "gates_and_checkpoints_unchanged": True, "new_environment_steps": 0,
        "limitations": "one development seed; original 16 validation probes reused",
        "analysis_source_sha256": file_hash(Path(__file__)), "models": reports,
    })
    print(json.dumps({name: {key: value for key, value in report.items()
                            if key in ["accuracy", "max_selected_action_mc_regret", "groups", "effect_size_bins_posthoc"]}
                      for name, report in reports.items()}, indent=2))


if __name__ == "__main__":
    main()
