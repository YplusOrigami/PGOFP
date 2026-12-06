#!/usr/bin/env python3
"""Describe action contrasts without changing the registered checkpoint or scorer."""

from pathlib import Path

import torch
from run_kappa_ensemble_fqe import PARENT, ROOT, register

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_ensemble_fqe import EnsembleScorer, load_ensemble
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_mujoco_fqe import get_probe, score_fqe_probe


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    register()
    probe, _ = get_probe(PARENT)
    obs, actions = torch.from_numpy(probe["obs"]), torch.from_numpy(probe["actions"])
    mc = torch.from_numpy(probe["returns"].mean(-1)).double()
    rows = {}
    for arm in ("min", "mean"):
        for checkpoint in ("best", "last"):
            scorer, norm, state = load_ensemble(ROOT / arm / f"{checkpoint}_ensemble.pt", PARENT)
            first, second = scorer.base(obs, actions)
            for rule in (("min", "mean") if checkpoint == "best" else (arm,)):
                adapted = EnsembleScorer(scorer.base, rule)
                prediction = adapted.min_q(obs, actions).double()
                metrics = score_fqe_probe(adapted, norm, probe)
                for i, row in enumerate(metrics["rows"]):
                    row["critic_disagreement"] = float((first[i] - second[i]).abs().mean())
                centered = ((prediction - prediction.mean(-1, keepdim=True))
                            - (mc - mc.mean(-1, keepdim=True)))
                entry = {
                    "trained_aggregation": arm, "scored_aggregation": rule,
                    "checkpoint": checkpoint, "step": state["step"],
                    "accuracy": metrics["reliable_pair_accuracy"], "value_rmse": metrics["value_rmse"],
                    "action_centered_rmse": float(centered.square().mean().sqrt()),
                    "max_selected_action_mc_regret": max(x["selected_action_mc_regret"] for x in metrics["rows"]),
                    "per_state": metrics["rows"],
                }
                rows[f"{arm}_{checkpoint}_score_{rule}"] = entry
                print(arm, checkpoint, rule, "step", state["step"], "rank", entry["accuracy"],
                      "centered RMSE", entry["action_centered_rmse"], flush=True)
    save_json(ROOT / "action_difference_diagnostics.json", {
        "posthoc_diagnostic_only": True, "no_checkpoint_or_gate_changes": True,
        "new_environment_steps": 0, "analysis_source_sha256": file_hash(Path(__file__)), "runs": rows,
    })


if __name__ == "__main__":
    main()
