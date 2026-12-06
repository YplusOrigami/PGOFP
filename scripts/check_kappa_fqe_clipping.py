#!/usr/bin/env python3
"""Compare the preregistered critic clipping ablation using frozen validation probes."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_data import file_hash, load_dataset
from rlharness.experiments.kappa_mujoco_fqe import get_probe, load_fqe, score_fqe_probe


def clipping_statistics(obs, norm):
    standardized = (torch.as_tensor(obs) - norm.mean) / norm.std
    clipped = standardized.abs() > norm.clip
    return {
        "states": len(obs),
        "clipped_component_fraction": float(clipped.float().mean()),
        "states_with_any_clipped_component_fraction": float(clipped.any(-1).float().mean()),
        "max_absolute_standardized_component": float(standardized.abs().max()),
    }


def compare(root):
    folder = root / "observation_clip_ablation"
    registration = json.loads((folder / "preregistered.json").read_text())
    for relative, expected in registration["input_sha256"].items():
        if file_hash(root / relative) != expected:
            raise ValueError(f"Registered input changed: {relative}")
    for relative, expected in registration["source_sha256"].items():
        if file_hash(relative) != expected:
            raise ValueError(f"Registered source changed: {relative}")
    if file_hash(folder / "baseline_results.json") != registration["baseline_results_sha256"]:
        raise ValueError("Historical baseline results changed")
    arrays, data, norm = load_dataset(root / "data.npz")
    probe, _ = get_probe(root)
    assert set(map(int, probe["indices"])) <= set(map(int, data["splits"]["validation"]))
    runs = {}
    per_state = {}
    for trial in (registration["baseline"], registration["trial"]):
        critic, critic_norm, state = load_fqe(root / trial / "best.pt", root)
        qualified = json.loads((root / trial / "qualification.json").read_text())
        assert qualified["critic_checkpoint_sha256"] == file_hash(root / trial / "best.pt")
        scores = score_fqe_probe(critic, critic_norm, probe)
        assert scores["reliable_pair_accuracy"] == qualified["reliable_pair_accuracy"]
        assert torch.equal(critic_norm.mean, norm.mean) and torch.equal(critic_norm.std, norm.std)
        assert critic.reference.norm.clip == 10
        summary = json.loads((root / trial / "summary.json").read_text())
        assert summary["steps"] == registration["steps"]
        assert state["learning_rate"] == registration["learning_rate"]
        assert state["layer_norm"] and state["action_features"] == "ppo_residual"
        expected_clip = "dataset" if trial == registration["baseline"] else "none"
        assert state.get("observation_clip", "dataset") == expected_clip
        last, last_norm, _ = load_fqe(root / trial / "last.pt", root)
        last_scores = score_fqe_probe(last, last_norm, probe)
        runs[trial] = {
            "updates": summary["steps"], "best_step": state["step"],
            "observation_clip": expected_clip,
            "best_validation_bellman_mse": state["validation_bellman_mse"],
            "reliable_pairs": scores["reliable_pairs"],
            "reliable_pair_accuracy": scores["reliable_pair_accuracy"],
            "reliable_pair_coverage": scores["reliable_pair_coverage"],
            "value_rmse": scores["value_rmse"], "passed": qualified["passed"],
            "max_selected_action_mc_regret": max(r["selected_action_mc_regret"] for r in scores["rows"]),
            "last_step_diagnostic_only": {
                key: last_scores[key] for key in ("reliable_pair_accuracy", "value_rmse")
            },
            "best_checkpoint_sha256": file_hash(root / trial / "best.pt"),
        }
        per_state[trial] = {row["index"]: row for row in scores["rows"]}
    baseline, ablation = (runs[registration[key]] for key in ("baseline", "trial"))
    rows = []
    validation_ends = np.asarray(data["splits"]["validation"])
    validation_ends = validation_ends[arrays["terminated"][validation_ends].astype(bool)]
    for pos, index in enumerate(map(int, probe["indices"])):
        ends = validation_ends[
            (arrays["trajectory_id"][validation_ends] == arrays["trajectory_id"][index])
            & (validation_ends >= index)
        ]
        rows.append({
            "index": index, "probe_position": pos,
            "steps_before_actual_terminal": int(ends[0] - index) if len(ends) else None,
            "clipping": clipping_statistics(arrays["obs"][index:index + 1], norm),
            "baseline": per_state[registration["baseline"]][index],
            "unclipped": per_state[registration["trial"]][index],
        })
    report = {
        "registered_protocol_sha256": file_hash(folder / "preregistered.json"),
        "paired_development_comparison": True, "independent_training_seeds": 1,
        "input_hashes_unchanged": True, "ppo_normalization_unchanged": True,
        "normalization_statistics_train_only_and_unchanged": True,
        "runs": runs,
        "accuracy_delta_percentage_points": 100 * (
            ablation["reliable_pair_accuracy"] - baseline["reliable_pair_accuracy"]
        ),
        "clipping_with_original_threshold": {
            split: {
                field: clipping_statistics(arrays[field][data["splits"][split]], norm)
                for field in ("obs", "next_obs")
            }
            for split in ("train", "validation")
        },
        "probe_clipping_with_original_threshold": clipping_statistics(probe["obs"], norm),
        "per_state": rows,
        "additional_environment_steps": 0,
        "test_split_or_final_test_seeds_used": False,
        "checkpoint_selection_changed": False,
        "gate_changed": False,
        "limitation": "Single development seed and reused validation probes; no independent test claim.",
    }
    save_json(folder / "comparison.json", report)
    print(json.dumps({"runs": runs, "accuracy_delta_percentage_points": report[
        "accuracy_delta_percentage_points"]}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/validation/kappa_mujoco_phase2/pilot17"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    compare(args.root)


if __name__ == "__main__":
    main()
