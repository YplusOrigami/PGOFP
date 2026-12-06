#!/usr/bin/env python3
"""Compare the identical learned field at different Heun resolutions."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_fm_improvements import load_feature_flow
from rlharness.experiments.kappa_mujoco_actor import empirical_ks
from rlharness.experiments.kappa_mujoco_data import file_hash, load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", default="step05_soft_rank")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path("outputs/validation/kappa_mujoco_phase2")
    folder = root / "fm_improvements17" / args.step
    qualification = json.loads((folder / "qualification.json").read_text())
    cases = sorted(qualification["distribution"]["rows"], key=lambda row: row["worst_error"], reverse=True)[:3]
    actor, norm, _ = load_feature_flow(folder / "best.pt")
    arrays, _, _ = load_dataset(root / "mean_distillation17/data.npz")
    rows = []
    noise = torch.randn(2048, 1, generator=torch.Generator().manual_seed(34017))
    for case in cases:
        obs = norm.normalize(torch.as_tensor(arrays["obs"][case["index"]:case["index"] + 1])).expand(len(noise), -1)
        outputs = {}
        for steps in (32, 128, 512):
            actor.flow.ode_steps = steps
            outputs[steps] = actor.sample(obs, case["kappa"], noise=noise)
        for steps in (128, 512):
            rows.append({"index": case["index"], "kappa": case["kappa"], "steps": steps,
                         "ks_against_32": empirical_ks(outputs[32][:, 0].numpy(), outputs[steps][:, 0].numpy()),
                         "max_pseudo_action_difference": float((outputs[32] - outputs[steps]).abs().max())})
    result = {"motivation": "isolate solver discretization from conditional field fitting at the three worst development cases",
              "diagnostic_only": True, "checkpoint_sha256": file_hash(folder / "best.pt"),
              "source_sha256": file_hash(Path(__file__)), "rows": rows, "new_environment_steps": 0}
    save_json(folder.parent / "solver_convergence_diagnostic.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
