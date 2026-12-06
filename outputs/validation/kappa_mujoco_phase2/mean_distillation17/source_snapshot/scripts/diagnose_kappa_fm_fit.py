#!/usr/bin/env python3
"""Check training-bank fit after the frozen FM gate, without selecting another model."""

from pathlib import Path

import numpy as np
import torch
from run_kappa_mean_distillation import ROOT, register

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import empirical_ks, load_generator
from rlharness.experiments.kappa_mujoco_data import file_hash


@torch.no_grad()
def main():
    register()
    torch.set_num_threads(1)
    actor, norm, state = load_generator(ROOT / "fm/best.pt")
    bank = torch.load(ROOT / "label_bank.pt", map_location="cpu", weights_only=False)
    chosen = np.random.default_rng(44017).choice(len(bank["indices"]), 64, replace=False)
    rows = []
    for i, pos in enumerate(chosen):
        noise = torch.randn(1024, 1, generator=torch.Generator().manual_seed(45017 + i))
        obs = norm.normalize(bank["obs_raw"][pos:pos + 1]).expand(len(noise), -1)
        for j, kappa in enumerate(bank["train_kappas"]):
            generated = actor.sample(obs, kappa, noise=noise).numpy()
            target = bank["targets"][int(pos) * len(bank["train_kappas"]) + j].numpy()
            rows.append({"training_bank_position": int(pos), "dataset_index": int(bank["indices"][pos]),
                         "kappa": kappa, "pseudo_action_ks": empirical_ks(generated, target)})
    summaries = {}
    for kappa in bank["train_kappas"]:
        values = [row["pseudo_action_ks"] for row in rows if row["kappa"] == kappa]
        summaries[str(kappa)] = {"median": float(np.median(values)), "p95": float(np.quantile(values, .95)),
                                 "worst": max(values)}
    result = {
        "posthoc_diagnostic_only": True, "model_selection_unchanged": True,
        "checkpoint_sha256": file_hash(ROOT / "fm/best.pt"), "selected_step": state["step"],
        "selected_variant": state["variant"], "rows": rows, "by_kappa": summaries,
        "coordinates": "bounded PPO residual; empirical training-bank labels, not an acceptance gate",
        "label_bank_boundary_clip_fraction": float((bank["targets"].abs() > .999).float().mean()),
        "new_environment_steps": 0, "source_sha256": file_hash(Path(__file__)),
    }
    save_json(ROOT / "training_fit_diagnostic.json", result)
    print(summaries)


if __name__ == "__main__":
    main()
