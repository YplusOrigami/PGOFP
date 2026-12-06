#!/usr/bin/env python3
"""Compare empirical label accuracy and conditional minibatch pairing noise."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from rlharness.algorithms.best_of_kappa import ConditionalFlow
from rlharness.algorithms.best_of_kappa.coupling import ScalarGaussianQuantileBank
from rlharness.experiments.kappa_contextual import TRAIN_STATES, TRAIN_KAPPAS, metrics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bank", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    source = torch.load(args.bank, map_location="cpu", weights_only=False)
    bank = ScalarGaussianQuantileBank(source["targets"])
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor = ConditionalFlow(
        1, 1, hidden=state["hidden"], method="flow_matching", **{**state["recipe"], "ode_steps": 64}
    )
    actor.load_state_dict(state["actor"])
    g = torch.Generator().manual_seed(320011)
    noise = torch.randn(16384, 1, generator=g)
    cases = []
    for s in [-0.25, 0, 0.25]:
        for k in [8, 16]:
            index = TRAIN_STATES.index(s) * len(TRAIN_KAPPAS) + TRAIN_KAPPAS.index(k)
            target = bank.couple(noise, torch.full((len(noise),), index, dtype=torch.long))
            generated = actor.sample(torch.full_like(noise, s), k, noise=noise)
            cases.append(
                {
                    "state": s,
                    "kappa": k,
                    "empirical_labels": metrics(2 * bank.targets[index].numpy(), s, k),
                    "global_coupled_samples": metrics(2 * target.numpy(), s, k),
                    "warm_teacher": metrics(2 * generated.numpy(), s, k),
                }
            )
    # Fixed source quantiles: variability here is coupling noise, not policy noise.
    index = TRAIN_STATES.index(0) * len(TRAIN_KAPPAS) + TRAIN_KAPPAS.index(16)
    quantiles = torch.tensor([0.25, 0.49, 0.5, 0.51, 0.75])
    z = torch.special.ndtri(quantiles)
    fixed = bank.couple(z[:, None], torch.full((len(z),), index, dtype=torch.long))[:, 0]
    dispersion = []
    for n in [256, 1024, 4096]:
        values = []
        for _ in range(256):
            source_noise = torch.randn(n, generator=g).sort().values
            targets = (
                bank.targets[index, torch.randint(bank.targets.shape[1], (n,), generator=g)].sort().values
            )
            values.append(np.interp(z.numpy(), source_noise.numpy(), targets.numpy()))
        values = np.array(values)
        dispersion.append(
            {
                "batch_size": n,
                "conditional_target_std": values.std(axis=0).tolist(),
                "rmse_to_global_coupling": np.sqrt(np.mean((values - fixed.numpy()) ** 2, axis=0)).tolist(),
            }
        )
    result = {
        "seed": 320011,
        "physical_scale": 2,
        "cases": cases,
        "source_quantiles": quantiles.tolist(),
        "global_targets_normalized": fixed.tolist(),
        "minibatch_variability": dispersion,
        "interpretation": "Pairing noise is a hypothesis about finite-model fitting, not a proof of FM marginal bias.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print("diagnostic written:", args.output)


if __name__ == "__main__":
    main()
