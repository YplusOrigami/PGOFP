#!/usr/bin/env python3
"""Evaluate frozen PPO and completed 20k checkpoints with shared episode seeds."""

import csv
import json
import sys

import torch
from omegaconf import OmegaConf
from run_pilot import OUT, SEED

from rlharness.config.compose import validate_schema
from rlharness.training.runner import Runner
from rlharness.training.session import build_runner
from rlharness.utils.seed import derive_seed


def evaluate(task, policy):
    torch.set_num_threads(1)
    seeds = json.loads((OUT / "protocol.json").read_text())["eval_seeds"]
    dest = OUT / "holdout" / task / policy
    dest.mkdir(parents=True, exist_ok=True)
    if policy == "frozen_ppo":
        path = OUT / "runs" / f"{task}__standard_normal__s{SEED}" / "config_resolved.yaml"
        runner = build_runner(validate_schema(OmegaConf.load(path)), run_dir=dest).build()
    else:
        path = OUT / "runs" / f"{task}__{policy}__s{SEED}" / "checkpoints/final.pt"
        runner = Runner.from_checkpoint(path, run_dir=dest, mode="weights_only")
    try:
        rows = []
        for seed in seeds:
            noise = runner.rng.torch("eval_policy").manual_seed(derive_seed(seed, "locomotion_zt_endpoint"))
            if policy == "frozen_ppo":

                def prior(ctx, generator=noise):
                    mu = torch.from_numpy(ctx["prior_mu"][:, 0])
                    std = torch.from_numpy(ctx["prior_logstd"][:, 0]).exp()
                    return (mu + std * torch.randn(mu.shape, generator=generator)).tanh().numpy()

                (result,) = runner.evaluator.run(prior, 1, seed)
            else:
                episodes, _ = runner.evaluate_frozen(1, seed, K=1)
                (result,) = episodes
            rows.append(
                {
                    "seed": seed,
                    "return": result.ret,
                    "length": result.length,
                    "terminated": int(result.terminated),
                }
            )
        pending = dest / "episodes.csv.tmp"
        with pending.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(dest / "episodes.csv")
    finally:
        runner.close()


if __name__ == "__main__":
    evaluate(*sys.argv[1:])
