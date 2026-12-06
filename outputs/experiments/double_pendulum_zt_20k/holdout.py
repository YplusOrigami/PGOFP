#!/usr/bin/env python3
"""Endpoint-only check on 50 fresh initial states with paired per-episode action noise."""

import csv
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from rlharness.config.compose import validate_schema
from rlharness.training.runner import Runner
from rlharness.training.session import build_runner
from rlharness.utils.seed import derive_seed

base = Path(__file__).resolve().parent
policy = sys.argv[1]
torch.set_num_threads(1)
dest = base / "holdout" / policy
dest.mkdir(parents=True, exist_ok=True)
if policy == "frozen_ppo":
    cfg = validate_schema(OmegaConf.load(base / "runs/standard_normal_s0/config_resolved.yaml"))
    runner = build_runner(cfg, run_dir=dest).build()
else:
    ckpt = base / "runs" / policy / "checkpoints/final.pt"
    runner = Runner.from_checkpoint(ckpt, run_dir=dest, mode="weights_only")
try:
    rows = []
    for seed in range(3120400, 3120450):
        gen = runner.rng.torch("eval_policy").manual_seed(derive_seed(seed, "paired_endpoint"))
        if policy == "frozen_ppo":

            def prior(ctx, gen=gen):
                mu = torch.from_numpy(ctx["prior_mu"][:, 0])
                sigma = torch.from_numpy(ctx["prior_logstd"][:, 0]).exp()
                return (mu + sigma * torch.randn(mu.shape, generator=gen)).tanh().numpy()

            results = runner.evaluator.run(prior, 1, seed)
        else:
            results, _ = runner.evaluate_frozen(1, seed, K=1)
        (r,) = results
        rows.append({"seed": r.seed, "ret": r.ret, "length": r.length, "terminated": r.terminated})
    with (dest / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(policy, np.mean([r["ret"] for r in rows]), sum(r["terminated"] for r in rows))
finally:
    runner.close()
