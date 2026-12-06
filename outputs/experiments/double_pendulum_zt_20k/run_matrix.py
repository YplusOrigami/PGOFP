#!/usr/bin/env python3
"""Six paired 20k runs. Invoke from repo root with the project interpreter."""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PROPOSALS = ("standard_normal", "replay_action")


def train(proposal, seed, device):
    import torch
    from omegaconf import OmegaConf

    from rlharness.algorithms import objectives
    from rlharness.config.compose import validate_schema
    from rlharness.training.session import build_runner

    torch.set_num_threads(1)
    original = ROOT / "outputs/experiments/double_pendulum_prior_beta_300k_v1/runs"
    (config_path,) = original.glob(f"*__ppo__beta1__s{seed}__*/config_resolved.yaml")
    cfg = OmegaConf.load(config_path)
    cfg.prior.artifact_path = str(ROOT / "artifacts" / cfg.prior.artifact_path.split("/artifacts/")[1])
    cfg.device = device
    cfg.seed = seed
    cfg.train.total_env_steps = 20000
    cfg.algorithm.zt_proposal = proposal
    cfg.run_name = f"{proposal}_s{seed}"
    cfg.output_dir = str(OUT / "runs")
    cfg.logging.wandb.mode = "disabled"
    cfg = validate_schema(cfg)
    folder = OUT / "runs" / cfg.run_name
    folder.mkdir(parents=True, exist_ok=False)
    runner = build_runner(cfg, run_dir=folder).build()
    original_target = objectives.meanflow_target
    calls = 0

    def measured_target(*args, **kwargs):
        nonlocal calls
        target, jvp_norm = original_target(*args, **kwargs)
        calls += 1
        if calls == 1 or calls % 100 == 0:
            row = {"update": calls, "env_steps": runner.env_transitions}
            for name, value in (("target", target.norm(dim=-1)), ("jvp", jvp_norm)):
                row[name + "_p99"] = float(torch.quantile(value.detach(), 0.99))
                row[name + "_max"] = float(value.detach().max())
            with (folder / "tails.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
        return target, jvp_norm

    objectives.meanflow_target = measured_target
    try:
        return runner.train()["outcome"] == "completed"
    finally:
        objectives.meanflow_target = original_target
        runner.close()


def launch(job):
    proposal, seed, device = job
    log = OUT / f"{proposal}_s{seed}.log"
    env = dict(
        os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", PYTHONUNBUFFERED="1"
    )
    with log.open("x") as handle:
        result = subprocess.run(
            [sys.executable, __file__, "--worker", proposal, "--seed", str(seed), "--device", device],
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            check=False,
        )
    return {"proposal": proposal, "seed": seed, "exit_code": result.returncode}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", choices=PROPOSALS)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--parallel", default=3, type=int)
    p.add_argument("--retry-incomplete", action="store_true")
    args = p.parse_args()
    if args.worker:
        sys.exit(0 if train(args.worker, args.seed, args.device) else 1)
    jobs = [(proposal, seed, args.device) for seed in range(3) for proposal in PROPOSALS]
    finished = []
    if args.retry_incomplete:
        archive = OUT / "interrupted_attempts" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        pending = []
        for proposal, seed, device in jobs:
            name = f"{proposal}_s{seed}"
            run = OUT / "runs" / name
            manifest = run / "manifest.json"
            outcome = json.loads(manifest.read_text())["outcome"] if manifest.exists() else None
            if outcome in {"completed", "failed_numerical"}:
                finished.append(
                    {"proposal": proposal, "seed": seed, "exit_code": int(outcome != "completed")}
                )
                continue
            progress = run / "progress.json"
            if progress.exists() and time.time() - progress.stat().st_mtime < 180:
                raise RuntimeError(f"Run may still be active: {name}")
            log = OUT / f"{name}.log"
            for path in (run, log):
                if path.exists():
                    archive.mkdir(parents=True, exist_ok=True)
                    path.rename(archive / path.name)
            pending.append((proposal, seed, device))
        jobs = pending
    with ThreadPoolExecutor(args.parallel) as executor:
        statuses = finished + list(executor.map(launch, jobs))
    (OUT / "exit_codes.json").write_text(json.dumps(statuses, indent=2))
