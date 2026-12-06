#!/usr/bin/env python3
"""Run paired seed-0 pilots on HalfCheetah-v5 and Walker2d-v5."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TASKS = {"half_cheetah": "a27496680c58", "walker2d": "187f6087195c"}
PROPOSALS = ("standard_normal", "replay_action")
SEED = 0
BUDGET = 20_000


def load_historical(task):
    from omegaconf import OmegaConf

    old = ROOT / "outputs/experiments/mujoco_30k_a100_v1/runs"
    (path,) = old.glob(f"*__{task}__ppo__beta1__s{SEED}__*/config_resolved.yaml")
    cfg = OmegaConf.load(path)
    cfg.prior.artifact_path = str(ROOT / "artifacts" / cfg.prior.artifact_path.split("/artifacts/")[1])
    artifact = json.loads((Path(cfg.prior.artifact_path) / "manifest.json").read_text())
    assert artifact["content_hash"].startswith(TASKS[task])
    return cfg, path


def train(task, proposal):
    import torch

    from rlharness.algorithms import objectives
    from rlharness.config.compose import validate_schema
    from rlharness.training.session import build_runner

    torch.set_num_threads(1)
    cfg, _ = load_historical(task)
    cfg.device = "cpu"
    cfg.train.total_env_steps = BUDGET
    cfg.algorithm.zt_proposal = proposal
    cfg.run_name = f"{task}__{proposal}__s{SEED}"
    cfg.output_dir = str(OUT / "runs")
    cfg.logging.console_progress = False
    cfg.logging.wandb.mode = "disabled"
    runner = build_runner(validate_schema(cfg), run_dir=OUT / "runs" / cfg.run_name).build()
    original_target = objectives.meanflow_target
    calls = 0

    def measured_target(*args, **kwargs):
        nonlocal calls
        target, jvp = original_target(*args, **kwargs)
        calls += 1
        if calls == 1 or calls % 100 == 0:
            row = {"update": calls, "env_steps": runner.env_transitions}
            for key, norm in (("target", target.norm(dim=-1)), ("jvp", jvp)):
                row[f"{key}_p99"] = float(torch.quantile(norm.detach(), 0.99))
            with (runner.run_dir / "tails.jsonl").open("a") as handle:
                handle.write(json.dumps(row) + "\n")
        return target, jvp

    objectives.meanflow_target = measured_target
    try:
        return int(runner.train()["outcome"] != "completed")
    finally:
        objectives.meanflow_target = original_target
        runner.close()


def launch(job):
    task, proposal = job
    log = OUT / f"{task}__{proposal}.log"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with log.open("x") as handle:
        result = subprocess.run(
            [sys.executable, "-u", __file__, task, proposal],
            env=env,
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return {"task": task, "proposal": proposal, "exit_code": result.returncode}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sys.exit(train(*sys.argv[1:]))
    jobs = [(task, proposal) for task in TASKS for proposal in PROPOSALS]
    protocol = {
        "train_seed": SEED,
        "additional_env_steps_per_run": BUDGET,
        "eval_seeds": list(range(4120400, 4120420)),
        "checkpoint": "20k final",
        "historical_configs": {task: str(load_historical(task)[1].relative_to(ROOT)) for task in TASKS},
        "device": "cpu",
        "torch_threads_per_worker": 1,
        "jobs": jobs,
    }
    with (OUT / "protocol.json").open("x") as handle:
        json.dump(protocol, handle, indent=2)
    with ThreadPoolExecutor(max_workers=4) as executor:
        statuses = list(executor.map(launch, jobs))
    (OUT / "exit_codes.json").write_text(json.dumps(statuses, indent=2))
