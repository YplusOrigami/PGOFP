#!/usr/bin/env python3
"""Compare frozen checkpoints as the PPO source and learned action are interpolated."""

import csv
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "outputs/experiments"
MODES = {"source_only": 0.0, "flow_25pct": 0.25, "flow_50pct": 0.5, "flow_full": 1.0}
REWARD_KEYS = ("reward_forward", "reward_ctrl", "reward_survive", "distance_penalty", "velocity_penalty")


def jobs():
    runs = [
        (
            "double_pendulum",
            EXPERIMENTS.glob("double_pendulum_zt_20k/runs/replay_action_s*/checkpoints/final.pt"),
        ),
        (
            "half_cheetah",
            EXPERIMENTS.glob("halfcheetah_replay_action_beta1_150k_local_v1/runs/*/checkpoints/final.pt"),
        ),
        (
            "walker2d",
            EXPERIMENTS.glob("walker2d_replay_action_beta1_150k_local_v1*/runs/*/checkpoints/final.pt"),
        ),
        (
            "walker2d_best",
            EXPERIMENTS.glob("walker2d_replay_action_beta1_150k_local_v1*/runs/*/checkpoints/best.pt"),
        ),
    ]
    for group, files in runs:
        paths = sorted(files)
        assert len(paths) == 3, (group, paths)
        for path in paths:
            run_name = path.parent.parent.name
            seed = int(run_name.split("__")[-2][1:]) if "__" in run_name else int(run_name.rsplit("_s", 1)[1])
            yield group, seed, path


def launch(job):
    group, seed, path = job
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    cmd = [sys.executable, __file__, group, str(seed), str(path)]
    subprocess.run(cmd, cwd=ROOT, check=True, env=env, stdout=subprocess.DEVNULL)


def evaluate(group, train_seed, path):
    import numpy as np
    import torch

    from rlharness.core.types import ContextBatch
    from rlharness.training.runner import Runner
    from rlharness.utils.seed import derive_seed

    torch.set_num_threads(1)
    episode_seeds = range(3120400, 3120450) if group == "double_pendulum" else range(4120400, 4120420)
    rng_key = "paired_endpoint" if group == "double_pendulum" else "locomotion_zt_endpoint"
    rows = []
    with tempfile.TemporaryDirectory(prefix="pgofp-prior-correction-") as temp:
        runner = Runner.from_checkpoint(path, run_dir=temp, mode="weights_only")
        try:
            spec = runner.source_sched.spec_at(runner.env_transitions)
            norm = runner.norm.snapshot(runner.device)
            runner.agent.eval_mode()
            gen = runner.rng.torch("eval_policy")
            assert spec.beta == 1.0
            for mode in ("ppo_native", "ppo_mean", *MODES, "flow_representative"):
                if mode in ("ppo_native", "ppo_mean", "source_only") and (
                    train_seed != 0 or group == "walker2d_best"
                ):
                    continue
                for env_seed in episode_seeds:
                    gen.manual_seed(derive_seed(env_seed, rng_key))
                    row = {"group": group, "train_seed": train_seed, "env_seed": env_seed, "mode": mode}
                    row.update({key: 0.0 for key in REWARD_KEYS})
                    displacement = []
                    pool_step = runner.eval_pool.step_slot
                    with torch.no_grad():

                        def policy(ctx, mode=mode, displacement=displacement):
                            if mode in ("ppo_native", "ppo_mean"):
                                mu = torch.from_numpy(ctx["prior_mu"][:, 0])
                                sd = torch.from_numpy(ctx["prior_logstd"][:, 0]).exp()
                                z = (
                                    mu + sd * torch.randn(mu.shape, generator=gen)
                                    if mode == "ppo_native"
                                    else mu
                                )
                                return z.tanh().numpy()
                            act = runner.agent.act(
                                ContextBatch.from_numpy(ctx),
                                spec,
                                norm,
                                gen,
                                deterministic=(mode == "flow_representative"),
                                K=1,
                            )
                            strength = MODES.get(mode, 1.0)
                            z = (
                                act.z
                                if strength == 1.0
                                else (act.eps if strength == 0.0 else act.eps + strength * (act.z - act.eps))
                            )
                            action = z.tanh()
                            displacement.append(float((action - act.eps.tanh()).square().mean()))
                            return action.numpy()

                        def step(slot, action, pool_step=pool_step, row=row):
                            x = pool_step(slot, action)
                            for key in REWARD_KEYS:
                                row[key] += float(x.info.get(key, 0.0))
                            return x

                        runner.eval_pool.step_slot = step
                        try:
                            (result,) = runner.evaluator.run(policy, 1, env_seed)
                        finally:
                            runner.eval_pool.step_slot = pool_step
                    row.update(
                        ret=result.ret,
                        length=result.length,
                        terminated=int(result.terminated),
                        action_delta_rms=np.sqrt(np.mean(displacement)) if displacement else 0.0,
                    )
                    if group != "double_pendulum":
                        terms = row["reward_forward"] + row["reward_ctrl"] + row["reward_survive"]
                        assert abs(terms - result.ret) < 1e-5, (terms, result.ret)
                    rows.append(row)
        finally:
            runner.close()
    with (OUT / f"{group}_s{train_seed}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        evaluate(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]))
    else:
        matrix = list(jobs())
        protocol = {"modes": MODES, "checkpoints": [(g, s, str(p.relative_to(ROOT))) for g, s, p in matrix]}
        (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(launch, matrix))
