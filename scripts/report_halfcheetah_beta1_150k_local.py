#!/usr/bin/env python3
"""Evaluate the 20k and 150k checkpoints of a local locomotion run."""

import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

from run_halfcheetah_beta1_150k_local import ROOT, local_settings, parse_args

STEPS = (20000, 150000)
EVAL_SEEDS = tuple(range(4120400, 4120420))
PILOT = ROOT / "outputs/experiments/locomotion_zt_20k"
TERMINAL = {"completed", "failed", "skipped"}
PRIOR_VERSIONS = {
    "half_cheetah": "ppo:a27496680c58:native",
    "walker2d": "ppo:187f6087195c:native",
    "hopper": "ppo:b029416d931b:native",
}


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def evaluate(path, output, *, frozen_ppo=False):
    import torch

    from rlharness.training.runner import Runner
    from rlharness.utils.seed import derive_seed

    torch.set_num_threads(1)
    if frozen_ppo:
        from omegaconf import OmegaConf

        from rlharness.config.compose import validate_schema
        from rlharness.training.session import build_runner

        runner = build_runner(validate_schema(OmegaConf.load(path)), run_dir=output).build()
    else:
        runner = Runner.from_checkpoint(path, run_dir=output, mode="weights_only")
    try:
        rows = []
        noise = runner.rng.torch("eval_policy")

        def prior(ctx):
            mu = torch.from_numpy(ctx["prior_mu"][:, 0])
            std = torch.from_numpy(ctx["prior_logstd"][:, 0]).exp()
            return (mu + std * torch.randn(mu.shape, generator=noise)).tanh().numpy()

        for seed in EVAL_SEEDS:
            noise.manual_seed(derive_seed(seed, "locomotion_zt_endpoint"))
            if frozen_ppo:
                results = runner.evaluator.run(prior, 1, seed)
            else:
                results, _ = runner.evaluate_frozen(1, seed, K=1)
            (result,) = results
            rows.append(
                {
                    "seed": seed,
                    "return": result.ret,
                    "length": result.length,
                    "terminated": int(result.terminated),
                }
            )
        write_csv(output / "episodes.csv", rows)
    finally:
        runner.close()


def write_csv(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def paths_for(record, output_dir):
    if record["run_dir"]:
        path = Path(record["run_dir"])
        if (path / "manifest.json").exists():
            return path
    return max(
        (p.parent for p in (output_dir / "runs").glob(f"{record['run_key']}__*/manifest.json")),
        key=lambda p: p.stat().st_mtime,
        default=None,
    )


def read_returns(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(int(row["seed"]) for row in rows) == EVAL_SEEDS
    return [float(row["return"]) for row in rows]


def prior_episodes(output_dir, env):
    if env == "hopper":
        return output_dir / "holdout/frozen_ppo/episodes.csv"
    return PILOT / "holdout" / env / "frozen_ppo/episodes.csv"


def summarize(records, output_dir, env):
    baseline = read_returns(prior_episodes(output_dir, env))
    curves = []
    outcomes = []
    for record in records:
        seed = record["seed"]
        path = paths_for(record, output_dir)
        manifest = read_json(path / "manifest.json") if path else None
        assert manifest and manifest["controller_versions"] == [PRIOR_VERSIONS[env]]
        assert manifest["outcome"] in {"completed", "failed_numerical"}
        summary = manifest["summary"]
        evaluations = {}
        for line in (path / "metrics.jsonl").read_text().splitlines():
            item = json.loads(line)
            if "eval/return_mean" in item:
                evaluations[item["step"]] = item["eval/return_mean"]
        for step, score in sorted(evaluations.items()):
            curves.append({"seed": seed, "step": step, "mean_return": score})
        row = {
            "seed": seed,
            "outcome": manifest["outcome"],
            "env_steps": summary["env_transitions"],
            "return_20k": evaluations.get(20000),
            "return_150k": evaluations.get(150000),
            "holdout_frozen_ppo": statistics.mean(baseline),
        }
        if manifest["outcome"] == "completed":
            assert summary["env_transitions"] == 150000
            assert row["return_150k"] is not None
        for step in STEPS:
            ep = output_dir / "holdout" / f"s{seed}" / f"{step // 1000}k" / "episodes.csv"
            row[f"holdout_{step // 1000}k"] = statistics.mean(read_returns(ep)) if ep.exists() else None
        row["holdout_gain_150k_vs_20k"] = (
            row["holdout_150k"] - row["holdout_20k"]
            if row["holdout_20k"] is not None and row["holdout_150k"] is not None
            else None
        )
        outcomes.append(row)
    if curves:
        write_csv(output_dir / "learning_curves.csv", curves)
    write_csv(output_dir / "results.csv", outcomes)
    print(json.dumps(outcomes, indent=2), flush=True)


def monitor(env, seeds=None):
    _, output_dir, _ = local_settings(env, seeds)
    while True:
        matrix = read_json(output_dir / "manifest.json")
        if matrix:
            records = matrix["runs"]
            for rec in records:
                path = paths_for(rec, output_dir)
                if path is None:
                    continue
                baseline = prior_episodes(output_dir, env)
                config = path / "config_resolved.yaml"
                if env == "hopper" and not baseline.exists() and config.exists():
                    print("Evaluating the frozen PPO baseline", flush=True)
                    evaluate(config, baseline.parent, frozen_ppo=True)
                for step, name in zip(STEPS, ("last", "final"), strict=True):
                    output = output_dir / "holdout" / f"s{rec['seed']}" / f"{step // 1000}k"
                    pt = path / "checkpoints" / f"{name}.pt"
                    saved = read_json(pt.with_suffix(".json"))
                    if not (output / "episodes.csv").exists() and saved and saved["env_transitions"] == step:
                        print(f"Evaluating seed {rec['seed']} at {step} steps", flush=True)
                        evaluate(pt, output)
            if all(rec["status"] in TERMINAL for rec in records):
                summarize(records, output_dir, env)
                return
        time.sleep(20)


if __name__ == "__main__":
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    args = parse_args()
    monitor(args.env, args.seeds)
