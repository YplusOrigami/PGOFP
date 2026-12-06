#!/usr/bin/env python3
"""Audit the resolved pairs, aggregate terminal statuses and evaluate the paired end points."""

import csv
import json
import math
import statistics

import numpy as np
import yaml
from run_pilot import BUDGET, OUT, PROPOSALS, SEED, TASKS


def read_metrics(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def read_episodes(path, seeds):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(int(row["seed"]) for row in rows) == tuple(seeds), path
    returns = np.array([float(row["return"]) for row in rows])
    assert np.isfinite(returns).all(), path
    return returns, sum(int(row["terminated"]) for row in rows)


def metrics_for(task, proposal):
    path = OUT / "runs" / f"{task}__{proposal}__s{SEED}"
    manifest = json.loads((path / "manifest.json").read_text())
    cfg = yaml.safe_load((path / "config_resolved.yaml").read_text())
    assert cfg["algorithm"].pop("zt_proposal") == proposal
    assert cfg.pop("run_name") == path.name
    assert cfg["train"]["total_env_steps"] == BUDGET
    assert manifest["controller_versions"] == [f"ppo:{TASKS[task]}:native"]
    assert manifest["outcome"] in {"completed", "failed_numerical"}
    summary = manifest["summary"]
    metrics = read_metrics(path / "metrics.jsonl")
    if manifest["outcome"] == "completed":
        assert summary["env_transitions"] == BUDGET
        assert math.isfinite(summary["final_eval"]["eval/return_mean"])
    else:
        failure = json.loads((path / "numerical_failure.json").read_text())
        assert failure["step"] == summary["env_transitions"]
        summary["failure_error"] = failure["error"]
    evaluations = {r["step"]: r["eval/return_mean"] for r in metrics if "eval/return_mean" in r}
    if evaluations:
        with (path / "evaluation/episodes.csv").open(newline="") as handle:
            episodes = list(csv.DictReader(handle))
        for step, score in evaluations.items():
            returns = [float(r["return"]) for r in episodes if int(r["checkpoint_step"]) == step][-10:]
            assert len(returns) == 10 and math.isclose(statistics.mean(returns), score, abs_tol=1e-6)
    train_rows = {r["step"]: r for r in metrics if "critic/loss" in r}
    row = {
        "task": task,
        "proposal": proposal,
        "outcome": manifest["outcome"],
        "env_steps": summary["env_transitions"],
        "failure_error": summary.get("failure_error"),
        "return_10k": evaluations.get(10000),
        "return_20k": evaluations.get(BUDGET),
        "prior_return_fixed_seeds": next(
            r["prior_eval/return_mean"] for r in metrics if "prior_eval/return_mean" in r
        ),
        "last_critic_loss": train_rows[max(train_rows)]["critic/loss"],
    }
    tails = {r["update"]: r for r in read_metrics(path / "tails.jsonl")}
    return cfg, row, tails


def summarize():
    seeds = json.loads((OUT / "protocol.json").read_text())["eval_seeds"]
    draws = np.random.default_rng(41204).integers(0, len(seeds), size=(10_000, len(seeds)))
    rows = []
    for task in TASKS:
        left, right = [metrics_for(task, proposal) for proposal in PROPOSALS]
        assert left[0] == right[0]
        common = sorted(left[2].keys() & right[2].keys())
        holdout = OUT / "holdout" / task
        baseline, base_term = read_episodes(holdout / "frozen_ppo/episodes.csv", seeds)
        for _, row, tails in (left, right):
            row.update(common_last_step=tails[common[-1]]["env_steps"])
            for key in ("target_p99", "jvp_p99"):
                row[key + "_common_median"] = statistics.median(tails[update][key] for update in common)
                row[key + "_common_peak"] = max(tails[update][key] for update in common)
            row.update(
                holdout_ppo=float(baseline.mean()),
                holdout_ppo_terminated=base_term,
                holdout_return=None,
                holdout_terminated=None,
                holdout_delta=None,
                holdout_ci_lower=None,
                holdout_ci_upper=None,
            )
            if row["outcome"] == "completed":
                scores, terminated = read_episodes(holdout / row["proposal"] / "episodes.csv", seeds)
                delta = scores - baseline
                lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                row.update(
                    holdout_return=float(scores.mean()),
                    holdout_terminated=terminated,
                    holdout_delta=float(delta.mean()),
                    holdout_ci_lower=float(lo),
                    holdout_ci_upper=float(hi),
                )
            rows.append(row)
    with (OUT / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    summarize()
