#!/usr/bin/env python3
"""Summarize fixed 20k checkpoints against PPO on the same 50 episode seeds."""

import csv
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
SEEDS = tuple(range(3120400, 3120450))


def read_episodes(path):
    with path.open(newline="") as handle:
        episodes = list(csv.DictReader(handle))
    assert tuple(int(row["seed"]) for row in episodes) == SEEDS, path
    returns = np.array([float(row["ret"]) for row in episodes])
    terminated = np.array([row["terminated"] == "True" for row in episodes])
    assert np.all(np.isfinite(returns)), path
    return returns, terminated


ppo, ppo_terminated = read_episodes(BASE / "holdout/frozen_ppo/episodes.csv")
indices = np.random.default_rng(20261204).integers(0, len(SEEDS), size=(10000, len(SEEDS)))
results = [
    {
        "policy": "frozen_ppo",
        "mean_return": float(ppo.mean()),
        "terminated": int(ppo_terminated.sum()),
        "episodes": len(SEEDS),
    }
]
for run in sorted((BASE / "runs").iterdir()):
    manifest_path = run / "manifest.json"
    if not manifest_path.is_file():
        continue
    manifest = json.loads(manifest_path.read_text())
    if manifest["outcome"] != "completed":
        continue
    assert manifest["summary"]["env_transitions"] == 20000
    returns, terminated = read_episodes(BASE / "holdout" / run.name / "episodes.csv")
    delta = returns - ppo
    interval = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
    results.append(
        {
            "policy": run.name,
            "mean_return": float(returns.mean()),
            "terminated": int(terminated.sum()),
            "episodes": len(SEEDS),
            "paired_delta_vs_ppo": float(delta.mean()),
            "paired_episode_ci_95": interval.tolist(),
        }
    )
path = BASE / "holdout/results.json"
path.write_text(json.dumps(results, indent=2) + "\n")
print(path.read_text())
