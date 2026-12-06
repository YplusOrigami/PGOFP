#!/usr/bin/env python3
"""Audit completed and failed runs, compare only observed common steps."""

import csv
import json
import statistics
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parent
rows = []
tails = {}
configs = {}
for proposal in ("standard_normal", "replay_action"):
    for seed in range(3):
        path = BASE / "runs" / f"{proposal}_s{seed}"
        manifest = json.loads((path / "manifest.json").read_text())
        cfg = yaml.safe_load((path / "config_resolved.yaml").read_text())
        assert cfg["algorithm"]["zt_proposal"] == proposal and cfg["seed"] == seed
        assert manifest["controller_versions"] == ["ppo:5e9e89068316:native"]
        assert cfg["source"]["beta"] == 1 and cfg["train"]["total_env_steps"] == 20000
        del cfg["algorithm"]["zt_proposal"], cfg["run_name"], cfg["seed"]
        configs[proposal, seed] = cfg
        summary = manifest["summary"]
        outcome = summary["outcome"]
        assert outcome in {"completed", "failed_numerical"}
        metrics = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
        evaluations = {r["step"]: r["eval/return_mean"] for r in metrics if "eval/return_mean" in r}
        prior = next(r["prior_eval/return_mean"] for r in metrics if "prior_eval/return_mean" in r)
        episode_path = path / "evaluation/episodes.csv"
        episode_rows = list(csv.DictReader(episode_path.open())) if episode_path.exists() else []
        for step, score in evaluations.items():
            # Logger appends primary evaluation and may repeat final evaluation.
            episodes = [r for r in episode_rows if int(r["checkpoint_step"]) == step][-10:]
            assert len(episodes) == 10
            assert abs(statistics.mean(float(r["return"]) for r in episodes) - score) < 1e-6
        if outcome == "completed":
            assert summary["env_transitions"] == 20000 and 20000 in evaluations
        snapshots = [json.loads(l) for l in (path / "tails.jsonl").read_text().splitlines()]
        tails[proposal, seed] = {r["update"]: r for r in snapshots}
        rows.append(
            {
                "proposal": proposal,
                "seed": seed,
                "outcome": outcome,
                "env_steps": summary["env_transitions"],
                "updates": summary["gradient_steps"],
                "prior_return": prior,
                "return_10k": evaluations.get(10000),
                "return_20k": evaluations.get(20000),
            }
        )
for seed in range(3):
    assert configs["standard_normal", seed] == configs["replay_action", seed]
common = sorted(set.intersection(*(set(data) for data in tails.values())))
for row in rows:
    samples = tails[row["proposal"], row["seed"]]
    row["common_last_update"] = common[-1]
    for metric in ("target_p99", "jvp_p99"):
        row[metric + "_common_median"] = statistics.median(samples[step][metric] for step in common)
        row[metric + "_common_peak"] = max(samples[step][metric] for step in common)
with (BASE / "results.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
