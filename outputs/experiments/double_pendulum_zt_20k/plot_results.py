#!/usr/bin/env python3
"""Plot per-seed returns and gradient target diagnostics for the paired runs."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
MODES = {"standard_normal": ("#C04437", "Standard normal"), "replay_action": ("#136F70", "Replay action")}
MARKERS = {0: "o", 1: "s", 2: "^"}

with (BASE / "results.csv").open(newline="") as handle:
    results = list(csv.DictReader(handle))
fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
returns, target, jvp, holdout = axes.flat
for row in results:
    proposal = row["proposal"]
    seed = int(row["seed"])
    color, label = MODES[proposal]
    tag = f"{label}, seed {seed}"
    x = [step for step in (10, 20) if row[f"return_{step}k"]]
    y = [float(row[f"return_{step}k"]) for step in x]
    returns.plot(x, y, marker=MARKERS[seed], color=color, alpha=0.8, label=tag)
    if row["outcome"] == "failed_numerical":
        returns.plot(
            float(row["env_steps"]) / 1000,
            0.025,
            marker="x",
            color=color,
            transform=returns.get_xaxis_transform(),
            clip_on=False,
        )
    series = [
        json.loads(line)
        for line in (BASE / "runs" / f"{proposal}_s{seed}" / "tails.jsonl").read_text().splitlines()
    ]
    for ax, key in ((target, "target_p99"), (jvp, "jvp_p99")):
        ax.plot(
            [r["env_steps"] / 1000 for r in series if r[key] > 0],
            [r[key] for r in series if r[key] > 0],
            color=color,
            alpha=0.72,
        )
returns.axhline(float(results[0]["prior_return"]), color="#666666", linestyle=":", label="Frozen PPO")
if any(row["outcome"] == "failed_numerical" for row in results):
    returns.plot([], [], marker="x", linestyle="none", color="#555555", label="Failure step")
returns.set(title="Stochastic evaluation", xlabel="Environment steps (thousands)", ylabel="Mean return")
returns.set_xticks([10, 15, 20])
returns.legend(frameon=False, fontsize=8)
target.set(
    title="Actor target velocity norm, 99th percentile", xlabel="Environment steps (thousands)", yscale="log"
)
jvp.set(title="MeanFlow JVP norm, 99th percentile", xlabel="Environment steps (thousands)", yscale="log")
data = json.loads((BASE / "holdout/results.json").read_text())
for index, row in enumerate(data):
    color = "#666666" if row["policy"] == "frozen_ppo" else MODES[row["policy"].rsplit("_s", 1)[0]][0]
    holdout.bar(index, row["mean_return"], color=color)
    holdout.text(index, row["mean_return"] + 170, f"{row['mean_return']:,.0f}", ha="center", fontsize=9)
holdout.set(title="Final policies on 50 new environment seeds", ylabel="Mean return")
labels = [
    row["policy"]
    .replace("frozen_ppo", "Frozen PPO")
    .replace("replay_action_", "Replay ")
    .replace("standard_normal_", "Normal ")
    for row in data
]
holdout.set_xticks(range(len(labels)), labels, rotation=20)
holdout.set_ylim(0, max(row["mean_return"] for row in data) * 1.14)
for ax in axes.flat:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
fig.savefig(BASE / "results.png", dpi=180)
