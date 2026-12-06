#!/usr/bin/env python3
"""Plot development ranking gates and paired closed-loop validation, without rerunning policies."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rlharness-phase2-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rlharness-phase2-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/validation/kappa_mujoco_phase2/pilot17"))
    args = parser.parse_args()
    root = args.root
    r = json.loads((root / "results.json").read_text())
    names = {
        "fqe": "Raw / 3e-4",
        "fqe_lr1e4": "Raw / 1e-4",
        "fqe_residual": "PPO residual",
        "fqe_residual_ln": "Residual + LayerNorm",
    }
    trials = [x for x in r["fqe_trials"] if x["trial"] in names]
    labels = [names[x["trial"]] for x in trials]
    accuracy = [100 * x["qualification"]["reliable_pair_accuracy"] for x in trials]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    y = np.arange(len(trials))
    axes[0].barh(y, accuracy, color=["#8e9baf", "#a7b1c1", "#4689ba", "#27638c"][: len(y)])
    axes[0].axvline(70, color="#bb3333", ls="--", label="Predeclared gate: 70%")
    axes[0].set(
        yticks=y,
        yticklabels=labels,
        xlim=(0, 100),
        xlabel="Reliable action-pair accuracy (%)",
        title="FQE ranking diagnostic",
    )
    axes[0].legend(fontsize=9)
    axes[0].invert_yaxis()
    for i, a in enumerate(accuracy):
        axes[0].text(a + 1, i, f"{a:.2f}%", va="center")
    values = []
    lower = []
    upper = []
    for trial in trials:
        d = r["direct_validation"][trial["trial"]]
        v = d["paired_mean_improvement"]
        lo, hi = d["paired_bootstrap_95ci"]
        values.append(v)
        lower.append(v - lo)
        upper.append(hi - v)
    axes[1].errorbar(values, y, xerr=np.array([lower, upper]), fmt="o", color="#27638c", capsize=4)
    axes[1].axvline(0, color="gray", ls="--")
    axes[1].set(
        yticks=y,
        yticklabels=labels,
        xlabel="Paired episodic return gain over PPO",
        title="Direct Best-of-4 validation; 95% bootstrap CI",
    )
    axes[1].invert_yaxis()
    fig.suptitle("InvertedDoublePendulum-v5: development seed 17, validation only", fontsize=12)
    fig.savefig(root / "development_summary.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
