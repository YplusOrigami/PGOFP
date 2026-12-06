#!/usr/bin/env python3
"""Export score-CDF plots and measured CPU inference latency after final audits."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/rlharness-kappa-mpl")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/rlharness-kappa-cache")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from rlharness.algorithms.best_of_kappa import ConditionalFlow
from rlharness.experiments.kappa_contextual import score_cdf, score_np, metrics


def load_actor(path, ode_steps=None):
    state = torch.load(path, map_location="cpu", weights_only=False)
    recipe = state.get("recipe", {})
    if ode_steps is not None:
        recipe = {**recipe, "ode_steps": ode_steps}
    actor = ConditionalFlow(1, 1, hidden=state["hidden"], method=state["method"], **recipe)
    actor.load_state_dict(state["actor"])
    actor.eval()
    return actor


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output-dir", type=Path, default=Path("outputs/validation/kappa_contextual_continuation")
    )
    p.add_argument("--compare-student", type=Path, help="Plot a previous student instead of the old FM")
    p.add_argument("--plot-seed", type=int, default=3910011)
    args = p.parse_args()
    root = args.output_dir
    torch.set_num_threads(1)
    result = json.loads((root / "results.json").read_text())
    teacher_path = (
        Path(result["selected_teacher"]) / "audited_teacher.pt"
        if "selected_teacher" in result
        else Path(result["protocol"]["teacher"])
    )
    if args.compare_student:
        models = {
            "Teacher": load_actor(teacher_path),
            "Previous student 17": load_actor(args.compare_student),
        }
    else:
        models = {
            "FM before": load_actor(Path("outputs/validation/kappa_contextual_v2/teacher_dense/best.pt"), 64),
            "FM improved": load_actor(teacher_path),
        }
    for seed in [17, 29, 43]:
        if not (root / "students" / f"s{seed}" / "final_audit.json").exists():
            p.error("Finish all student audits first")
        models[f"Student {seed}"] = load_actor(root / "students" / f"s{seed}" / "best.pt")
    fig, axes = plt.subplots(3, 3, figsize=(13, 10), layout="constrained")
    rows = []
    with torch.inference_mode():
        states = [result["protocol"]["final_audit_states"][i] for i in [1, 4, 6]]
        for col, s in enumerate(states):
            for row, k in enumerate([1, 12, 16]):
                ax = axes[row, col]
                x = np.linspace(-0.12, 1.12, 800)
                ax.plot(x, score_cdf(x, s) ** k, color="black", lw=2, label="Exact")
                noise = torch.randn(8192, 1, generator=torch.Generator().manual_seed(args.plot_seed + col))
                for label, actor in models.items():
                    actions = 2 * actor.sample(torch.full_like(noise, s), k, noise=noise).numpy().reshape(-1)
                    scores = np.sort(score_np(actions, s))
                    ax.step(
                        scores,
                        np.arange(1, len(scores) + 1) / len(scores),
                        where="post",
                        lw=1,
                        alpha=0.8,
                        label=label,
                    )
                    rows.append({"model": label, "state": s, "kappa": k, **metrics(actions, s, k)})
                ax.set(
                    xlim=(-0.12, 1.12) if k == 1 else (0.65, 1.12),
                    ylim=(0, 1),
                    title=f"s={s:g}, kappa={k}",
                    xlabel="Score",
                    ylabel="CDF",
                )
                ax.grid(alpha=0.2)
        axes[0, 0].legend(fontsize=8)
        fig.savefig(root / "score_cdf.png", dpi=170)
        plt.close(fig)
        timing = []
        for label, actor in models.items():
            obs = torch.tensor([[states[1]]])
            g = torch.Generator().manual_seed(4010011)
            for _ in range(20):
                actor.sample(obs, 16, g)
            elapsed = []
            for _ in range(100):
                start = time.perf_counter_ns()
                actor.sample(obs, 16, g)
                elapsed.append((time.perf_counter_ns() - start) / 1e6)
            timing.append(
                {
                    "model": label,
                    "batch_size": 1,
                    "nfe": actor.nfe,
                    "median_ms": float(np.median(elapsed)),
                    "mean_ms": float(np.mean(elapsed)),
                    "p95_ms": float(np.quantile(elapsed, 0.95)),
                    "repetitions": 100,
                    "warmup": 20,
                }
            )
    (root / "inference_checks.json").write_text(
        json.dumps(
            {
                "plot_seed": args.plot_seed,
                "plot_samples": 8192,
                "plot_rows": rows,
                "latency": timing,
                "device": "cpu",
                "torch_threads": 1,
                "timing_scope": "actor.sample including Gaussian draw and condition construction; no environment step",
            },
            indent=2,
        )
    )
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
