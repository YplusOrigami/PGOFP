"""Read-only audit of the returned PPO subset; export statistics and figures.

Run from any directory: .venv/bin/python scripts/summarize_double_pendulum_300k_ppo.py
Does not train, load weights, modify raw evidence, or access W&B.
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
from itertools import pairwise
from pathlib import Path
from statistics import mean, stdev

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pgofp-summary-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "outputs/experiments/double_pendulum_prior_beta_300k_v1"
OLD = ROOT / "outputs/experiments/mujoco_30k_a100_v1"
OUT = ROOT / "outputs/analysis/double_pendulum_300k_ppo"
FIG = ROOT / "docs/experiment_reports/double_pendulum_300k_ppo/figures"
COLORS = {0.: "#475569", .5: "#0891b2", 1.: "#dc2626"}


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (a, b)


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(values):
    return {"mean": mean(values), "seed_sample_sd": stdev(values)}


def flatten(data, prefix=""):
    out = {}
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flatten(value, name))
        else:
            out[name] = value
    return out


def load_runs():
    manifest = read(SUITE / "manifest.json")
    registry = read(SUITE / "prior_registry.json")["inverted_double_pendulum"]
    assert registry["content_hash"] == "5e9e89068316fda9691be6aecb056bc006055d01dfba76af5c184016b227014b"
    assert registry["actual_env_steps"] == 1001472 and registry["prior_seed"] == 100
    records = [r for r in manifest["runs"] if r["axes"]["prior"] == "ppo"]
    assert len(records) == 9
    assert {(r["axes"]["source.beta"], r["seed"]) for r in records} == {
        (b, s) for b in (0., .5, 1.) for s in range(3)}
    summary = {r["run_key"]: r for r in csv.DictReader((SUITE / "summary_seed_level.csv").open())}
    runs = []
    for rec in records:
        # Server absolute paths are provenance, not paths to open on the local machine.
        path = SUITE / "runs" / Path(rec["run_dir"]).name
        meta = read(path / "manifest.json")
        cfg = yaml.safe_load((path / "config_resolved.yaml").read_text())
        assert cfg["train"]["total_env_steps"] == 300000
        assert cfg["train"]["batch_size"] == 256
        assert cfg["train"]["learning_starts"] == 5000
        assert cfg["algorithm"]["use_entropy"]
        assert cfg["algorithm"]["temperature"]["alpha"] == .1
        assert cfg["eval"]["episodes"] == 10 and cfg["eval"]["seed_base"] == 10000
        rows = lines(path / "metrics.jsonl")
        # Last occurrence wins: periodic + final evaluation at 300k are duplicated.
        evaluations = {int(x["step"]): x for x in rows if "eval/return_mean" in x}
        training = {int(x["step"]): x for x in rows if "critic/loss" in x}
        events = lines(path / "events.jsonl")
        resumes = [x for x in events if x["kind"] == "resume"]
        prior = read(path / "evaluation/prior_baseline.json")
        assert prior["controller_versions"] == ["ppo:5e9e89068316:native"]
        assert meta["controller_versions"] == prior["controller_versions"]
        baseline = prior["prior_eval"]["summary"]["prior_eval/return_mean"]
        close(baseline, 8433.072657500581)
        beta, seed = float(rec["axes"]["source.beta"]), int(rec["seed"])
        run = {"run_key": rec["run_key"], "path": str(path.relative_to(ROOT)), "beta": beta,
               "seed": seed, "status": rec["status"], "outcome": meta["outcome"],
               "prior_return": baseline, "resume_count": len(resumes), "resumes": resumes,
               "final_return": None, "tail_250k_300k": None, "auc_10k_300k": None,
               "final_representative_return": None, "final_terminated_rate": None,
               "failure_step": None, "failure_error": None, "eval": evaluations,
               "training": training, "provenance": meta["provenance"]}
        old_path = next((OLD / "runs").glob(
            f"*inverted_double_pendulum__ppo__beta{beta:g}__s{seed}__*"))
        old_rows = lines(old_path / "metrics.jsonl")
        old_eval = {x["step"]: x for x in old_rows if "eval/return_mean" in x}
        first_periodic = {}
        for row in old_rows:
            if "eval/return_mean" in row:
                first_periodic.setdefault(row["step"], row)
        assert all(evaluations[t]["eval/return_mean"] == x["eval/return_mean"]
                   for t, x in first_periodic.items())
        run["old_30k_first_periodic_returns_equal"] = True
        old_cfg = flatten(yaml.safe_load((old_path / "config_resolved.yaml").read_text()))
        new_cfg = flatten(cfg)
        changes = {k: {"old": old_cfg.get(k), "new": new_cfg.get(k)}
                   for k in old_cfg.keys() | new_cfg.keys() if old_cfg.get(k) != new_cfg.get(k)}
        assert set(changes) <= {"train.total_env_steps", "output_dir", "run_name", "tags", "resume",
                                "logging.wandb.project", "logging.wandb.group"}, changes
        run["old_30k_config_changes"] = changes
        deltas = [abs(evaluations[t]["eval/return_mean"] - x["eval/return_mean"])
                  for t, x in old_eval.items() if t in evaluations]
        run["old_30k_shared_eval_max_abs_delta"] = max(deltas) if deltas else None
        if meta["outcome"] == "completed":
            assert rec["status"] == "completed"
            assert sorted(evaluations) == list(range(10000, 300001, 10000))
            final = evaluations[300000]
            close(final["eval/return_mean"], meta["summary"]["final_eval"]["eval/return_mean"])
            close(final["eval/return_mean"], read(path / "evaluation/summary.json")[
                "final_eval"]["eval/return_mean"])
            episode_rows = list(csv.DictReader((path / "evaluation/episodes.csv").open()))
            final_eps = [x for x in episode_rows if int(x["checkpoint_step"]) == 300000][-10:]
            assert len(final_eps) == 10
            close(mean(float(x["return"]) for x in final_eps), final["eval/return_mean"])
            close(mean(int(x["terminated"]) for x in final_eps), final["eval/failure_rate"])
            xs = sorted(evaluations)
            area = sum((b-a) * (evaluations[a]["eval/return_mean"] +
                               evaluations[b]["eval/return_mean"]) / 2 for a, b in pairwise(xs))
            best = max(evaluations, key=lambda t: evaluations[t]["eval/return_mean"])
            run.update(final_return=final["eval/return_mean"],
                       tail_250k_300k=mean(x["eval/return_mean"] for t, x in evaluations.items() if t >= 250000),
                       auc_10k_300k=area/290000, best_step=best,
                       best_return=evaluations[best]["eval/return_mean"],
                       final_representative_return=final["eval_representative/return_mean"],
                       final_terminated_rate=final["eval/failure_rate"], final_length=final["eval/length_mean"])
            close(run["tail_250k_300k"], float(summary[rec["run_key"]]["final_tail_return"]))
            close(run["auc_10k_300k"], float(summary[rec["run_key"]]["auc_return"]))
        else:
            assert meta["outcome"] == "failed_numerical" and rec["status"] == "failed"
            failure = read(path / "numerical_failure.json")
            old_failure = read(old_path / "numerical_failure.json")
            assert failure == old_failure
            assert run["old_30k_shared_eval_max_abs_delta"] in (None, 0.)
            run.update(failure_step=failure["step"], failure_error=failure["error"],
                       old_30k_failure_equal=True)
        runs.append(run)
    assert [r["resume_count"] for r in runs if r["beta"] == .5] == [2, 2, 2]
    assert all(r["resume_count"] == 0 for r in runs if r["beta"] != .5)
    return manifest, runs


def figures(runs, baseline):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .2})
    fig, ax = plt.subplots(figsize=(11, 5.8), layout="constrained")
    for beta in (0., .5):
        group = [r for r in runs if r["beta"] == beta]
        xs = sorted(group[0]["eval"])
        ys = np.array([[r["eval"][t]["eval/return_mean"] for t in xs] for r in group])
        mu, sd = ys.mean(0), ys.std(0, ddof=1)
        ax.plot(np.array(xs)/1000, mu, label=f"beta={beta:g} (3 seeds)", color=COLORS[beta], lw=2)
        ax.fill_between(np.array(xs)/1000, mu-sd, mu+sd, color=COLORS[beta], alpha=.14)
    ax.axhline(baseline, color="#a16207", ls="--", label=f"Frozen PPO: {baseline:.0f}")
    failed_points = [(t/1000, e["eval/return_mean"]) for r in runs if r["beta"] == 1.
                     for t, e in r["eval"].items()]
    ax.scatter([p[0] for p in failed_points], [p[1] for p in failed_points],
               marker="x", color=COLORS[1.],
               label="beta=1: 2 observed evals; 3/3 failed before 15k", zorder=5)
    ax.set(xlabel="Environment steps (thousands)", ylabel="Stochastic evaluation return",
           title="InvertedDoublePendulum-v5 / PPO source / 300k budget", xlim=(0, 305))
    ax.legend(loc="upper right", fontsize=9)
    fig.text(.5, -.025, "Mean +/- sample SD over training seeds; unsmoothed. beta=.5 resumed at 140k/150k.",
             ha="center", fontsize=9)
    fig.savefig(FIG / "01_beta_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True, sharey=True, layout="constrained")
    for r in runs:
        if r["status"] != "completed":
            continue
        ax = axes[int(r["beta"] == .5), r["seed"]]
        xs = sorted(r["eval"])
        ax.plot(np.array(xs)/1000, [r["eval"][t]["eval/return_mean"] for t in xs],
                color=COLORS[r["beta"]], label="Stochastic (10 episodes)", lw=1.8)
        ax.plot(np.array(xs)/1000, [r["eval"][t]["eval_representative/return_mean"] for t in xs],
                color="#a855f7", alpha=.7, lw=1, label="Representative (5 episodes)")
        ax.axhline(baseline, color="#a16207", ls="--", lw=1, label="Frozen PPO (10 episodes)")
        if r["resumes"]:
            ax.axvline(r["resumes"][0]["env_transitions"]/1000, color="#dc2626", ls=":",
                       label="Episode-restart resumes")
        ax.set_title(f"beta={r['beta']:g}, seed={r['seed']} | final={r['final_return']:.0f}")
        ax.set_ylim(-100, 10200)
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps (thousands)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Evaluation return")
    axes[1, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Individual seeds: high-return checkpoints repeatedly regress; protocols differ for representative actions")
    fig.savefig(FIG / "02_individual_seeds.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    diagnostics = [("weights/ess_mean", "Candidate effective sample size"),
                   ("critic/loss", "Critic loss (log scale)"),
                   ("critic/q1_mean", "Critic Q1 mean"),
                   ("entropy/proxy_mean", "Entropy proxy (not exact entropy)")]
    for ax, (key, title) in zip(axes.flat, diagnostics):
        for r in runs:
            if r["status"] != "completed":
                continue
            rows = list(r["training"].values())
            # Medians inside fixed, non-overlapping 10k bins reduce logging noise only in this diagnostic.
            xs, ys = [], []
            for end in range(10000, 300001, 10000):
                v = [x[key] for x in rows if end-10000 < x["step"] <= end
                     and key in x and math.isfinite(x[key])]
                if v:
                    xs.append(end/1000)
                    ys.append(float(np.median(v)))
            ax.plot(xs, ys, color=COLORS[r["beta"]], ls=["-", "--", ":"][r["seed"]],
                    label=f"beta={r['beta']:g}, seed={r['seed']}", lw=1.2)
        if key == "critic/loss":
            ax.set_yscale("log")
        ax.set(title=title, xlabel="Environment steps (thousands)")
    axes[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("Training diagnostics: 10k-bin medians, completed runs only; correlation does not establish cause")
    fig.savefig(FIG / "03_diagnostics.png", dpi=180)
    plt.close(fig)
    dest = ROOT / "实验结果图/InvertedDoublePendulum-v5_PPO_300k.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIG / "01_beta_curves.png", dest)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    manifest, runs = load_runs()
    groups, points, windows = [], [], []
    for beta in (0., .5, 1.):
        group = [r for r in runs if r["beta"] == beta]
        g = {"beta": beta, "planned": 3, "completed": sum(r["status"] == "completed" for r in group),
             "failed": sum(r["status"] == "failed" for r in group)}
        for key in ("final_return", "tail_250k_300k", "auc_10k_300k", "final_terminated_rate"):
            values = [r[key] for r in group if r[key] is not None]
            g[key] = aggregate(values) if len(values) == 3 else None
        groups.append(g)
        if g["completed"] == 3:
            for t in range(10000, 300001, 10000):
                points.append({"beta": beta, "step": t,
                               **aggregate([r["eval"][t]["eval/return_mean"] for r in group])})
            for lo in (100000, 150000, 200000, 250000):
                vals = [mean(x["eval/return_mean"] for t, x in r["eval"].items()
                             if lo < t <= lo+50000) for r in group]
                windows.append({"beta": beta, "lo_exclusive": lo, "hi_inclusive": lo+50000,
                                **aggregate(vals)})
    run_rows = [{k: v for k, v in r.items() if k not in (
        "eval", "training", "resumes", "provenance", "old_30k_config_changes")}
                for r in runs]
    # Union columns because failed runs have no best/final evaluation fields.
    fields = list(dict.fromkeys(k for r in run_rows for k in r))
    write_csv("per_run.csv", [{k: r.get(k) for k in fields} for r in run_rows])
    flat_groups = []
    for g in groups:
        f = {k: g[k] for k in ("beta", "planned", "completed", "failed")}
        for key in ("final_return", "tail_250k_300k", "auc_10k_300k", "final_terminated_rate"):
            for stat in ("mean", "seed_sample_sd"):
                f[f"{key}_{stat}"] = g[key][stat] if g[key] else None
        flat_groups.append(f)
    write_csv("groups.csv", flat_groups)
    write_csv("evaluation_points.csv", points)
    write_csv("nonoverlapping_windows.csv", windows)
    audit = {"suite": str(SUITE.relative_to(ROOT)), "snapshot_updated_utc": manifest["updated_utc"],
             "whole_suite_counts": manifest["counts"], "scope": "PPO only; MPC incomplete, excluded",
             "definitions": {"sd": "sample SD across 3 training seeds, not episode SD or SEM",
                             "tail": "mean of 6 distinct evaluation points: 250k through 300k inclusive",
                             "auc": "trapezoid integral from 10k to 300k divided by 290k",
                             "duplicate_steps": "last record wins; discarded resume logs are not merged",
                             "failed": "missing final returns are null, never zero"},
             "checks": ["9 planned PPO runs, correct beta/seed matrix", "6 completed to exactly 300k",
                        "final JSONL = manifest = eval summary = final 10-episode CSV mean",
                        "tail/AUC equal server CSV", "same frozen PPO version in all runs",
                        "first periodic returns equal old 30k; config deltas limited to budget/logging/resume",
                        "beta=1 failures equal old 30k same-seed records"],
             "groups": groups, "evaluation_points": points, "windows": windows,
             "runs": [{k: v for k, v in r.items() if k != "training"} for r in runs]}
    (OUT / "analysis.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    figures(runs, runs[0]["prior_return"])
    print(json.dumps({"groups": groups, "checks": audit["checks"], "output": str(OUT)}, indent=2))


if __name__ == "__main__":
    main()
