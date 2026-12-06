"""Audit the returned 15-run MPC 200k suite and export statistics/figures.

Offline only: no training, checkpoint loading, raw-result writes, or network access.
Run: .venv/bin/python scripts/summarize_double_pendulum_mpc_200k.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
from datetime import datetime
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
SUITE = ROOT / "outputs/experiments/double_pendulum_mpc_beta_sweep_200k_v1"
OUT = ROOT / "outputs/analysis/double_pendulum_mpc_200k"
REPORT = ROOT / "docs/experiment_reports/double_pendulum_mpc_200k"
FIG = REPORT / "figures"
BETAS = [0., .25, .5, .75, 1.]
COLORS = dict(zip(BETAS, ["#475569", "#0891b2", "#10b981", "#d97706", "#dc2626"]))


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-8), (a, b)


def flatten(data, prefix=""):
    result = {}
    for key, val in data.items():
        name = f"{prefix}.{key}" if prefix else key
        result.update(flatten(val, name) if isinstance(val, dict) else {name: val})
    return result


def stats(values):
    return {"n": len(values), "mean": mean(values),
            "seed_sample_sd": stdev(values) if len(values) > 1 else None}


def auc(ev, end):
    xs = [t for t in sorted(ev) if 10000 <= t <= end]
    assert xs[0] == 10000 and xs[-1] == end
    return sum((b-a)*(ev[a]["eval/return_mean"]+ev[b]["eval/return_mean"])/2
               for a, b in pairwise(xs))/(end-10000)


def seconds(start, end):
    return (datetime.fromisoformat(end.replace("Z", "+00:00")) -
            datetime.fromisoformat(start.replace("Z", "+00:00"))).total_seconds()


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load():
    matrix = read(SUITE / "manifest.json")
    assert matrix["counts"] == {"planned": 0, "running": 0, "completed": 14, "failed": 1,
                                "skipped": 0, "interrupted": 0}
    assert len(matrix["runs"]) == 15
    assert {(r["axes"]["source.beta"], r["seed"]) for r in matrix["runs"]} == {
        (b, s) for b in BETAS for s in range(3)}
    server = {r["run_key"]: r for r in csv.DictReader((SUITE / "summary_seed_level.csv").open())}
    verification = read(SUITE / "verification.json")
    checks = {r["run_key"]: r for r in verification["local"]["checks"]}
    runs, reference = [], None
    for rec in matrix["runs"]:
        path = SUITE / "runs" / Path(rec["run_dir"]).name
        cfg = yaml.safe_load((path / "config_resolved.yaml").read_text())
        current = flatten(cfg)
        if reference is None:
            reference = current
        changed = {k for k in current.keys() | reference.keys() if current.get(k) != reference.get(k)}
        assert changed <= {"seed", "run_name", "source.beta", "logging.wandb.group"}, changed
        assert cfg["train"]["total_env_steps"] == 200000 and cfg["train"]["utd_ratio"] == 1.
        assert cfg["prior"]["controller"]["nthread"] == 4
        assert cfg["eval"]["episodes"] == 10 and cfg["eval"]["seed_base"] == 10000
        meta = read(path / "manifest.json")
        rows = lines(path / "metrics.jsonl")
        ev = {int(x["step"]): x for x in rows if "eval/return_mean" in x}
        training = {int(x["step"]): x for x in rows if "critic/loss" in x}
        assert ev and training
        assert not [e for e in lines(path / "events.jsonl") if e.get("kind") == "resume"]
        assert all(math.isfinite(x["eval/return_mean"]) for x in ev.values())
        baseline = read(path / "evaluation/prior_baseline.json")
        prior = baseline["prior_eval"]["summary"]
        close(prior["prior_eval/return_mean"], 619.2371594207367)
        assert prior["prior_eval/episodes"] == 10
        assert all(e["extras"]["prior/fallback_rate"] == 0. for e in baseline["prior_eval"]["episodes"])
        assert all(x.get("prior/fallback_rate", 0.) == 0. for x in training.values())
        best = max(ev, key=lambda t: ev[t]["eval/return_mean"])
        run = {"run_key": rec["run_key"], "path": str(path.relative_to(ROOT)),
               "beta": float(rec["axes"]["source.beta"]), "seed": int(rec["seed"]),
               "status": rec["status"], "outcome": meta["outcome"],
               "env_steps": meta["summary"]["env_transitions"],
               "final_return": None, "tail_170k_200k": None, "auc_10k_200k": None,
               "final_representative_return": None, "final_terminated_rate": None, "final_length": None,
               "best_step": best, "best_return": ev[best]["eval/return_mean"],
               "prior_return": prior["prior_eval/return_mean"], "prior_episode_sd": prior["prior_eval/return_std"],
               "failure_step": None, "failure_error": None, "last_eval_step": max(ev),
               "last_eval_return": ev[max(ev)]["eval/return_mean"],
               "wall_sec": seconds(rec["started_utc"], rec["finished_utc"]),
               "started_utc": rec["started_utc"], "finished_utc": rec["finished_utc"],
               "recorded_collect_sec": sum(x.get("timing/collect_sec", 0.) for x in training.values()),
               "recorded_update_sec": sum(x.get("timing/update_sec", 0.) for x in training.values()),
               "max_critic_loss": max(x["critic/loss"] for x in training.values()),
               "max_abs_entropy_proxy": max(abs(x.get("entropy/proxy_mean", 0.)) for x in training.values()),
               "max_inverse_residual": max(x.get("entropy/inverse_residual", 0.) for x in training.values()),
               "provenance": meta["provenance"], "ev": ev, "training": training}
        if rec["status"] == "completed":
            assert meta["outcome"] == "completed" and run["env_steps"] == 200000
            assert sorted(ev) == list(range(10000, 200001, 10000))
            assert checks[rec["run_key"]]["ok"]
            final = ev[200000]
            close(final["eval/return_mean"], meta["summary"]["final_eval"]["eval/return_mean"])
            close(final["eval/return_mean"], read(path / "evaluation/summary.json")[
                "final_eval"]["eval/return_mean"])
            episodes = list(csv.DictReader((path / "evaluation/episodes.csv").open()))
            final_eps = [e for e in episodes if int(e["checkpoint_step"]) == 200000][-10:]
            assert len(final_eps) == 10
            close(mean(float(e["return"]) for e in final_eps), final["eval/return_mean"])
            close(mean(int(e["terminated"]) for e in final_eps), final["eval/failure_rate"])
            run.update(final_return=final["eval/return_mean"],
                       tail_170k_200k=mean(ev[t]["eval/return_mean"] for t in range(170000, 200001, 10000)),
                       auc_10k_200k=auc(ev, 200000),
                       final_representative_return=final["eval_representative/return_mean"],
                       final_terminated_rate=final["eval/failure_rate"], final_length=final["eval/length_mean"])
            close(run["tail_170k_200k"], float(server[rec["run_key"]]["final_tail_return"]))
            close(run["auc_10k_200k"], float(server[rec["run_key"]]["auc_return"]))
        else:
            assert rec["status"] == "failed" and meta["outcome"] == "failed_numerical"
            failure = read(path / "numerical_failure.json")
            assert failure["step"] == run["env_steps"] == 144830
            assert not checks[rec["run_key"]]["ok"]
            run.update(failure_step=failure["step"], failure_error=failure["error"])
        runs.append(run)
    common_end = min(r["last_eval_step"] for r in runs)
    assert common_end == 140000
    for r in runs:
        r["auc_10k_140k_all_seeds"] = auc(r["ev"], common_end)
    return matrix, runs


def plot(runs, ppo_return):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .2})
    baseline = runs[0]["prior_return"]
    fig, ax = plt.subplots(figsize=(11.5, 6), layout="constrained")
    for beta in BETAS:
        group = [r for r in runs if r["beta"] == beta]
        end = min(r["last_eval_step"] for r in group)
        xs = list(range(10000, end+1, 10000))
        y = np.array([[r["ev"][t]["eval/return_mean"] for t in xs] for r in group])
        ax.plot(np.array(xs)/1000, y.mean(0), color=COLORS[beta], lw=1.9,
                label=f"beta={beta:g} (3 seeds{' through 140k' if beta == 1 else ''})")
        ax.fill_between(np.array(xs)/1000, y.mean(0)-y.std(0, ddof=1),
                        y.mean(0)+y.std(0, ddof=1), color=COLORS[beta], alpha=.10)
        if end < 200000:
            remaining = [r for r in group if r["status"] == "completed"]
            xs2 = list(range(end+10000, 200001, 10000))
            y2 = np.array([[r["ev"][t]["eval/return_mean"] for t in xs2] for r in remaining])
            ax.plot(np.array(xs2)/1000, y2.mean(0), color=COLORS[beta], ls="--", lw=1.9,
                    label="beta=1 after failure: 2 survivors only")
            ax.fill_between(np.array(xs2)/1000, y2.mean(0)-y2.std(0, ddof=1),
                            y2.mean(0)+y2.std(0, ddof=1), color=COLORS[beta], alpha=.06)
    ax.axhline(baseline, color="#7c3aed", ls=":", label=f"Direct MPC: {baseline:.0f}")
    ax.axhline(ppo_return, color="#854d0e", ls="--", label=f"Previous frozen PPO: {ppo_return:.0f}")
    ax.axvline(144.830, color=COLORS[1.], lw=.8, ls=":", alpha=.6)
    ax.set(xlabel="Environment steps (thousands)", ylabel="Stochastic evaluation return",
           title="InvertedDoublePendulum-v5 / MPC source / 200k budget", xlim=(0, 202))
    ax.legend(fontsize=8, ncol=2, loc="upper left")
    fig.text(.5, -.025, "Unsmoothed means +/- seed sample SD. Dashed red uses a different, surviving subset.",
             fontsize=9, ha="center")
    fig.savefig(FIG / "01_beta_curves.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(5, 3, figsize=(14, 16), sharex=True, sharey=True, layout="constrained")
    for r in runs:
        ax = axes[BETAS.index(r["beta"]), r["seed"]]
        xs = sorted(r["ev"])
        ax.plot(np.array(xs)/1000, [r["ev"][t]["eval/return_mean"] for t in xs],
                color=COLORS[r["beta"]], label="Stochastic, 10 episodes", lw=1.8)
        ax.plot(np.array(xs)/1000, [r["ev"][t]["eval_representative/return_mean"] for t in xs],
                color="#a855f7", label="Representative, 5 episodes", lw=.9, alpha=.65)
        ax.axhline(baseline, color="#7c3aed", ls=":", lw=.8)
        ax.axhline(ppo_return, color="#854d0e", ls="--", lw=.8)
        suffix = f"final={r['final_return']:.0f}" if r["final_return"] is not None else "FAILED @144.83k"
        ax.set_title(f"beta={r['beta']:g}, seed={r['seed']} | {suffix}", fontsize=10)
        ax.set_ylim(0, 10000)
        if r["failure_step"]:
            ax.axvline(r["failure_step"]/1000, color="#dc2626", ls=":")
            ax.text(.6, .5, "Numerical failure\nNo 200k result", transform=ax.transAxes, color="#dc2626")
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps (thousands)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Evaluation return")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Individual seeds: raw checkpoint evaluations; horizontal lines = direct MPC / previous PPO")
    fig.savefig(FIG / "02_individual_seeds.png", dpi=160)
    plt.close(fig)
    group = [r for r in runs if r["beta"] == 1.]
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained")
    for r in group:
        c = ["#0891b2", "#d97706", "#dc2626"][r["seed"]]
        xs = sorted(r["ev"])
        axes[0].plot(np.array(xs)/1000, [r["ev"][t]["eval/return_mean"] for t in xs],
                     color=c, label=f"seed={r['seed']}")
        ts = sorted(r["training"])
        for ax, key in zip(axes[1:], ["critic/loss", "entropy/proxy_mean"]):
            ax.plot(np.array(ts)/1000, [r["training"][t].get(key, np.nan) for t in ts], color=c)
    axes[0].set_ylabel("Stochastic return")
    axes[0].legend(ncol=3)
    axes[1].set(ylabel="Critic loss", yscale="log")
    axes[2].set(ylabel="Entropy proxy", yscale="symlog", xlabel="Environment steps (thousands)")
    axes[2].set_yticks([-1e10, -1e6, -1e2, 0, 1e2, 1e6, 1e10, 1e12])
    for ax in axes:
        ax.axvline(144.830, color="#dc2626", ls=":", lw=1)
    fig.suptitle("beta=1: seed2 loss and entropy proxy explode before numerical failure; not a causal proof")
    fig.savefig(FIG / "03_beta1_failure_diagnostics.png", dpi=180)
    plt.close(fig)
    dest = ROOT / "实验结果图/InvertedDoublePendulum-v5_MPC_200k.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(FIG / "01_beta_curves.png", dest)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    matrix, runs = load()
    groups, points = [], []
    for beta in BETAS:
        group = [r for r in runs if r["beta"] == beta]
        g = {"beta": beta, "planned": 3, "completed": sum(r["status"] == "completed" for r in group),
             "failed": sum(r["status"] == "failed" for r in group)}
        for key in ["final_return", "tail_170k_200k", "auc_10k_200k", "auc_10k_140k_all_seeds"]:
            values = [r[key] for r in group if r[key] is not None]
            g[key] = stats(values)
        groups.append(g)
        for t in range(10000, 200001, 10000):
            vals = [r["ev"][t]["eval/return_mean"] for r in group if t in r["ev"]]
            points.append({"beta": beta, "step": t, "survivors_only": len(vals) < 3, **stats(vals)})
    # Same environment, historical frozen PPO. Context reference, not a fresh PPO baseline experiment.
    ppo_suite = ROOT / "outputs/experiments/double_pendulum_prior_beta_300k_v1"
    pm = read(ppo_suite / "manifest.json")
    pr = next(r for r in pm["runs"] if r["axes"]["prior"] == "ppo" and r["seed"] == 0
              and r["axes"]["source.beta"] == 0)
    pp = ppo_suite / "runs" / Path(pr["run_dir"]).name
    ppo = read(pp / "evaluation/prior_baseline.json")["prior_eval"]["summary"]["prior_eval/return_mean"]
    phases = [(r["started_utc"], 1) for r in runs]+[(r["finished_utc"], -1) for r in runs]
    active = peak = 0
    for _, delta in sorted(phases, key=lambda v: (v[0], v[1])):
        active += delta
        peak = max(peak, active)
    span = seconds(min(r["started_utc"] for r in runs), max(r["finished_utc"] for r in runs))
    performance = {"wall_span_sec": span, "sum_process_wall_sec": sum(r["wall_sec"] for r in runs),
                   "peak_parallel": peak, "mean_active_processes": sum(r["wall_sec"] for r in runs)/span,
                   "recorded_collect_sec": sum(r["recorded_collect_sec"] for r in runs),
                   "recorded_update_sec": sum(r["recorded_update_sec"] for r in runs),
                   "timing_caveat": "recorded update windows; async timing is not pure CUDA-kernel time"}
    assert peak == 3
    related = {}
    for name in ["double_pendulum_prior_beta_200k_v1", "double_pendulum_prior_beta_300k_v1"]:
        manifest = read(ROOT / "outputs/experiments" / name / "manifest.json")
        related[name] = {k: manifest[k] for k in ["matrix_id", "updated_utc", "counts"]}
    export = [{k: v for k, v in r.items() if k not in ["ev", "training", "provenance"]} for r in runs]
    write_csv("per_run.csv", export)
    flat = []
    for g in groups:
        row = {k: g[k] for k in ["beta", "planned", "completed", "failed"]}
        for key in ["final_return", "tail_170k_200k", "auc_10k_200k", "auc_10k_140k_all_seeds"]:
            row.update({f"{key}_{stat}": value for stat, value in g[key].items()})
        flat.append(row)
    write_csv("groups.csv", flat)
    write_csv("evaluation_points.csv", points)
    diagnostic_keys = ["critic/loss", "entropy/proxy_mean", "entropy/target_logpi_mean", "flow/jvp_norm",
                       "entropy/inverse_residual", "critic/target_mean", "critic/target_std",
                       "weights/ess_mean", "prior/fallback_rate"]
    write_csv("training_diagnostics.csv", [
        {"beta": r["beta"], "seed": r["seed"], "step": t, **{k: x.get(k) for k in diagnostic_keys}}
        for r in runs for t, x in r["training"].items()])
    audit = {"suite": str(SUITE.relative_to(ROOT)), "snapshot_updated_utc": matrix["updated_utc"],
             "counts": matrix["counts"], "actual_flow_steps": sum(r["env_steps"] for r in runs),
             "definitions": {"sd": "sample SD across available training seeds; n is always exported",
                             "tail": "170k, 180k, 190k, 200k; four unique points, last duplicate wins",
                             "auc_full": "10k-200k trapezoid divided by 190k; completed seeds only",
                             "auc_common": "10k-140k trapezoid divided by 130k; all 3 seeds per beta",
                             "failures": "no endpoint imputation; n=2 beta1 endpoint is survivor-conditioned"},
             "frozen_ppo_context_return": ppo, "groups": groups, "points": points,
             "performance": performance, "related_suites_excluded": related,
             "checks": ["unique 5x3 matrix, 14 completed/1 numerical failure", "no resume events",
                        "within-suite configs differ only in seed, beta, names/log group",
                        "completed final JSONL = manifest = evaluation summary = episode CSV mean",
                        "completed tail/AUC equal server CSV", "all prior means equal; recorded fallback=0"],
             "runs": [{k: v for k, v in r.items() if k != "training"} for r in runs],
             "failure_last5_training_records": [x for r in runs if r["failure_step"]
                                                for x in list(r["training"].values())[-5:]]}
    (OUT / "analysis.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    plot(runs, ppo)
    print(json.dumps({"groups": groups, "performance": performance, "checks": audit["checks"]}, indent=2))


if __name__ == "__main__":
    main()
