#!/usr/bin/env python3
"""Final frozen-input audit, matched marginal diagnostics and ledger for steps23–25."""

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from audit_kappa_mixture_student import fit
from audit_kappa_rank_student_round import timing
from improve_kappa_fm import BASE, DATA, ROOT, now
from report_kappa_density_refinement import REPORT, report
from report_kappa_mixture_student import replace_log_section
from report_kappa_rank_students import atomic_text, read
from run_kappa_density_refinement import CACHE, FOLDERS, GROUP, PARENT, QUALIFICATION, TEACHER

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_density_refinement import (
    OBJECTIVES,
    DensityRefinementStudent,
    load_refinement,
)
from rlharness.experiments.kappa_mixture_student import GaussianMixtureStudent, load_mixture_student
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_rank_distillation import qualified_teacher

TRIALS = {**FOLDERS, "source_cdf": ROOT / "rank_source_cdf25"}


def verify(tests_log, lint_log):
    text = tests_log.read_text()
    match = re.search(r"(\d+) passed, (\d+) deselected", text)
    assert match and not re.search(r"\d+ failed", text)
    assert "All checks passed!" in lint_log.read_text()
    teacher, norm, _ = qualified_teacher(DATA, TEACHER, QUALIFICATION)
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    metadata = torch.load(DATA / "data.pt", map_location="cpu", weights_only=False)
    assert set(cache["indices"].tolist()).issubset(set(metadata["splits"]["train"].tolist()))
    parent = torch.load(PARENT / "last.pt", map_location="cpu", weights_only=False)
    parent_selected = torch.load(PARENT / "best.pt", map_location="cpu", weights_only=False)
    rows, models = [], {}
    for variant, folder in TRIALS.items():
        p = read(folder / "preregistered.json")
        for path, sha in p["inputs"].items():
            assert file_hash(path) == sha, path
        for path, sha in p["sources"].items():
            assert file_hash(path) == file_hash(folder / "source_snapshot" / path) == sha, path
        actor, student_norm, state = load_refinement(folder / "best.pt")
        models[variant] = actor
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        q, summary = read(folder / "qualification.json"), read(folder / "summary.json")
        objective_variant = "budget" if variant == "budget" else "cdf"
        assert state["recipe"]["variant"] == objective_variant
        assert state["objective"] == state["recipe"]["objective"] == OBJECTIVES[objective_variant]
        assert state["spec"] == state["recipe"]["spec"] == p["spec"]
        assert last["recipe"] == state["recipe"]
        assert state["recipe"]["cache_sha256"] == file_hash(CACHE)
        assert state["recipe"]["teacher_sha256"] == file_hash(TEACHER)
        assert state["recipe"]["qualification_sha256"] == file_hash(QUALIFICATION)
        code = "kappa_source_cdf.py" if variant == "source_cdf" else "kappa_density_refinement.py"
        assert state["recipe"]["code_sha256"] == file_hash(Path("src/rlharness/experiments") / code)
        assert last["step"] == summary["steps"] == p["total_updates"]
        assert summary["extra_gradient_updates"] == p["extra_gradient_updates"]
        assert summary["inherited_updates"] == p["inherited_updates"]
        assert {float(item["step"]) for item in last["optimizer"]["state"].values()} == {float(last["step"])}
        assert file_hash(folder / "best.pt") == q["checkpoint_sha256"]
        assert torch.equal(norm.mean, student_norm.mean) and torch.equal(norm.std, student_norm.std)
        assert norm.clip == student_norm.clip and norm.version == student_norm.version
        for field in ["feature_center", "feature_scale"]:
            assert torch.equal(getattr(actor, field), cache[field])
        frozen = teacher.encoder.score_network.state_dict()
        assert all(torch.equal(value, frozen[key]) for key, value in actor.score_network.state_dict().items())
        assert all(not param.requires_grad for param in actor.score_network.parameters())
        assert sum(x.numel() for x in actor.generator.parameters()) == 271356
        noise = torch.tensor([[-1.], [.3], [2.]])
        assert torch.equal(actor.sample(torch.zeros(3, 9), 1, noise=noise), noise.tanh())
        selected = min([(row[k], row["step"], k) for row in last["history"] for k in ["raw", "ema"]], key=lambda row: row[0])
        assert (last["best"], state["step"], state["variant"]) == selected
        if variant == "budget":
            assert last["history"][:len(parent["history"])] == parent["history"]
            assert state["recipe"]["parent_last_sha256"] == file_hash(PARENT / "last.pt")
            assert state["recipe"]["parent_best_sha256"] == file_hash(PARENT / "best.pt")
            assert read(folder / "continuation_manifest.json")["parent_step"] == 20000
            g = torch.Generator().manual_seed(18017)
            for _ in range(last["step"]):
                torch.randint(len(cache["features"]), (32,), generator=g)
                torch.randint(cache["noise"].shape[2], (2048,), generator=g)
            assert torch.equal(g.get_state(), last["source_rng"])
        else:
            assert torch.equal(last["source_rng"], parent["source_rng"])
            assert state["recipe"]["cdf_reference_sha256"] == file_hash(folder / "cdf_reference.pt")
        # Reconstructing both original initializers guards against hidden architecture/init changes.
        fresh = DensityRefinementStudent(p["spec"], teacher.encoder.score_network)
        original = GaussianMixtureStudent(parent["recipe"]["spec"], teacher.encoder.score_network)
        assert all(torch.equal(value, original.generator.state_dict()[key]) for key, value in fresh.generator.state_dict().items())
        if not q["distribution"]["passed"] or not q["teacher_agreement"]["passed"]:
            assert not q["passed"] and q["performance"] is None and q["new_environment_steps"] == 0
        else:
            performance = q["performance"]
            assert performance["episodes"] == 100 and performance["gamma"] == .99 and performance["cap"] is None
            assert [r["seed"] for r in performance["rows"]] == list(range(2100000, 2100100))
            assert q["new_environment_steps"] == performance["steps"]
            assert q["passed"] == (performance["return_mean"] >= q["teacher_return"] - q["margin"])
        rows.append({"variant": variant, "total_updates": last["step"], "extra_gradient_updates": summary["extra_gradient_updates"],
                     "selected_step": state["step"], "selected_variant": state["variant"],
                     "selected_actor_equals_parent": all(torch.equal(value, parent_selected["actor"][key]) for key, value in state["actor"].items()),
                     "checkpoint_sha256": file_hash(folder / "best.pt"), "direct_ks": q["distribution"]["worst_error"],
                     "teacher_ks": q["teacher_agreement"]["worst_error"], "passed": q["passed"], "new_environment_steps": q["new_environment_steps"]})
    empirical = torch.load(TRIALS["cdf"] / "cdf_reference.pt", map_location="cpu", weights_only=False)
    source = torch.load(TRIALS["source_cdf"] / "cdf_reference.pt", map_location="cpu", weights_only=False)
    assert empirical["kind"] == "empirical_mid_cdf.v1" and source["kind"] == "gaussian_source_cdf.v1"
    assert empirical["bindings"]["code_sha256"] == file_hash("src/rlharness/experiments/kappa_density_refinement.py")
    assert source["bindings"]["code_sha256"] == file_hash("src/rlharness/experiments/kappa_source_cdf.py")
    assert empirical["bindings"]["cache_sha256"] == source["bindings"]["cache_sha256"] == file_hash(CACHE)
    assert torch.equal(empirical["points"], source["points"]) and torch.equal(empirical["valid"], source["valid"])
    sorted_noise, indices = cache["noise"][..., 0].sort(-1)
    assert torch.equal(cache["targets"][..., 0].gather(-1, indices), source["points"])
    expected = .5 * (1 + torch.erf(sorted_noise.double() / math.sqrt(2)))
    assert torch.allclose(source["probability"].double(), expected, atol=1e-7, rtol=1e-7)
    assert (source["points"].diff(dim=-1) >= 0).all()
    # Independent pairwise-count check of empirical mid-CDF, including ties.
    for i in [0, 17, 513, 4095]:
        for j in range(4):
            labels = cache["targets"][i, j, :, 0].numpy()
            points = empirical["points"][i, j].numpy()
            ranks = ((labels[:, None] < points).sum(0) + (labels[:, None] <= points).sum(0)) / (2 * len(labels))
            assert np.array_equal(ranks, empirical["probability"][i, j].numpy())
    delta = (source["probability"] - empirical["probability"]).abs()
    ref_info = {"shape": list(source["points"].shape), "identical_thresholds_and_mask": True,
                "source_noise_monotonicity_verified": True, "clipped_threshold_fraction": float((~source["valid"]).float().mean()),
                "max_probability_label_difference": float(delta.max()), "mean_probability_label_difference": float(delta.mean()),
                "extra_teacher_queries": 0, "new_environment_steps": 0}
    checks = GROUP / "checks"
    checks.mkdir(exist_ok=True)
    shutil.copy2(tests_log, checks / "regression.log")
    shutil.copy2(lint_log, checks / "lint.log")
    verification = {"time": now(), "rows": rows, "regression_passed": int(match[1]), "slow_deselected": int(match[2]),
                    "all_input_and_source_hashes_verified": True, "all_states_train_only": True,
                    "cache_sha256": file_hash(CACHE), "teacher_sha256": file_hash(TEACHER), "cdf_references": ref_info,
                    "extra_gradient_updates": sum(row["extra_gradient_updates"] for row in rows),
                    "new_environment_steps": sum(row["new_environment_steps"] for row in rows),
                    "formal_independent_runs": 0, "scientific_stage_passed": False, "final_test_used": False}
    save_json(checks / "verification.json", verification)
    return models, norm, teacher, verification


def plot(verification, diagnostic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["NLL 20k", "NLL 60k", "Empirical CDF", "Source CDF"]
    qs = [read(PARENT / "qualification.json"), *[read(folder / "qualification.json") for folder in TRIALS.values()]]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax = axes[0, 0]
    ax.bar(x - .18, [q["distribution"]["worst_error"] for q in qs], .36, label="Direct Best-of-kappa")
    ax.bar(x + .18, [q["teacher_agreement"]["worst_error"] for q in qs], .36, label="Numerical teacher")
    ax.axhline(.05, color="black", linestyle="--", label="Unchanged gate")
    ax.set(xticks=x, xticklabels=names, ylabel="Worst action/score KS", title="A. Fixed development audits")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for name, folder in [("NLL 60k (20k inherited)", TRIALS["budget"]), ("Empirical CDF", TRIALS["cdf"]), ("Source CDF", TRIALS["source_cdf"])]:
        h = read(folder / "summary.json")["history"]
        ax.plot([r["step"] for r in h], [min(r["raw"], r["ema"]) for r in h], marker="o", label=name)
    ax.axhline(.05, color="black", linestyle="--")
    ax.set(xlabel="Total updates", ylabel="8-state proxy worst KS", title="B. All checkpoint selection opportunities")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for shift, split, label in [(-.18, "train_fresh_noise", "Original 32 training states"), (.18, "validation_fresh_noise", "Same 16 validation states")]:
        values = [next(r["median_ks"] for r in item["summaries"] if r["split"] == split) for item in diagnostic["fitting"].values()]
        ax.bar(x + shift, values, .36, label=label)
    ax.set(xticks=x, xticklabels=names, ylabel="Median latent KS, kappa > 1", title="C. Matched post-hoc diagnostic")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    rows = diagnostic["latency"]["rows"]
    ax.barh([r["policy"] for r in rows], [r["median_ms"] for r in rows])
    ax.set(xscale="log", xlabel="CPU policy ms/action (log scale)", title="D. PPO and frozen Q probes included")
    fig.suptitle("Fixed 4096-state cache; development only, final test unused")
    for suffix in ["png", "pdf"]:
        fig.savefig(GROUP / f"refinement_comparison.{suffix}", dpi=180)
    plt.close(fig)


def main(tests_log, lint_log):
    torch.set_num_threads(1)
    models, norm, teacher, verification = verify(tests_log, lint_log)
    models = {"baseline22": load_mixture_student(PARENT / "best.pt")[0], **models}
    inputs = [CACHE, TEACHER, QUALIFICATION, ROOT / "rank_response19/transport_cache.pt"]
    for folder in [PARENT, *TRIALS.values()]:
        inputs.extend(folder / name for name in ["preregistered.json", "best.pt", "last.pt", "qualification.json"])
    sources = ["scripts/audit_kappa_density_refinement.py", "scripts/audit_kappa_mixture_student.py", "scripts/audit_kappa_rank_student_round.py"]
    protocol = {"time": now(), "diagnostic_only": True, "same_original32_train_16_validation_and_noise": True,
                "new_environment_steps": 0, "inputs": {str(path): file_hash(path) for path in inputs},
                "sources": {path: file_hash(path) for path in sources}}
    path = GROUP / "diagnostic_preregistered.json"
    if path.exists():
        previous = read(path)
        protocol["time"] = previous["time"]
        assert previous == protocol
    else:
        save_json(path, protocol)
        for source in sources:
            target = GROUP / "diagnostic_source_snapshot" / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    if not (GROUP / "diagnostic.json").exists():
        original_cache = torch.load(ROOT / "rank_response19/transport_cache.pt", map_location="cpu", weights_only=False)
        fitting = {name: fit(actor, norm, teacher, original_cache) for name, actor in models.items()}
        cost = timing(models, teacher, norm, original_cache["obs_raw"][:10])
        save_json(GROUP / "diagnostic.json", {"time": now(), "fitting": fitting, "latency": cost,
                  "diagnostic_only": True, "new_environment_steps": 0, "final_test_used": False})
    diagnostic = read(GROUP / "diagnostic.json")
    plot(verification, diagnostic)
    report()
    aggregate = read(BASE / "results.json")
    for variant, folder in TRIALS.items():
        row = next(r for r in verification["rows"] if r["variant"] == variant)
        previous = aggregate.get("followups", {}).get(folder.name, {}).get("new_environment_steps", 0)
        delta = row["new_environment_steps"] - previous
        assert delta >= 0
        aggregate["cumulative_double_pendulum_environment_steps"] += delta
        aggregate.setdefault("followups", {})[folder.name] = {"qualification": str((folder / "qualification.json").relative_to(BASE)),
            "qualification_sha256": file_hash(folder / "qualification.json"), "passed": row["passed"],
            "extra_gradient_updates": row["extra_gradient_updates"], "new_environment_steps": row["new_environment_steps"],
            "scientific_stage_passed": False, "final_test_used": False}
    aggregate["latest_followup"] = {"experiment": "density_refinement23", "results": str((GROUP / "results.json").relative_to(BASE)),
        "results_sha256": file_hash(GROUP / "results.json"), "new_environment_steps": verification["new_environment_steps"],
        "extra_gradient_updates": verification["extra_gradient_updates"], "scientific_stage_passed": False, "final_test_used": False}
    aggregate["current_gate"] = ("Density refinement development gate passed; independent pipelines and final test unused" if any(r["passed"] for r in verification["rows"])
                                else "Budget and two CDF student controls failed distribution gates; no final test used")
    atomic_text(BASE / "results.json", json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n")
    body = "\n\n固定4096状态与原教师，23步续训20k→60k，24步增加经验CDF辅助，25步仅将辅助概率换为源Gaussian CDF。\n\n"
    for r in verification["rows"]:
        body += f"{r['variant']}：完整直接KS={r['direct_ks']:.6f}，一致性KS={r['teacher_ks']:.6f}，通过={r['passed']}；选中{r['selected_step']}步{r['selected_variant']}。\n\n"
    body += f"新增{verification['extra_gradient_updates']:,}次梯度更新、{verification['new_environment_steps']:,}模拟器步；回归{verification['regression_passed']}项通过。详见[预算与CDF对照](kappa_density_refinement.md)。\n"
    for name in ["kappa_fm_improvement_log.md", "kappa_mujoco_phase2.md"]:
        replace_log_section(Path("docs/algorithms") / name, "\n## 第23—25步完成汇总", body)
    save_json(GROUP / "completion.json", {**verification,
              "cumulative_environment_steps": aggregate["cumulative_double_pendulum_environment_steps"],
              "report_sha256": file_hash(REPORT), "figure_sha256": file_hash(GROUP / "refinement_comparison.png"),
              "aggregate_results_sha256": file_hash(BASE / "results.json"), "report_code_sha256": file_hash("scripts/report_kappa_density_refinement.py"),
              "audit_code_sha256": file_hash(__file__)})
    print(json.dumps({"trials": len(TRIALS), "extra_gradient_updates": verification["extra_gradient_updates"],
                      "regression_passed": verification["regression_passed"], "new_environment_steps": verification["new_environment_steps"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-log", type=Path, required=True)
    parser.add_argument("--lint-log", type=Path, required=True)
    args = parser.parse_args()
    main(args.tests_log, args.lint_log)
