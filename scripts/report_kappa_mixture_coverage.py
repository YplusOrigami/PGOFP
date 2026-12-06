#!/usr/bin/env python3
"""Step22 report code is kept separate from the frozen training sources."""

import json
from pathlib import Path

from improve_kappa_fm import BASE, ROOT, now
from kappa_mixture_report_helpers import diagnostic_lines
from report_kappa_mixture_student import replace_log_section
from report_kappa_rank_students import atomic_text, read

from rlharness.experiments.kappa_mujoco_data import file_hash

FOLDER = ROOT / "rank_coverage22"
REPORT = Path("docs/algorithms/kappa_mixture_coverage.md")


def report():
    p = read(FOLDER / "preregistered.json")
    summary, q = read(FOLDER / "summary.json"), read(FOLDER / "qualification.json")
    lines = ["# 第22步：训练状态覆盖对照", "", f"更新：{now()}", "",
             f"改动：{p['change']}。", "", f"动机：{p['motivation']}", ""]
    for key in ["fixed", "coverage", "budget_note", "cache_note", "architecture", "loss", "bounds", "initialization", "sampling", "comparison_limit", "selection", "gate", "diagnostic"]:
        lines += [f"- {key}：{p[key]}。"]
    if summary:
        lines += ["", f"完成{summary['steps']:,}次更新，选模最坏代理KS={summary['best_validation_worst']:.6f}。"]
    if q:
        lines += ["", f"完整直接KS：**{q['distribution']['worst_error']:.6f}**；教师一致性KS：**{q['teacher_agreement']['worst_error']:.6f}**；通过：**{q['passed']}**。",
                  "", f"新增模拟器步数：{q['new_environment_steps']:,}。原MeanFlow结果未改写，封存test未使用。"]
    else:
        lines += ["", "状态：已登记，训练或审计进行中，尚无通过结论。"]
    failure = read(FOLDER / "failure.json")
    if p.get("implementation_corrections"):
        correction = p["implementation_corrections"]
        lines += ["", "缓存生成的第一次尝试因旧bank的索引为NumPy数组而中止；兼容修复后重跑。失败时尚无缓存产物、梯度更新或环境交互。",
                  f"原协议、失败记录与源码保留于`{correction['source_archive']}`的上级目录；新单测同时覆盖NumPy/Tensor索引。该软件失败不计作算法性能结果。"]
    if failure:
        lines += ["", f"执行失败记录：`{failure['error']}`；独立保留，不作为算法性能结果。"]
    diagnostic, checks = read(FOLDER / "diagnostic.json"), read(FOLDER / "checks/verification.json")
    lines += diagnostic_lines(diagnostic, checks, coverage=True)
    lines += ["", "复现：`.venv/bin/python scripts/run_kappa_mixture_coverage.py`。原始材料：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/rank_coverage22/`。"]
    atomic_text(REPORT, "\n".join(lines) + "\n")
    result = {"time": now(), "protocol": p, "summary": summary, "qualification": q,
              "diagnostic": diagnostic, "verification": checks,
              "scientific_stage_passed": False, "formal_independent_runs": 0, "final_test_used": False}
    atomic_text(FOLDER / "results.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    log = Path("docs/algorithms/kappa_fm_improvement_log.md")
    marker = "\n## 第22步：训练状态覆盖对照"
    text = f"\n\n改动：{p['change']}。动机：{p['motivation']}\n\n"
    text += (f"完整直接KS={q['distribution']['worst_error']:.6f}，教师一致性KS={q['teacher_agreement']['worst_error']:.6f}，通过={q['passed']}。\n\n" if q else "进行中，尚未给出通过结论。\n\n")
    text += "对第21步仅改变训练状态覆盖；未改变模型、优化器和验收，不是原时间JVP通过。完整协议与结果见[混合密度对照报告](kappa_mixture_coverage.md)。\n"
    replace_log_section(log, marker, text)
    if q:
        aggregate_path = BASE / "results.json"
        aggregate = read(aggregate_path)
        previous = aggregate.get("followups", {}).get("rank_coverage22", {}).get("new_environment_steps", 0)
        delta = q["new_environment_steps"] - previous
        assert delta >= 0
        aggregate["cumulative_double_pendulum_environment_steps"] += delta
        followup = {"results": str((FOLDER / "results.json").relative_to(BASE)), "results_sha256": file_hash(FOLDER / "results.json"),
                    "passed": q["passed"], "new_environment_steps": q["new_environment_steps"],
                    "scientific_stage_passed": False, "final_test_used": False}
        aggregate.setdefault("followups", {})["rank_coverage22"] = followup
        aggregate["latest_followup"] = {"experiment": "rank_coverage22", **followup}
        aggregate["current_gate"] = ("Conditional mixture development CDF gate passed; independent pipelines/final test unused" if q["passed"] else
                                     "Conditional mixture student failed CDF gates; no student return evaluation/final test")
        atomic_text(aggregate_path, json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    report()
