#!/usr/bin/env python3
"""Step21 report code is kept separate from the frozen training sources."""

import json
from pathlib import Path

from improve_kappa_fm import BASE, ROOT, now
from kappa_mixture_report_helpers import diagnostic_lines
from report_kappa_rank_students import atomic_text, read

from rlharness.experiments.kappa_mujoco_data import file_hash

FOLDER = ROOT / "rank_mixture21"
REPORT = Path("docs/algorithms/kappa_mixture_student.md")


def replace_log_section(path, marker, body):
    text = path.read_text()
    at = text.find(marker)
    tail = ""
    if at >= 0:
        remainder = text[at + len(marker):]
        following = remainder.find("\n## ")
        tail = remainder[following:] if following >= 0 else ""
        text = text[:at]
    atomic_text(path, text + marker + body + tail)


def report():
    p = read(FOLDER / "preregistered.json")
    summary, q = read(FOLDER / "summary.json"), read(FOLDER / "qualification.json")
    lines = ["# 第21步：条件高斯混合密度对照", "", f"更新：{now()}", "",
             f"改动：{p['change']}。", "", f"动机：{p['motivation']}", ""]
    for key in ["fixed", "architecture", "loss", "bounds", "initialization", "sampling", "comparison_limit", "selection", "gate", "diagnostic"]:
        lines += [f"- {key}：{p[key]}。"]
    if summary:
        lines += ["", f"完成{summary['steps']:,}次更新，选模最坏代理KS={summary['best_validation_worst']:.6f}。"]
    if q:
        lines += ["", f"完整直接KS：**{q['distribution']['worst_error']:.6f}**；教师一致性KS：**{q['teacher_agreement']['worst_error']:.6f}**；通过：**{q['passed']}**。",
                  "", f"新增模拟器步数：{q['new_environment_steps']:,}。原MeanFlow结果未改写，封存test未使用。"]
    else:
        lines += ["", "状态：已登记，训练或审计进行中，尚无通过结论。"]
    failure = read(FOLDER / "failure.json")
    if failure:
        lines += ["", f"执行失败记录：`{failure['error']}`；独立保留，不作为算法性能结果。"]
    diagnostic, checks = read(FOLDER / "diagnostic.json"), read(FOLDER / "checks/verification.json")
    lines += diagnostic_lines(diagnostic, checks)
    lines += ["", "复现：`.venv/bin/python scripts/run_kappa_mixture_student.py`。原始材料：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/rank_mixture21/`。"]
    atomic_text(REPORT, "\n".join(lines) + "\n")
    result = {"time": now(), "protocol": p, "summary": summary, "qualification": q,
              "diagnostic": diagnostic, "verification": checks,
              "scientific_stage_passed": False, "formal_independent_runs": 0, "final_test_used": False}
    atomic_text(FOLDER / "results.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    log = Path("docs/algorithms/kappa_fm_improvement_log.md")
    marker = "\n## 第21步：条件高斯混合密度对照"
    text = f"\n\n改动：{p['change']}。动机：{p['motivation']}\n\n"
    text += (f"完整直接KS={q['distribution']['worst_error']:.6f}，教师一致性KS={q['teacher_agreement']['worst_error']:.6f}，通过={q['passed']}。\n\n" if q else "进行中，尚未给出通过结论。\n\n")
    text += "架构与普通NLL同时改变，不作单因素因果推断，也不是原时间JVP通过。完整协议与结果见[混合密度对照报告](kappa_mixture_student.md)。\n"
    replace_log_section(log, marker, text)
    if q:
        aggregate_path = BASE / "results.json"
        aggregate = read(aggregate_path)
        previous = aggregate.get("followups", {}).get("rank_mixture21", {}).get("new_environment_steps", 0)
        delta = q["new_environment_steps"] - previous
        assert delta >= 0
        aggregate["cumulative_double_pendulum_environment_steps"] += delta
        followup = {"results": str((FOLDER / "results.json").relative_to(BASE)), "results_sha256": file_hash(FOLDER / "results.json"),
                    "passed": q["passed"], "new_environment_steps": q["new_environment_steps"],
                    "scientific_stage_passed": False, "final_test_used": False}
        aggregate.setdefault("followups", {})["rank_mixture21"] = followup
        aggregate["latest_followup"] = {"experiment": "rank_mixture21", **followup}
        aggregate["current_gate"] = ("Conditional mixture development CDF gate passed; independent pipelines/final test unused" if q["passed"] else
                                     "Conditional mixture student failed CDF gates; no student return evaluation/final test")
        atomic_text(aggregate_path, json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    report()
