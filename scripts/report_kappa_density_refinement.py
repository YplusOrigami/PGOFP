#!/usr/bin/env python3
"""Live reporting is deliberately outside the pinned refinement training sources."""

import json
from pathlib import Path

from improve_kappa_fm import ROOT, now
from report_kappa_mixture_student import replace_log_section
from report_kappa_rank_students import atomic_text, read
from run_kappa_density_refinement import FOLDERS, GROUP

REPORT = Path("docs/algorithms/kappa_density_refinement.md")


def report():
    GROUP.mkdir(exist_ok=True)
    entries = []
    folders = {**FOLDERS, "source_cdf": ROOT / "rank_source_cdf25"}
    for variant, folder in folders.items():
        p = read(folder / "preregistered.json")
        if p is None:
            continue
        entries.append({"variant": variant, "protocol": p, "summary": read(folder / "summary.json"),
                        "qualification": read(folder / "qualification.json"), "progress": read(folder / "progress.json"),
                        "failure": read(folder / "failure.json")})
    lines = ["# 第23—25步：固定4096状态的训练预算与CDF对照", "", f"更新：{now()}", "",
             "原第22步最坏直接KS=0.387207、教师一致性KS=0.356323，未通过0.05。本轮分开检验增加更新与经验CDF对齐，不改变教师、状态库或验收门槛。", ""]
    for e in entries:
        p = e["protocol"]
        lines += [f"## 第{p['step']}步：{p['change']}", "", f"动机：{p['motivation']}", ""]
        for key in ["fixed", "continuation", "cdf", "cdf_weight", "sampling", "compute_limit", "selection", "gate", "diagnostic", "comparison_limit"]:
            lines += [f"- {key}：{p[key]}。"]
        lines += [""]
        failure = e["failure"]
        if failure:
            lines += ["", f"执行失败：`{failure['error']}`；软件失败不当作性能结论。"]
    lines += ["", "## 当前结果", "", "| 对照 | 总更新 | 新增更新 | 直接最坏KS | 教师一致性KS | 通过 |", "|---|---:|---:|---:|---:|:---:|"]
    lines.append("| 第22步基线 | 20000 | 历史记录 | 0.387207 | 0.356323 | False |")
    for e in entries:
        p, s, q = e["protocol"], e["summary"], e["qualification"]
        step = s["steps"] if s else (e["progress"]["history"][-1]["step"] if e["progress"] else "待训练")
        lines.append(f"| {e['variant']} | {step} | {s['extra_gradient_updates'] if s else '待完成'} | "
                     f"{format(q['distribution']['worst_error'], '.6f') if q else '待审计'} | "
                     f"{format(q['teacher_agreement']['worst_error'], '.6f') if q else '待审计'} | {q['passed'] if q else '进行中'} |")
    diagnostic, checks = read(GROUP / "diagnostic.json"), read(GROUP / "checks/verification.json")
    bank = read(GROUP / "bank_diagnostic.json")
    if diagnostic:
        lines += diagnostic_section(diagnostic, checks)
    if bank:
        lines += ["", "## 4096状态库的额外诊断", "",
                  "按预登记种子从全4096状态库另抽32个状态；同样2048个新噪声、排除κ1。此处状态与原512库的32状态不同，不将两组中位数混作前后比较。", "",
                  "| 模型 | 全库32状态新噪声KS中位数 | 最坏KS |", "|---|---:|---:|"]
        for name, item in bank["fitting"].items():
            row = next(r for r in item["summaries"] if r["split"] == "train_fresh_noise")
            lines.append(f"| {name} | {row['median_ks']:.6f} | {row['worst_ks']:.6f} |")
    if checks:
        refs = checks["cdf_references"]
        lines += ["", "## 本轮判断与保留", "",
                  "23步累计60k后仍选中原15k EMA检查点，参数与第22步已选策略逐项相同；新增40k更新没有带来更好的开发选模结果。24/25步的完整CDF及相同验证状态中位数均未改善，保留第22步作为当前学生开发基线。它仍未通过0.05，不启动回报验收。", "",
                  f"已核对24/25两项的CDF阈值与掩码完全一致，仅概率标签不同；最大概率标签差={refs['max_probability_label_difference']:.6f}、平均差={refs['mean_probability_label_difference']:.6f}，边界辅助屏蔽比例={refs['clipped_threshold_fraction']:.6%}。这说明经验排名存在有限样本误差，但修正源概率标签在本配置中没有改善结果。", "",
                  "负结果限定于当前四分量模型、4096状态、固定λ=10及本开发种子，不能否定所有CDF权重或其他模型。平均NLL/CDF误差与最坏条件KS仍是不同目标；后续候选是固定数据和预算，对条件尾部/最坏CDF加权做单独对照，尚未执行。", ""]
    complete = len(entries) == len(folders) and all(e["qualification"] for e in entries)
    new_steps = sum(e["qualification"]["new_environment_steps"] for e in entries if e["qualification"])
    lines += ["", f"本轮开发审计完成={complete}；已审计新增模拟器步数={new_steps:,}。没有合格学生时不启动回报验收；封存test未使用。", "",
              "复现：先`run_kappa_density_refinement.py --stage register`，再分别`--variant budget/cdf --stage run`；源概率对照用`run_kappa_source_cdf.py`。完成后运行`audit_kappa_density_refinement.py`，额外全库诊断用`audit_kappa_density_refinement_bank.py`，最后再次运行主审计生成完整报告。", "",
              "原始材料：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/`下的`rank_budget23/`、`rank_cdf24/`、`rank_source_cdf25/`及`density_refinement23/`；原第22步结果、缓存和检查点保持不变。"]
    atomic_text(REPORT, "\n".join(lines) + "\n")
    atomic_text(GROUP / "results.json", json.dumps({"time": now(), "entries": entries, "diagnostic": diagnostic, "verification": checks,
                "bank_diagnostic": bank, "complete": complete, "new_environment_steps": new_steps, "scientific_stage_passed": False,
                "formal_independent_runs": 0, "final_test_used": False}, ensure_ascii=False, indent=2) + "\n")
    body = "\n\n23：保留4096状态与NLL，完整续训20k→60k，新增40k；24：保持20k预算，仅增加经验CDF辅助目标。两项分开对照，教师、白化和门槛不变。\n\n"
    for e in entries:
        q = e["qualification"]
        if q and e["variant"] != "source_cdf":
            body += f"{e['variant']}：直接KS={q['distribution']['worst_error']:.6f}，一致性KS={q['teacher_agreement']['worst_error']:.6f}，通过={q['passed']}。\n\n"
    body += "动机、配置及负结果见[训练预算/CDF对照报告](kappa_density_refinement.md)。\n"
    replace_log_section(Path("docs/algorithms/kappa_fm_improvement_log.md"), "\n## 第23—24步：训练预算与CDF对齐", body)
    source = next((e for e in entries if e["variant"] == "source_cdf"), None)
    if source:
        p, q = source["protocol"], source["qualification"]
        body = f"\n\n改动：{p['change']}。动机：{p['motivation']}。其余保持24步配置。\n\n"
        if q:
            body += f"直接KS={q['distribution']['worst_error']:.6f}，一致性KS={q['teacher_agreement']['worst_error']:.6f}，通过={q['passed']}。\n\n"
        body += "完整登记、边界与结果见[训练预算/CDF报告](kappa_density_refinement.md)。\n"
        replace_log_section(Path("docs/algorithms/kappa_fm_improvement_log.md"), "\n## 第25步：源Gaussian CDF监督", body)


def diagnostic_section(diagnostic, checks):
    lines = ["", "## 相同状态上的完成后诊断", "",
             "同32个原训练状态与16个原验证状态、相同2048个新噪声，排除κ1；是事后边缘KS诊断，不参与选模，也不代替物理动作/评分CDF门槛。", "",
             "| 模型 | 原训练新噪声KS中位数 | 验证新噪声KS中位数 |", "|---|---:|---:|"]
    for name, item in diagnostic["fitting"].items():
        values = [next(r["median_ks"] for r in item["summaries"] if r["split"] == split)
                  for split in ["train_fresh_noise", "validation_fresh_noise"]]
        lines.append(f"| {name} | {values[0]:.6f} | {values[1]:.6f} |")
    lines += ["", "## 完整策略时延", "", "本机CPU单线程batch1；20次暖身、7组各50调用的组均值中位数，包含PPO解码和固定Q特征/探针，不含环境step。", "",
              "| 策略 | 毫秒/动作 |", "|---|---:|"]
    for r in diagnostic["latency"]["rows"]:
        lines.append(f"| {r['policy']} | {r['median_ms']:.4f} |")
    lines += ["", "![预算与CDF对照](../../outputs/validation/kappa_mujoco_phase2/fm_improvements17/density_refinement23/refinement_comparison.png)"]
    if checks:
        lines += ["", f"完整回归{checks['regression_passed']}项通过、{checks['slow_deselected']}项slow排除；定向静态检查通过。已核对源码/输入、父检查点续训、缓存、冻结Q/白化、κ1、CDF目标及随机数。"]
    return lines


if __name__ == "__main__":
    report()
