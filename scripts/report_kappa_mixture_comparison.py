#!/usr/bin/env python3
"""Finalize the two density-control trials without rewriting historical student results."""

import json
from pathlib import Path

import numpy as np
from improve_kappa_fm import BASE, ROOT, now
from report_kappa_mixture_coverage import report as coverage_report
from report_kappa_mixture_student import replace_log_section
from report_kappa_mixture_student import report as mixture_report
from report_kappa_rank_students import atomic_text, read

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_data import file_hash

FOLDER = ROOT / "rank_coverage22"
REPORT = Path("docs/algorithms/kappa_mixture_comparison.md")
CASES = {"Response Sobolev": ROOT / "rank_response20_sobolev",
         "GM 512 states": ROOT / "rank_mixture21", "GM 4096 states": FOLDER}


def plot(qualifications, old_fit, density, coverage):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(CASES)
    x = np.arange(3)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    ax = axes[0, 0]
    ax.bar(x - .18, [q["distribution"]["worst_error"] for q in qualifications], .36, label="Direct Best-of-kappa")
    ax.bar(x + .18, [q["teacher_agreement"]["worst_error"] for q in qualifications], .36, label="Numerical teacher")
    ax.axhline(.05, color="black", linestyle="--", label="Unchanged gate")
    ax.set(xticks=x, xticklabels=names, ylim=(0, .85), ylabel="Worst action/score KS", title="A. Full 16-state development audits")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for name, q in zip(names, qualifications):
        kappas = sorted({r["kappa"] for r in q["distribution"]["rows"]})
        values = [max(r["worst_error"] for r in q["distribution"]["rows"] if r["kappa"] == k) for k in kappas]
        ax.plot(kappas, values, marker="o", label=name)
    ax.axhline(.05, color="black", linestyle="--")
    ax.set(xlabel="Kappa", ylabel="Worst direct KS", title="B. Training and interpolation strengths")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for offset, split, label in [(-.18, "train_fresh_noise", "Original 32 training states"),
                                (.18, "validation_fresh_noise", "Same 16 validation states")]:
        baseline = next(r["median_ks"] for r in old_fit["fitting"]["summaries"] if r["student"] == "response_sobolev" and r["split"] == split)
        values = [baseline, next(r["median_ks"] for r in density["fitting"]["summaries"] if r["split"] == split),
                  next(r["median_ks"] for r in coverage["matched_fitting"]["summaries"] if r["split"] == split)]
        ax.bar(x + offset, values, .36, label=label)
    ax.set(xticks=x, xticklabels=names, ylabel="Median latent KS, kappa > 1", title="C. Matched post-hoc fit diagnostic")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    costs = coverage["latency"]["rows"]
    ax.barh([r["policy"] for r in costs], [r["median_ms"] for r in costs])
    ax.set(xscale="log", xlabel="Full CPU policy ms/action (log scale)", title="D. PPO and frozen Q probes included")
    fig.suptitle("Fixed 20k update budgets; one development pipeline, final test unused")
    for suffix in ["png", "pdf"]:
        fig.savefig(FOLDER / f"density_coverage_comparison.{suffix}", dpi=180)
    plt.close(fig)


def main():
    mixture_report()
    coverage_report()
    qualifications = [read(folder / "qualification.json") for folder in CASES.values()]
    assert all(q is not None for q in qualifications)
    old = read(ROOT / "rank_students15/round_audit/results.json")
    density = read(ROOT / "rank_mixture21/diagnostic.json")
    coverage = read(FOLDER / "diagnostic.json")
    assert density is not None and coverage is not None
    checks = [read(ROOT / name / "checks/verification.json") for name in ["rank_mixture21", "rank_coverage22"]]
    assert all(c["regression_passed"] >= 368 for c in checks)
    plot(qualifications, old, density, coverage)
    lines = ["# 第21—22步：密度表达与训练状态覆盖", "", f"更新：{now()}。两组各20,000次更新，额外40,000次；均未达到0.05分布门槛，没有进行回报验收。", "",
             "## 改了什么、为什么改", "",
             "21：使用同一512状态和教师标签，换成四分量条件高斯混合及普通NLL，检验不同生成方式。参数量与响应学生接近，但目标和高κ初始化也改变，不作单因素归因。详见[第21步](kappa_mixture_student.md)。", "",
             "22：只把混合学生的状态库512扩至4096；新增3584状态来自原训练轨迹，教师、架构、优化器、20k预算、原特征归一化及验收全部固定，旧512状态监督完整保留。详见[第22步](kappa_mixture_coverage.md)。", "",
             "## 完整开发审计", "", "| 方法 | 训练状态 | 直接KS | 教师一致性KS | 通过 |", "|---|---:|---:|---:|:---:|"]
    for (name, _), q, count in zip(CASES.items(), qualifications, [512, 512, 4096]):
        lines.append(f"| {name} | {count} | {q['distribution']['worst_error']:.6f} | {q['teacher_agreement']['worst_error']:.6f} | {q['passed']} |")
    lines += ["", "第21步的密度家族替换没有改善完整CDF。第22步在本开发种子上降低了误差，支持状态覆盖是一个有效改进方向；它不证明覆盖是唯一瓶颈，也不证明已合格。固定20k预算使每状态重复次数降低，不能将它解释为等epoch训练。", "",
              "## 同一状态与噪声下的诊断", "",
              "| 方法 | 原32训练状态新噪声KS中位数 | 同16验证状态新噪声KS中位数 |", "|---|---:|---:|"]
    for name, diag in [("GM512", density["fitting"]), ("GM4096", coverage["matched_fitting"])]:
        values = [next(r["median_ks"] for r in diag["summaries"] if r["split"] == split)
                  for split in ["train_fresh_noise", "validation_fresh_noise"]]
        lines.append(f"| {name} | {values[0]:.6f} | {values[1]:.6f} |")
    original_fit = next(r for r in density["fitting"]["summaries"] if r["split"] == "train_fresh_noise")
    extended_fit = next(r for r in coverage["matched_fitting"]["summaries"] if r["split"] == "train_fresh_noise")
    lines += ["", f"覆盖扩充并非所有条件都改善：同一批原训练状态的最坏潜变量KS由{original_fit['worst_ks']:.6f}升至{extended_fit['worst_ks']:.6f}，虽然中位数略降。固定总更新数下，泛化改善伴随部分旧状态拟合变差，符合需要继续区分训练预算与分布指标对齐的情形，不能归为单一根因。", "",
              "这里是边缘分布KS，不把混合采样与教师之间不同耦合的RMSE当作拟合指标；仍需按物理动作和评分的完整审计判断。", "",
              "## 完整策略成本", "", "| 策略 | CPU毫秒/动作 |", "|---|---:|"]
    for r in coverage["latency"]["rows"]:
        lines.append(f"| {r['policy']} | {r['median_ms']:.4f} |")
    times = {r["policy"]: r["median_ms"] for r in coverage["latency"]["rows"]}
    lines += ["", f"单线程batch1且包含PPO解码和冻结Q特征/探针；GM4096相对直接Best-of-4耗时比={times['mixture4096'] / times['direct_best4']:.2f}。本机测量不能外推GPU或编译部署速度。", "",
              "![密度与覆盖对照](../../outputs/validation/kappa_mujoco_phase2/fm_improvements17/rank_coverage22/density_coverage_comparison.png)", "",
              "## 验证、失败记录与边界", "",
              "完整回归368项通过，2项slow排除，定向静态检查通过。检查两种索引缓存、混合采样/密度、原κ1边界、断点恢复，以及在相同数据上两份训练循环的结果逐参数相同。", "",
              "第22步第一次缓存生成因旧NumPy索引格式中止，尚无梯度更新或环境交互；修复后保持同一实验参数重跑。失败协议和源码保留在rank_coverage22/attempts/attempt01，不混入性能结果。", "",
              "4096状态全部属于Dtrain；旧512状态的噪声、标签、特征与白化逐项核对，首个新增状态的标签与原解析Jacobian路径bit-exact核对。两组source RNG终态相同，不能将其视作独立种子复现。", "",
              "两项均为开发对照，原时间JVP MeanFlow仍未通过。新增环境交互=0，双摆累计1,014,098步；未读取封存test进行评估，正式独立完整管线仍为0。", "",
              "后续实验判断：固定4096状态库，分别检验CDF辅助目标与更新预算，保持两个变量分开；这两项尚未执行，不计入本轮结果。完整成本仍以直接Best-of-4为基线。", "",
              "复现训练用run_kappa_mixture_student.py与run_kappa_mixture_coverage.py；完整性/诊断用audit_kappa_mixture_student.py与audit_kappa_mixture_coverage.py，随后运行report_kappa_mixture_comparison.py。"]
    atomic_text(REPORT, "\n".join(lines) + "\n")
    marker = "\n## 第21—22步完成汇总"
    log = Path("docs/algorithms/kappa_fm_improvement_log.md")
    body = ("\n\n四分量密度基线512状态：直接KS=0.755859；只扩至4096训练状态后=0.387207，教师一致性=0.356323。"
            "两个模型各20k，原归一化和门槛不变，均未通过；新增环境交互0。完整动机、失败修复、拟合与成本见"
            "[密度与覆盖对照报告](kappa_mixture_comparison.md)。\n")
    replace_log_section(log, marker, body)
    phase = Path("docs/algorithms/kappa_mujoco_phase2.md")
    replace_log_section(phase, marker, body)
    aggregate = read(BASE / "results.json")
    assert aggregate["cumulative_double_pendulum_environment_steps"] == 1014098
    for key in ["rank_mixture21", "rank_coverage22"]:
        f = aggregate["followups"][key]
        assert f["new_environment_steps"] == 0
        assert f["results_sha256"] == file_hash(BASE / f["results"])
    save_json(FOLDER / "completion.json", {"time": now(), "trials": checks,
              "extra_gradient_updates": 40000, "new_environment_steps": 0,
              "cumulative_environment_steps": 1014098, "report_sha256": file_hash(REPORT),
              "figure_sha256": file_hash(FOLDER / "density_coverage_comparison.png"),
              "aggregate_results_sha256": file_hash(BASE / "results.json"),
              "report_code_sha256": file_hash(__file__), "scientific_stage_passed": False,
              "formal_independent_runs": 0, "final_test_used": False})
    print(json.dumps({"completed_trials": 2, "passed": sum(q["passed"] for q in qualifications[1:]),
                      "regression_passed": checks[-1]["regression_passed"], "new_environment_steps": 0}), flush=True)


if __name__ == "__main__":
    main()
