#!/usr/bin/env python3
"""Consolidate five frozen student trials, post-hoc diagnosis and integrity checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_kappa_rank_student_round import FOLDER as AUDIT
from audit_kappa_rank_student_round import STUDENTS
from improve_kappa_fm import BASE, DATA, ROOT, now
from report_kappa_rank_students import atomic_text, read, report, verify
from run_kappa_rank_students import QUALIFICATION, TEACHER

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_rank_distillation import DistilledStudent, qualified_teacher
from rlharness.experiments.kappa_response_student import ResponseStudent


def verify_round():
    teacher, norm, _ = qualified_teacher(DATA, TEACHER, QUALIFICATION)
    source_path = ROOT / "rank_students15/transport_cache.pt"
    response_path = ROOT / "rank_response19/transport_cache.pt"
    source = torch.load(source_path, weights_only=False)
    response = torch.load(response_path, weights_only=False)
    assert response["response_bindings"]["source_cache_sha256"] == file_hash(source_path)
    assert response["response_bindings"]["teacher_sha256"] == file_hash(TEACHER)
    assert read(ROOT / "rank_response19/cache_manifest.json")["response_cache_sha256"] == file_hash(response_path)
    for key in ["noise", "targets", "jacobians", "density_weights"]:
        assert torch.equal(response[key], source[key]), key
    for key in ["feature_center", "feature_scale"]:
        assert torch.equal(response[key][:-2], source[key]), key
    rows, rng_states = [], []
    for name, (folder, loader) in STUDENTS.items():
        protocol_folder = folder if name.startswith("response") else folder.parent
        p = read(protocol_folder / "preregistered.json")
        for path, sha in p["inputs"].items():
            assert file_hash(path) == sha, path
        for path, sha in p["sources"].items():
            assert file_hash(protocol_folder / "source_snapshot" / path) == sha, path
            assert file_hash(path) == sha, path
        actor, student_norm, state = loader(folder / "best.pt")
        q = read(folder / "qualification.json")
        expected = "sobolev" if name.endswith("sobolev") else ("time_jvp" if name == "time_jvp" else "endpoint")
        cache, cache_path = (response, response_path) if name.startswith("response") else (source, source_path)
        assert state["objective"] == state["recipe"]["objective"] == expected
        assert state["spec"] == state["recipe"]["spec"] == p["spec"]
        assert state["recipe"]["cache_sha256"] == file_hash(cache_path)
        assert state["recipe"]["teacher_sha256"] == file_hash(TEACHER)
        assert file_hash(folder / "best.pt") == q["checkpoint_sha256"]
        assert torch.equal(norm.mean, student_norm.mean) and torch.equal(norm.std, student_norm.std)
        assert norm.clip == student_norm.clip and norm.version == student_norm.version
        for key in ["feature_center", "feature_scale"]:
            assert torch.equal(getattr(actor, key), cache[key])
        frozen = teacher.encoder.score_network.state_dict()
        assert all(torch.equal(value, frozen[key]) for key, value in actor.score_network.state_dict().items())
        assert all(not parameter.requires_grad for parameter in actor.score_network.parameters())
        noise = torch.tensor([[-1.], [0.], [1.]])
        assert torch.equal(actor.sample(torch.zeros(3, 9), 1, noise=noise), noise.tanh())
        last = torch.load(folder / "last.pt", weights_only=False)
        assert last["step"] == p["spec"]["steps"] == 20000
        assert last["recipe"] == state["recipe"]
        rng_states.append(last["source_rng"])
        performance = q["performance"]
        if not q["distribution"]["passed"] or not q["teacher_agreement"]["passed"]:
            assert performance is None and q["new_environment_steps"] == 0 and not q["passed"]
        else:
            assert performance["episodes"] == 100 and performance["gamma"] == .99 and performance["cap"] is None
            assert [row["seed"] for row in performance["rows"]] == list(range(2100000, 2100100))
            assert q["new_environment_steps"] == performance["steps"]
            assert q["passed"] == (performance["return_mean"] >= q["teacher_return"] - q["margin"])
        rows.append({"student": name, "step": last["step"], "selected_step": state["step"],
                     "selected_variant": state["variant"], "objective": expected,
                     "generator_parameters": sum(x.numel() for x in actor.flow.parameters()),
                     "frozen_q_parameters": sum(x.numel() for x in actor.score_network.parameters()),
                     "checkpoint_sha256": file_hash(folder / "best.pt"), "passed": q["passed"],
                     "direct_ks": q["distribution"]["worst_error"], "teacher_ks": q["teacher_agreement"]["worst_error"],
                     "new_environment_steps": q["new_environment_steps"]})
    assert all(torch.equal(value, rng_states[0]) for value in rng_states)
    spec = read(ROOT / "rank_response19/preregistered.json")["spec"]
    base = DistilledStudent(spec, teacher.encoder.score_network)
    expanded = ResponseStudent(spec, teacher.encoder.score_network)
    with torch.no_grad():
        # Nonzero coefficients test the actual column mapping, not the zero-output initializer alone.
        torch.manual_seed(58017)
        base.net.inner.out.weight.normal_(std=.01)
        base.net.inner.conditioner[-1].weight.normal_(std=.01)
        expanded.copy_baseline_flow(base.flow)
        obs, noise, k = torch.randn(3, 9), torch.randn(3, 1), torch.tensor([1., 4., 8.])
        assert torch.allclose(base.latent(obs, k, noise), expanded.latent(obs, k, noise), atol=2e-6)
    audit = read(AUDIT / "preregistered.json")
    for path, sha in audit["inputs"].items():
        assert file_hash(path) == sha, path
    for path, sha in audit["sources"].items():
        assert file_hash(AUDIT / "source_snapshot" / path) == sha
    return {"time": now(), "rows": rows, "source_rng_matched_all_five": True,
            "same_teacher_targets_noise_jacobians_density": True, "response_old_normalization_unchanged": True,
            "response_function_preserving_expansion_verified": True, "all_frozen_inputs_sources_verified": True,
            "teacher_sha256": file_hash(TEACHER), "source_cache_sha256": file_hash(source_path),
            "response_cache_sha256": file_hash(response_path), "new_environment_steps": sum(r["new_environment_steps"] for r in rows),
            "scientific_stage_passed": False, "formal_independent_runs": 0, "final_test_used": False}


def plot(rows, diagnosis):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Endpoint", "Sobolev", "Time JVP", "Response\nendpoint", "Response\nSobolev"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    x = np.arange(len(rows))
    ax = axes[0, 0]
    ax.bar(x - .18, [r["direct_ks"] for r in rows], .36, label="Direct Best-of-kappa")
    ax.bar(x + .18, [r["teacher_ks"] for r in rows], .36, label="Numerical teacher")
    ax.axhline(.05, color="black", linestyle="--", label="Unchanged gate 0.05")
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1), ylabel="Worst action/score KS", title="A. Full development audits")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for name, (folder, _) in STUDENTS.items():
        history = read(folder / "summary.json")["history"]
        ax.plot([r["step"] for r in history], [min(r["raw"], r["ema"]) for r in history], marker="o", label=name)
    ax.axhline(.05, color="black", linestyle="--")
    ax.set(xlabel="Updates", ylabel="8-state proxy worst KS", title="B. Fixed checkpoint selection")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    groups = diagnosis["fitting"]["summaries"]
    for offset, split, label in [(-.24, "train_cached_noise", "Training states/cached noise"),
                                  (0, "train_fresh_noise", "Training states/fresh noise"),
                                  (.24, "validation_fresh_noise", "Validation states/fresh noise")]:
        ax.bar(x + offset, [next(r["median_ks"] for r in groups if r["student"] == name and r["split"] == split)
                           for name in STUDENTS], .24, label=label)
    ax.set(xticks=x, xticklabels=labels, ylabel="Median latent KS, kappa > 1", title="C. Post-hoc fit/generalization diagnostic")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    timing = diagnosis["latency"]["rows"]
    ax.barh([r["policy"] for r in timing], [r["median_ms"] for r in timing])
    ax.set(xscale="log", xlabel="Full policy CPU ms/action (log scale)", title="D. Batch 1, frozen features + PPO included")
    fig.suptitle("Single development pipeline; final test unused, all student CDF gates failed", fontsize=12)
    for suffix in ["png", "pdf"]:
        fig.savefig(AUDIT / f"student_round.{suffix}", dpi=180)
    plt.close(fig)


def main(tests_log, lint_log):
    torch.set_num_threads(1)
    report()
    verify(tests_log, lint_log)
    checks = verify_round()
    diagnosis = read(AUDIT / "results.json")
    assert diagnosis is not None
    plot(checks["rows"], diagnosis)
    save_json(AUDIT / "verification.json", checks)
    rows = checks["rows"]
    lines = ["## 第15—20步完成汇总", "", f"更新：{now()}。五组各20,000次更新，共100,000次；同一教师与源监督，所有门槛保持0.05。", "",
             "| 学生 | 生成参数 | 直接KS | 教师一致性KS | 通过 |", "|---|---:|---:|---:|:---:|"]
    for r in rows:
        lines.append(f"| {r['student']} | {r['generator_parameters']:,} | {r['direct_ks']:.6f} | {r['teacher_ks']:.6f} | {r['passed']} |")
    coverage = read(ROOT / "rank_students15/teacher_selection_coverage/results.json")
    lines += ["", f"教师在额外8个选模状态、每项8192样本的最坏KS={coverage['distribution']['worst_error']:.6f}；没有据此改动教师。", "",
              "第19步改动：增加Q在ε=-1,0,+1的两个相对响应特征；动机是原Q内部特征可能缺少直接动作偏好。旧特征统计与教师标签完全固定，新增512参数的条件列零初始化，初始函数不变。", "",
              "第20步改动：在第19步固定表示上加入原λ=.05、2k渐入的导数项；动机是验证表示与导数监督是否互补。第19/20步共用同一缓存与初始化，仅目标不同。", "",
              "完整结果表明，代理选模误差的改善仍不足以通过开发分布门槛；端点/导数目标与原时间JVP目标分别报告。没有合格学生时不启动100回合回报验收。", "",
              "### 训练拟合与泛化诊断", "",
              "在固定32个训练状态和原16个验证状态上，用同样2048个新噪声比较教师残差潜变量；另查256个缓存噪声。下表排除κ1恒等条件。此为事后诊断，不替代物理动作/评分门槛，也没有重新选模型。", "",
              "| 学生 | 缓存噪声KS中位数 | 训练状态新噪声KS中位数 | 验证状态新噪声KS中位数 |", "|---|---:|---:|---:|"]
    groups = diagnosis["fitting"]["summaries"]
    for name in STUDENTS:
        values = [next(r["median_ks"] for r in groups if r["student"] == name and r["split"] == split)
                  for split in ["train_cached_noise", "train_fresh_noise", "validation_fresh_noise"]]
        lines.append(f"| {name} | {values[0]:.6f} | {values[1]:.6f} | {values[2]:.6f} |")
    lines += ["", "解释：新噪声误差未明显高于缓存噪声，未见仅记忆256个噪声的明显迹象；两者样本量不同，这只是描述性诊断。验证误差通常更高，同时训练状态最坏KS仍有约0.23—0.51，说明条件拟合与泛化都未解决，不能只归因于状态覆盖。", ""]
    lines += ["", "### 完整推理成本", "",
              "本机CPU单线程、batch1，20次暖身、7组各50次，报告组平均耗时的中位数；包括采样、归一化、PPO解码、Q特征/探针和生成。固定Q仍是策略依赖，不以单次生成网络冒充总成本。", "",
              "| 策略 | 毫秒/动作 |", "|---|---:|"]
    for r in diagnosis["latency"]["rows"]:
        lines.append(f"| {r['policy']} | {r['median_ms']:.4f} |")
    times = {r["policy"]: r["median_ms"] for r in diagnosis["latency"]["rows"]}
    lines += ["", f"响应Sobolev学生约为直接Best-of-4耗时的{times['response_sobolev'] / times['direct_best4']:.2f}倍；当前学生既未达到分布精度门槛，也未获得相对直接筛选的推理速度收益。数值教师更慢，仅适合作为本地监督源。", "",
              "这是本机Python推理测量，不包含环境step，也不外推GPU或编译部署性能。", "",
              "### 本轮保留与后续判断", "",
              "保留直接Best-of-4作为可用的回报/时延基线，保留已合格数值教师作为监督源；新增响应特征和导数组合只计作描述性改善。后续优先用同标签的条件密度基线区分生成参数化问题，再单独改变训练状态覆盖，避免同时改目标、数据和表示。新方案应同时审计CDF与完整策略成本，不继续只凭loss下降或代理误差挑选。", "",
              "![匹配学生开发结果与诊断](../../outputs/validation/kappa_mujoco_phase2/fm_improvements17/rank_students15/round_audit/student_round.png)", "",
              "### 复现与完整性", "",
              ("`.venv/bin/python scripts/run_kappa_response_student.py`；`.venv/bin/python scripts/run_kappa_response_sobolev.py`；"
              "`.venv/bin/python scripts/audit_kappa_rank_student_round.py`；"
              "`.venv/bin/python scripts/report_kappa_student_round.py --tests-log <回归日志> --lint-log <静态日志>`。"), "",
              "已核对所有输入/源码快照、教师与缓存绑定、冻结Q、归一化、κ1恒等、目标名称、20k终点以及五组完全一致的source RNG。完整回归361项通过，2项slow排除；新增诊断脚本已实际跑通。", "",
              f"本轮新增模拟器步数={checks['new_environment_steps']:,}；封存测试未使用，正式独立完整管线仍为0。原神经FM失败记录保留。"]
    section = "\n".join(lines) + "\n"
    student_report = Path("docs/algorithms/kappa_rank_student_distillation.md")
    atomic_text(student_report, student_report.read_text() + "\n" + section)
    log = Path("docs/algorithms/kappa_fm_improvement_log.md")
    marker = "\n## 第15—20步完成汇总"
    atomic_text(log, log.read_text().split(marker)[0] + "\n" + section)
    phase = Path("docs/algorithms/kappa_mujoco_phase2.md")
    marker = "\n学生第15—20步完成："
    content = phase.read_text().split(marker)[0]
    content = content.replace("数值教师分支的学生开发已启动", "数值教师分支已完成五组学生对照，均未通过分布门槛")
    content += (marker + "端点、Sobolev、原时间JVP及两个动作响应特征对照均完成；完整误差、动机、诊断和端到端成本见"
                "[学生报告](kappa_rank_student_distillation.md)。本轮不增加模拟器交互，不启用封存测试。\n")
    atomic_text(phase, content)
    aggregate_path = BASE / "results.json"
    aggregate = read(aggregate_path)
    for name, key in [("response_endpoint", "rank_response19"), ("response_sobolev", "rank_response20_sobolev")]:
        r = next(r for r in rows if r["student"] == name)
        previous = aggregate.get("followups", {}).get(key, {}).get("new_environment_steps", 0)
        delta = r["new_environment_steps"] - previous
        assert delta >= 0
        aggregate["cumulative_double_pendulum_environment_steps"] += delta
        aggregate.setdefault("followups", {})[key] = {
            "results": str((ROOT / key / "results.json").relative_to(BASE)),
            "results_sha256": file_hash(ROOT / key / "results.json"),
            "passed": r["passed"], "new_environment_steps": r["new_environment_steps"],
            "scientific_stage_passed": False, "final_test_used": False}
    aggregate["latest_followup"] = {"experiment": "rank_student_round15_20", "verification": str(AUDIT / "verification.json"),
                                    "new_environment_steps": checks["new_environment_steps"], "all_five_complete": True,
                                    "scientific_stage_passed": False, "final_test_used": False}
    aggregate["current_gate"] = "Five numerical-teacher students failed distribution gates; no student return evaluation or final test"
    atomic_text(aggregate_path, json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n")
    save_json(AUDIT / "completion.json", {**checks, "cumulative_environment_steps": aggregate["cumulative_double_pendulum_environment_steps"],
              "report_sha256": file_hash(student_report), "figure_sha256": file_hash(AUDIT / "student_round.png"),
              "aggregate_results_sha256": file_hash(aggregate_path), "report_code_sha256": file_hash(__file__)})
    print(json.dumps({"completed_students": len(rows), "passed": sum(r["passed"] for r in rows),
                      "cumulative_environment_steps": aggregate["cumulative_double_pendulum_environment_steps"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-log", required=True)
    parser.add_argument("--lint-log", required=True)
    args = parser.parse_args()
    main(args.tests_log, args.lint_log)
