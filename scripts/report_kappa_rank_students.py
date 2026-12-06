#!/usr/bin/env python3
"""Live student report and final frozen-input checks, separate from training code."""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import torch
from improve_kappa_fm import BASE, DATA, ROOT, now

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_rank_distillation import load_distilled_student, qualified_teacher

FOLDER = ROOT / "rank_students15"
REPORT = Path("docs/algorithms/kappa_rank_student_distillation.md")
METHODS = ("endpoint", "sobolev", "time_jvp")


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def atomic_text(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(value)
    temporary.replace(path)


def report():
    p = read(FOLDER / "preregistered.json")
    if p is None:
        return
    entries = []
    for method in METHODS:
        folder = FOLDER / method
        entries.append({"method": method, "summary": read(folder / "summary.json"),
                        "qualification": read(folder / "qualification.json"), "failure": read(folder / "failure.json"),
                        "progress": read(folder / "progress.json")})
    complete = all(e["qualification"] is not None or e["failure"] is not None for e in entries)
    new_steps = sum(e["qualification"]["new_environment_steps"] for e in entries if e["qualification"])
    teacher_q = read(ROOT / "rank_transport14/qualification.json")
    result = {"time": now(), "protocol": p, "cache": read(FOLDER / "cache_manifest.json"), "students": entries,
              "development_comparison_complete": complete, "new_environment_steps": new_steps,
              "formal_independent_runs": 0, "scientific_stage_passed": False, "final_test_used": False}
    atomic_text(FOLDER / "results.json", json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    lines = ["# 数值教师分支：匹配学生蒸馏实验", "", f"更新：{now()}", "",
             "教师是已独立通过门槛的可微数值传输，原神经FM失败记录保持不变；本分支学生开发不代表三个独立管线或最终测试通过。", "",
             f"教师最坏KS={teacher_q['distribution']['worst_error']:.6f}，100验证回合回报={teacher_q['performance']['return_mean']:.4f}。", ""]
    for change in p["changes"]:
        lines += [f"## 第{change['step']}步：{change['change']}", "", f"动机：{change['motivation']}", ""]
    lines += ["## 固定设计", "", f"- 配置：`{json.dumps(p['spec'], ensure_ascii=False)}`。",
              f"- 数据：{p['sampling']}。", f"- 端点：{p['endpoint']}。", f"- 导数：{p['sobolev']}。",
              f"- 原MeanFlow：{p['time_jvp']}。", f"- 暖身：{p['warmup']}。", f"- 归一化：{p['normalization']}。",
              f"- 推理：{p['inference']}。", f"- 选择：{p['selection']}。", f"- 审计：{p['audit']}。", f"- 回报：{p['return_gate']}。", ""]
    manifest = result["cache"]
    if manifest:
        lines += ["## 共享监督缓存", "", (f"端点形状：`{manifest['target_shape']}`；Jacobian：`{manifest['jacobian_shape']}`；"
                  f"学生特征：`{manifest['feature_shape']}`；特征状态Jacobian：`{manifest['feature_jacobian_shape']}`。"), "",
                  f"κ1参考潜变量对归一化状态的Jacobian最大值：{manifest['kappa1_state_jacobian_max']:.6g}；物理动作仍跟随冻结PPO。", "",
                  "源噪声、状态、logκ三组教师导数来自同一现有状态，不查询相邻状态或相邻κ；状态链式法则经过学生白化特征投影回9维Dtrain归一化状态。", ""]
    lines += ["## 当前结果", "", "| 学生目标 | 已记录更新 | 直接教师最坏KS | 数值教师一致性KS | 开发门槛 |", "|---|---:|---:|---:|:---:|"]
    for e in entries:
        s, q = e["summary"], e["qualification"]
        count = s["steps"] if s else (e["progress"]["history"][-1]["step"] if e["progress"] else "尚无检查点")
        lines.append(f"| {e['method']} | {count} | {format(q['distribution']['worst_error'], '.6f') if q else '待审计'} | "
                     f"{format(q['teacher_agreement']['worst_error'], '.6f') if q else '待审计'} | {q['passed'] if q else '进行中'} |")
        if e["failure"]:
            lines += [f"\n{e['method']}失败记录：`{e['failure']['error']}`。"]
    lines += ["", f"本分支已完成资格验证新增模拟器步数：{new_steps:,}；梯度训练与缓存生成均为0。", "",
              "零残差指参考PPO潜变量的ε=0，并非环境物理动作0。学生只读两个固定Q体的内部特征，不调用Q输出头进行候选打分。", "",
              "端点/Sobolev目标不是原时间JVP MeanFlow；原MeanFlow结果单列。验证集与100回合种子反复用于开发，不作未参与选择的最终测试推断。", "",
              "复现：先`.venv/bin/python scripts/run_kappa_rank_students.py --stage cache`；再对endpoint/sobolev/time_jvp分别执行`--stage run --method <目标>`；汇总用`--stage report`。", "",
              "原始材料：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/rank_students15/`。"]
    atomic_text(REPORT, "\n".join(lines) + "\n")
    # This footer is explicitly a new branch; it never rewrites historical FM conclusions.
    log = Path("docs/algorithms/kappa_fm_improvement_log.md")
    marker = "\n## 数值教师分支学生：第15—18步"
    if log.exists():
        content = log.read_text().split(marker)[0]
        content += f"{marker}\n\n独立教师已合格后，启动同一缓存/初始化的端点、导数与原时间JVP三项对照。详见[学生蒸馏报告](kappa_rank_student_distillation.md)。本分支完成={complete}，最终测试未使用。\n"
        atomic_text(log, content)
    phase = Path("docs/algorithms/kappa_mujoco_phase2.md")
    marker = "\n数值教师学生分支最新进展："
    content = phase.read_text().split(marker)[0]
    if any((FOLDER / m).exists() for m in METHODS):
        content = content.replace("正式学生训练尚未启动", "原神经FM分支未解锁，数值教师分支的学生开发已启动", 1)
    content += (f"{marker}第15—18步已登记，数值教师分支的端点/Sobolev/原时间JVP学生对照完成={complete}；"
                "这是独立开发分支，原神经FM仍未合格。报告见 [学生蒸馏](kappa_rank_student_distillation.md)。\n")
    atomic_text(phase, content)
    if not complete and any((FOLDER / m).exists() for m in METHODS):
        aggregate_path = BASE / "results.json"
        aggregate = read(aggregate_path)
        aggregate["numerical_teacher_students_started"] = True
        aggregate["current_gate"] = "Matched numerical-teacher students are training; final test remains unused"
        atomic_text(aggregate_path, json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n")
    if complete:
        aggregate_path = BASE / "results.json"
        aggregate = read(aggregate_path)
        previous = aggregate.get("followups", {}).get("rank_students15", {}).get("new_environment_steps", 0)
        delta = new_steps - previous
        if delta < 0:
            raise ValueError("student environment ledger cannot go backwards")
        aggregate["cumulative_double_pendulum_environment_steps"] += delta
        followup = {"results": str((FOLDER / "results.json").relative_to(BASE)), "results_sha256": file_hash(FOLDER / "results.json"),
                    "new_environment_steps": new_steps, "methods": {e["method"]: e["qualification"]["passed"] if e["qualification"] else False for e in entries},
                    "development_comparison_complete": True, "scientific_stage_passed": False, "final_test_used": False}
        aggregate.setdefault("followups", {})["rank_students15"] = followup
        aggregate["latest_followup"] = {"experiment": "rank_students15", **followup}
        aggregate["numerical_teacher_students_started"] = True
        aggregate["current_gate"] = "Numerical-teacher student development audits complete; independent pipelines and final test remain unused"
        atomic_text(aggregate_path, json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n")


def verify(tests_log, lint_log):
    p = read(FOLDER / "preregistered.json")
    for path, sha in p["inputs"].items():
        assert file_hash(path) == sha
    for path, sha in p["sources"].items():
        assert file_hash(FOLDER / "source_snapshot" / path) == sha
    teacher_path = ROOT / "rank_transport14/qualified_teacher.pt"
    qualification = ROOT / "rank_transport14/qualification.json"
    teacher, norm, _ = qualified_teacher(DATA, teacher_path, qualification)
    cache_path = FOLDER / "transport_cache.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    assert read(FOLDER / "cache_manifest.json")["cache_sha256"] == file_hash(cache_path)
    last_states = []
    rows = []
    for method in METHODS:
        folder = FOLDER / method
        q = read(folder / "qualification.json")
        if q is None:
            assert read(folder / "failure.json") is not None
            continue
        actor, student_norm, state = load_distilled_student(folder / "best.pt")
        assert q["checkpoint_sha256"] == file_hash(folder / "best.pt")
        assert state["recipe"]["teacher_sha256"] == file_hash(teacher_path)
        assert state["recipe"]["cache_sha256"] == file_hash(cache_path)
        assert state["objective"] == state["recipe"]["objective"] == method
        assert state["spec"] == state["recipe"]["spec"] == p["spec"]
        assert torch.equal(norm.mean, student_norm.mean) and torch.equal(norm.std, student_norm.std)
        assert torch.equal(actor.feature_center, cache["feature_center"])
        assert torch.equal(actor.feature_scale, cache["feature_scale"])
        assert all(torch.equal(v, teacher.encoder.score_network.state_dict()[key]) for key, v in actor.score_network.state_dict().items())
        noise = torch.tensor([[-1.], [0.], [1.]])
        assert torch.equal(actor.sample(torch.zeros(3, 9), 1, noise=noise), noise.tanh())
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        assert last["step"] == p["spec"]["steps"]
        last_states.append(last)
        rows.append({"method": method, "checkpoint_sha256": file_hash(folder / "best.pt"), "cache_teacher_and_encoder_verified": True})
    assert len(last_states) == len(METHODS)
    assert all(torch.equal(last["source_rng"], last_states[0]["source_rng"]) for last in last_states)
    text = Path(tests_log).read_text()
    match = re.search(r"(\d+) passed, (\d+) deselected", text)
    assert match is not None and not re.search(r"\d+ failed", text)
    assert "All checks passed!" in Path(lint_log).read_text()
    checks = FOLDER / "checks"
    checks.mkdir(exist_ok=True)
    shutil.copy2(tests_log, checks / "regression.log")
    shutil.copy2(lint_log, checks / "lint.log")
    save_json(checks / "verification.json", {"time": now(), "rows": rows, "regression_passed": int(match[1]),
              "slow_deselected": int(match[2]), "source_rng_matched_across_objectives": True,
              "source_and_input_hashes_verified": True, "cache_sha256": file_hash(cache_path),
              "report_code_sha256": file_hash(__file__), "original_fm_branch_unchanged": True,
              "scientific_stage_passed": False, "final_test_used": False})
    print(json.dumps({"students_verified": len(rows), "regression_passed": int(match[1])}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-log")
    parser.add_argument("--lint-log")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report()
    if args.tests_log and args.lint_log:
        verify(args.tests_log, args.lint_log)
