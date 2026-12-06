#!/usr/bin/env python3
"""Explicitly distinct one-step quantile-flow control after neural-FM failures."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from improve_kappa_fm import CONFIRMATION, DATA, ROOT, SOURCES, now, spec_for

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_fm_improvements import FeatureFlow
from rlharness.experiments.kappa_mujoco_actor import distribution_validation
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_quantile_flow import (
    QuantileFeatureFlow,
    fit_quantile_flow,
    load_quantile_flow,
)
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw

FOLDER = ROOT / "alternative_quantile12"
REPORT = Path("docs/algorithms/kappa_quantile_control.md")
OWN_SOURCES = ["scripts/run_kappa_quantile_control.py", "src/rlharness/experiments/kappa_quantile_flow.py",
               "tests/unit/test_kappa_quantile_flow.py"]


def register():
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / "preregistered.json"
    if path.exists():
        p = json.loads(path.read_text())
        for f, sha in p["inputs"].items():
            assert file_hash(f) == sha, f
        for f, sha in p["sources"].items():
            checked = FOLDER / "source_snapshot" / f if (FOLDER / "qualification.json").exists() else Path(f)
            assert file_hash(checked) == sha, f
        return p
    spec = {**spec_for("step06_rank_resolution"), "name": "alternative_quantile12", "hidden": [256, 256, 193], "points": 129}
    actor = QuantileFeatureFlow(spec)
    baseline = FeatureFlow(spec_for("step09_capacity"))
    parameters = sum(p.numel() for p in actor.flow.parameters())
    reference_parameters = sum(p.numel() for p in baseline.flow.parameters())
    assert abs(parameters / reference_parameters - 1) < .001
    inputs = [DATA / f for f in ["label_bank.pt", "data.npz", "data.pt", "reference.pt", "protocol.json", "calibration.json"]]
    inputs += [ROOT / f for f in ["step09_capacity/qualification.json", "step10_capacity_longer/qualification.json",
                                 "condition_axes_diagnostic/results.json"]]
    inputs += [CONFIRMATION / "mean.json", CONFIRMATION / "results.json"]
    protocol = json.loads((DATA / "protocol.json").read_text())
    inputs.append(Path(protocol["scorer_checkpoint"]))
    p = {"time": now(), "change": "单步单调量化流对照：直接预测129个有序端点，用正增量保证噪声映射单调",
         "motivation": "前十轮FM未通过门槛；独立端点对照直接学习经验OT映射，检查时间速度场学习负担与条件表示限制；不依据尚未完成的FiLM完整审计选配置。",
         "family": "conditional_monotone_quantile_flow", "not_fm_or_time_jvp_meanflow": True, "spec": spec,
         "parameters": parameters, "comparison_parameters": reference_parameters,
         "fixed": "原512状态/4096标签、PPO、均值评分器、Q软排名特征、LR、20k更新和原开发审计门槛",
         "differences": "密度加权端点损失；每步32状态×4κ×129固定分位点，非FM随机16噪声；参数近似匹配，监督点数及算力不匹配",
         "selection": "原8状态/1024样本最坏KS，每5k更新，raw/EMA",
         "audit": "原16验证状态×κ[1,2,3,4,6,8]×8192；所有动作/评分KS<.05，之后100个验证种子闭环",
         "original_fm_student_gate_unchanged": True, "final_test_used": False,
         "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in SOURCES + OWN_SOURCES}}
    save_json(path, p)
    for source in p["sources"]:
        destination = FOLDER / "source_snapshot" / source
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    report()
    return p


def qualify():
    p = register()
    path = FOLDER / "qualification.json"
    if path.exists():
        return json.loads(path.read_text())
    actor, norm, state = load_quantile_flow(FOLDER / "best.pt")
    distribution_path = FOLDER / "distribution.json"
    if distribution_path.exists():
        distribution = json.loads(distribution_path.read_text())
        assert distribution["checkpoint_sha256"] == file_hash(FOLDER / "best.pt")
    else:
        distribution = {**distribution_validation(actor, DATA, samples=8192, states=16),
                        "checkpoint_sha256": file_hash(FOLDER / "best.pt")}
        save_json(distribution_path, distribution)
    performance = None
    calibration = json.loads((DATA / "calibration.json").read_text())
    margin = .05 * (calibration["reference"]["return_mean"] - calibration["random"]["return_mean"])
    direct = json.loads((CONFIRMATION / "mean.json").read_text())
    if distribution["passed"]:
        protocol = json.loads((DATA / "protocol.json").read_text())
        reference = load_reference(DATA, protocol)
        progress_path = FOLDER / "performance_progress.json"
        rows = []
        if progress_path.exists():
            previous = json.loads(progress_path.read_text())
            assert previous["checkpoint_sha256"] == file_hash(FOLDER / "best.pt")
            rows = previous["rows"]
        assert [r["seed"] for r in rows] == list(range(2100000, 2100000 + len(rows)))
        for i in range(len(rows), 100):
            one = evaluate_policy(protocol["env_id"],
                lambda obs, g: sample_generator_raw(actor, norm, obs, 4, g, reference=reference),
                episodes=1, seed_base=2100000 + i, gamma=.99)
            rows.extend(one["rows"])
            save_json(progress_path, {"rows": rows, "steps": sum(r["length"] for r in rows),
                                     "checkpoint_sha256": file_hash(FOLDER / "best.pt")})
            print("quantile closed-loop", i + 1, "return", rows[-1]["return"], flush=True)
        performance = {"rows": rows, "return_mean": float(np.mean([r["return"] for r in rows])),
                       "return_std": float(np.std([r["return"] for r in rows], ddof=1)),
                       "steps": sum(r["length"] for r in rows), "episodes": 100, "gamma": .99, "cap": None}
        save_json(FOLDER / "performance.json", performance)
    passed = bool(distribution["passed"] and performance["return_mean"] >= direct["return_mean"] - margin)
    result = {"passed": passed, "distribution": distribution, "performance": performance, "margin": margin,
              "direct_return": direct["return_mean"], "selected_step": state["step"], "selected_variant": state["variant"],
              "checkpoint_sha256": file_hash(FOLDER / "best.pt"), "family": p["family"],
              "not_fm_or_time_jvp_meanflow": True, "scientific_stage_passed": False,
              "original_fm_student_gate_unchanged": True, "final_test_used": False,
              "new_environment_steps": performance["steps"] if performance else 0}
    save_json(path, result)
    report()
    print("alternative quantile worst KS", distribution["worst_error"], "passed", passed, flush=True)
    return result


def report():
    p = json.loads((FOLDER / "preregistered.json").read_text())
    q = json.loads((FOLDER / "qualification.json").read_text()) if (FOLDER / "qualification.json").exists() else None
    summary = json.loads((FOLDER / "summary.json").read_text()) if (FOLDER / "summary.json").exists() else None
    lines = ["# 单步单调量化流对照", "", f"更新：{now()}", "", f"改动：{p['change']}。", "", f"动机：{p['motivation']}", "",
             "这是独立生成模型对照，不是原FM或时间JVP MeanFlow。原FM失败和学生门槛保持原样。", "",
             f"- 固定：{p['fixed']}。", f"- 差别：{p['differences']}。", f"- 参数：{p['parameters']}；对照：{p['comparison_parameters']}。",
             f"- 选择：{p['selection']}。", f"- 验收：{p['audit']}。", f"- 配置：`{json.dumps(p['spec'], ensure_ascii=False)}`。"]
    if summary:
        lines += [f"- 完成更新：{summary['steps']}；代理最坏KS：{summary['best_validation_worst']:.6f}。"]
    if q:
        lines += [f"- 完整检查最坏KS：**{q['distribution']['worst_error']:.6f}**；通过：**{q['passed']}**。",
                  f"- 选中：{q['selected_step']} {q['selected_variant']}；新增环境步：{q['new_environment_steps']}。"]
        if q["performance"]:
            lines += [f"- 100验证种子回报：{q['performance']['return_mean']:.4f}；直接教师：{q['direct_return']:.4f}；容许差：{q['margin']:.4f}。"]
    else:
        lines += ["- 状态：进行中，尚无通过结论。"]
    lines += ["", "κ1恒等边界由结构保证；正增量保证潜变量映射单调。128个区间使用固定高斯分位点，尾部线性外推。所有Q编码成本仍需计入推理成本。", "",
              "原始材料位于 `outputs/validation/kappa_mujoco_phase2/fm_improvements17/alternative_quantile12/`。",
              "复现：`.venv/bin/python scripts/run_kappa_quantile_control.py --stage auto`。"]
    REPORT.write_text("\n".join(lines) + "\n")
    save_json(FOLDER / "results.json", {"protocol": p, "summary": summary, "qualification": q,
              "scientific_stage_passed": False, "final_test_used": False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["register", "train", "qualify", "report", "auto"], default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "report":
        report()
        return
    p = register()
    if args.stage in ("train", "auto"):
        fit_quantile_flow(DATA, FOLDER, p["spec"])
        report()
    if args.stage in ("qualify", "auto"):
        qualify()


if __name__ == "__main__":
    main()
