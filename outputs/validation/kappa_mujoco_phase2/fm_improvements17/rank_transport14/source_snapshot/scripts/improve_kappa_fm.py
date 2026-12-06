#!/usr/bin/env python3
"""Stepwise, recorded FM improvements with fixed labels and unchanged acceptance gates."""

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_fm_improvements import fit_feature_fm, load_feature_flow
from rlharness.experiments.kappa_mujoco_actor import distribution_validation
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw

BASE = Path("outputs/validation/kappa_mujoco_phase2")
DATA = BASE / "mean_distillation17"
ROOT = BASE / "fm_improvements17"
REPORT = Path("docs/algorithms/kappa_fm_improvement_log.md")
CONFIRMATION = BASE / "ensemble_fqe17/closed_loop_confirmation100"
SOURCES = ["scripts/improve_kappa_fm.py", "src/rlharness/experiments/kappa_fm_improvements.py",
           "src/rlharness/experiments/kappa_mujoco_actor.py",
           "src/rlharness/experiments/kappa_reference_coordinates.py",
           "src/rlharness/algorithms/best_of_kappa/policy.py",
           "src/rlharness/experiments/kappa_affine_fm.py", "tests/unit/test_kappa_affine_fm.py",
           "src/rlharness/experiments/kappa_film_net.py", "tests/unit/test_kappa_film_net.py",
           "tests/unit/test_kappa_fm_resume.py",
           "tests/unit/test_kappa_fm_improvements.py"]
STEPS = {
    "step01_rich": ("增加κ尺度和κ×状态条件项", "原模型高κ训练状态也拟合不佳；先降低条件交互的学习负担。"),
    "step02_anchor": ("加入κ=1恒等的结构约束", "Best-of-1就是原PPO；在速度场上乘1-1/κ，严格保留该已知边界并避免不同κ互相干扰。"),
    "step03_endpoint": ("增加同一经验量化标签的端点监督", "速度场MSE下降没有转为CDF准确度；直接约束32步积分终点，使用训练标签密度权重对齐CDF误差。"),
    "step04_qcurve": ("用冻结Q的动作评分形状作为教师条件", "原始状态到动作排名变化复杂；让教师直接看到标准化残差网格上的评分曲线，免去重新学习评分器几何。"),
    "step05_soft_rank": ("把Q曲线改为高斯概率加权软排名", "Q的数值尾部范围可能掩盖高概率区域的细小顺序；软排名强调决定Best-of-κ的相对顺序，同时保留连续状态导数。"),
    "step06_rank_resolution": ("加密软排名积分并减小平滑温度", "独立诊断发现129/513网格数值教师的最坏KS仍为0.185/0.085；改用2049个积分节点和0.003相对温度，129维查询特征与网络大小不变。"),
    "step07_density_fm": ("用冻结标签密度加权FM速度场损失", "加密后最坏KS仅降到0.214；原速度场MSE与验收CDF不一致，把同一密度权重用于每个FM样本，集中学习高概率区域的细小位移。"),
    "step08_affine": ("用Q排名估计的均值尺度预处理FM速度场", "密度加权未改善最坏KS（0.249）；回到step06目标，加入可微的Q排名矩估计与精确仿射位移场，让网络只学习标准化残差形状。原FM标签、积分和门槛不变。"),
    "step09_capacity": ("增加多条件FM网络容量", "单一训练状态/κ8的新教师样本动作KS=0.0176、评分KS=0.0244，说明基本FM目标可学；step08仍为0.228，回到最佳step06，只把隐藏层128³增至256³，检查条件拟合容量。"),
    "step11_film": ("分离条件编码与噪声时间主干", "延长训练未优于step09；条件轴诊断更支持跨状态拟合问题。用FiLM调制128³噪声/时间主干，以164宽条件编码器匹配step09参数量至0.1%内，检查条件组织方式而不是继续增加容量。"),
    "step13_rank_debias": ("降低Q软排名的平滑偏差", "无训练网络的数值解码诊断中，129查询点的最坏KS从0.0527降至0.0322；回到最佳step09，仅把相对温度.003降至.0003，检验更准确的条件信息能否改善神经FM。"),
}


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def spec_for(name):
    if name == "step13_rank_debias":
        spec = spec_for("step09_capacity")
        return {**spec, "name": name, "rank_temperature": .0003, "comparison_parent": "step09_capacity"}
    if name == "step11_film":
        spec = spec_for("step06_rank_resolution")
        return {**spec, "name": name, "condition_arch": "film", "condition_hidden": 164,
                "comparison_parent": "step09_capacity", "parameter_matching_tolerance": .001}
    if name == "step09_capacity":
        spec = spec_for("step06_rank_resolution")
        return {**spec, "name": name, "hidden": [256, 256, 256], "comparison_parent": "step06_rank_resolution"}
    if name == "step08_affine":
        spec = spec_for("step06_rank_resolution")
        return {**spec, "name": name, "affine_precondition": True, "comparison_parent": "step06_rank_resolution"}
    if name == "step07_density_fm":
        spec = spec_for("step06_rank_resolution")
        return {**spec, "name": name, "density_weighted_fm": True}
    spec = {"name": name, "obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "state",
            "kappa_features": "log_scale", "anchor": False, "steps": 20000,
            "lr": .0003, "check_every": 5000, "initialization_seed": 17017, "endpoint_weight": 0}
    if name != "step01_rich":
        spec["anchor"] = True
    if name in ("step03_endpoint", "step04_qcurve", "step05_soft_rank", "step06_rank_resolution"):
        spec["endpoint_weight"] = 1.0
    if name in ("step04_qcurve", "step05_soft_rank", "step06_rank_resolution"):
        spec.update(feature_mode="q_curve", curve_points=129)
    if name in ("step05_soft_rank", "step06_rank_resolution"):
        spec.update(curve_transform="soft_rank", rank_temperature=.03)
    if name == "step06_rank_resolution":
        spec.update(rank_points=2049, rank_temperature=.003)
    return spec


def event(name, stage, **details):
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "events.jsonl").open("a") as stream:
        stream.write(json.dumps({"time": now(), "step": name, "stage": stage, **details}, ensure_ascii=False) + "\n")


def register(name):
    folder = ROOT / name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "preregistered.json"
    if path.exists():
        p = json.loads(path.read_text())
        for filename, sha in p["input_sha256"].items():
            if file_hash(filename) != sha:
                raise ValueError(f"fixed input changed: {filename}")
        for filename, sha in p["source_sha256"].items():
            if file_hash(filename) != sha:
                raise ValueError(f"recorded source changed: {filename}")
        return p
    for earlier in list(STEPS)[:list(STEPS).index(name)]:
        if not (ROOT / earlier / "qualification.json").exists():
            raise ValueError("earlier controlled step must finish first")
    inputs = [DATA / f for f in ("label_bank.pt", "protocol.json", "data.npz", "data.pt", "reference.pt",
                                 "fm/qualification.json", "fm/best.pt")]
    inputs.extend([CONFIRMATION / "results.json", CONFIRMATION / "mean.json"])
    protocol = json.loads((DATA / "protocol.json").read_text())
    inputs.append(Path(protocol["scorer_checkpoint"]))
    if name in ("step11_film", "step13_rank_debias"):
        inputs.extend([ROOT / "step09_capacity/qualification.json", ROOT / "step10_capacity_longer/qualification.json",
                       ROOT / "condition_axes_diagnostic/results.json", ROOT / "label_semantics_recheck/results.json"])
    if name == "step13_rank_debias":
        inputs.extend([ROOT / "rank_feature_information_diagnostic/results.json", ROOT / "rank_temperature_diagnostic/results.json",
                       ROOT / "step11_film/qualification.json", ROOT / "alternative_quantile12/qualification.json"])
    inputs.extend(f for f in [ROOT / "label_consistency_diagnostic.json", ROOT / "grid_resolution_diagnostic.json",
                             ROOT / "solver_convergence_diagnostic.json", ROOT / "scorer_precision_diagnostic.json",
                             ROOT / "single_condition_diagnostic/results.json"] if f.exists())
    change, motivation = STEPS[name]
    p = {"time": now(), "step": name, "change": change, "motivation": motivation,
         "spec": spec_for(name),
         "fixed": "同一512状态/4096标签库、PPO、均值评分器、归一化、批次/噪声种子、LR与20k更新预算",
         "selection": "原8验证状态/1024样本的最坏动作/评分KS，raw或EMA，每5000步",
         "audit": "原16验证状态×κ[1,2,3,4,6,8]×8192样本，所有动作/评分KS<.05",
         "endpoint_recipe": "warmup5000；每8步64样本，同32步Heun；密度权重；λ=1的频率补偿和2k渐入",
         "qcurve_recipe": "129个ε∈[-3.8,3.8]；冻结Q双精度算形状后转float32；减中心、按最大幅度标准化，floor=1e-4",
         "return_gate": "100个原验证种子，回报不低于直接教师-.05*(校准PPO-随机)",
         "known_boundary": "κ1恒等结构在后续步骤保留；不降低总体阈值",
         "no_final_test_or_student_bypass": True,
         "input_sha256": {str(f): file_hash(f) for f in inputs},
         "source_sha256": {f: file_hash(f) for f in SOURCES}}
    save_json(path, p)
    for f in SOURCES:
        destination = folder / "source_snapshot" / f
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, destination)
    event(name, "registered", change=change, motivation=motivation)
    render_report()
    return p


def qualify(name):
    register(name)
    folder = ROOT / name
    out = folder / "qualification.json"
    if out.exists():
        return json.loads(out.read_text())
    model, norm, state = load_feature_flow(folder / "best.pt")
    distribution = distribution_validation(model, DATA, samples=8192, states=16)
    performance = None
    calibration = json.loads((DATA / "calibration.json").read_text())
    margin = .05 * (calibration["reference"]["return_mean"] - calibration["random"]["return_mean"])
    direct = json.loads((CONFIRMATION / "mean.json").read_text())
    if distribution["passed"]:
        protocol = json.loads((DATA / "protocol.json").read_text())
        reference = load_reference(DATA, protocol)
        performance = evaluate_policy(protocol["env_id"],
            lambda obs, g: sample_generator_raw(model, norm, obs, 4, g, reference=reference),
            episodes=100, seed_base=2100000, gamma=.99)
    passed = bool(distribution["passed"] and performance["return_mean"] >= direct["return_mean"] - margin)
    result = {"passed": passed, "distribution": distribution, "performance": performance,
              "margin": margin, "direct_return": direct["return_mean"], "selected_step": state["step"],
              "selected_variant": state["variant"], "checkpoint_sha256": file_hash(folder / "best.pt"),
              "new_environment_steps": performance["steps"] if performance else 0,
              "conclusion": "通过，冻结教师后进入学生验证" if passed else "未通过，保留负结果，继续定位拟合问题"}
    save_json(out, result)
    event(name, "qualified" if passed else "failed", worst_ks=distribution["worst_error"])
    render_report()
    print(name, "worst KS", distribution["worst_error"], "passed", passed, flush=True)
    return result


def render_report():
    lines = ["# FM自主逐步改进记录", "", f"更新：{now()}", "",
             "目标：先让FM正确拟合已验证的直接Best-of-κ教师，再验证学生。封存测试保持未使用，验收阈值不变。", "",
             "基线：原128³、logκ条件，20k更新，独立最坏KS=0.7425537；κ8训练状态KS中位数0.3716。", ""]
    entries = []
    diagnostic = ROOT / "grid_teacher_diagnostic.json"
    if diagnostic.exists():
        d = json.loads(diagnostic.read_text())
        lines += [f"数值参考诊断：最坏KS={d['distribution']['worst_error']:.6f}，说明标量目标可表示；它不代替FM验收。", ""]
    consistency = ROOT / "label_consistency_diagnostic.json"
    if consistency.exists():
        d = json.loads(consistency.read_text())
        lines += [f"标签语义核查：32个训练状态×4档κ，与独立网格教师对照最坏KS={d['worst_ks']:.6f}；未发现标签定义错误。", ""]
    resolution = ROOT / "grid_resolution_diagnostic.json"
    if resolution.exists():
        d = json.loads(resolution.read_text())
        lines += [f"网格分辨率核查：{json.dumps(d['rows'], ensure_ascii=False)}；这是数值精度诊断，不是FM通过证据。", ""]
    solver = ROOT / "solver_convergence_diagnostic.json"
    if solver.exists():
        d = json.loads(solver.read_text())
        lines += [f"积分收敛核查：同一检查点与同一噪声，最差3个开发条件，32步对照128/512步；最大两样本KS={max(row['ks_against_32'] for row in d['rows']):.6f}。完整结果保留在solver_convergence_diagnostic.json。", ""]
    precision = ROOT / "scorer_precision_diagnostic.json"
    if precision.exists():
        d = json.loads(precision.read_text())
        lines += [f"评分精度核查：同一候选、同一权重的float32/float64评分，最大动作/原评分CDF差={max(max(row['action_ks'], row['original_score_ks']) for row in d['rows']):.6f}，未发现足以解释当前拟合误差的精度差异。", ""]
    single = ROOT / "single_condition_diagnostic/results.json"
    if single.exists():
        d = json.loads(single.read_text())
        lines += [f"单条件过拟合核查：仅第一个训练状态、κ8，5k更新；独立同状态动作KS={d['independent_same_training_state_action_ks']:.6f}、评分KS={d['independent_same_training_state_score_ks']:.6f}。说明基本FM目标可学，不代表多条件教师合格。", ""]
    for folder in sorted(ROOT.glob("step*")):
        if not (folder / "preregistered.json").exists():
            continue
        p = json.loads((folder / "preregistered.json").read_text())
        summary = json.loads((folder / "summary.json").read_text()) if (folder / "summary.json").exists() else None
        q = json.loads((folder / "qualification.json").read_text()) if (folder / "qualification.json").exists() else None
        lines += [f"## {p['step']}：{p['change']}", "", f"- 动机：{p['motivation']}",
                  f"- 固定条件：{p['fixed']}", f"- 配置：`{json.dumps(p['spec'], ensure_ascii=False)}`",
                  "- 选择与验收：8状态/1024样本选检查点；16状态/8192样本审计，全部动作/评分KS<0.05。"]
        if summary:
            lines += [f"- 已完成更新：{summary['steps']}；最佳代理误差：{summary['best_validation_worst']:.6f}。"]
        if q:
            lines += [f"- 独立审计最坏KS：**{q['distribution']['worst_error']:.6f}**；通过：**{q['passed']}**。",
                      f"- 选择：{q['selected_step']}步 {q['selected_variant']}；新增环境步：{q['new_environment_steps']}。",
                      f"- 结论：{q['conclusion']}。"]
        else:
            lines += ["- 状态：进行中，尚无通过结论。"]
        lines += [f"- 协议/原始结果：`{folder}`。", ""]
        entries.append({"step": p['step'], "change": p['change'], "motivation": p['motivation'],
                        "summary": summary, "qualification": q})
    REPORT.write_text("\n".join(lines) + "\n")
    save_json(ROOT / "results.json", {"steps": entries, "scientific_stage_passed": False,
              "formal_independent_runs": 0, "final_test_used": False,
              "new_environment_steps": sum(e["qualification"]["new_environment_steps"] for e in entries if e["qualification"])})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=list(STEPS))
    parser.add_argument("--stage", choices=["register", "train", "qualify", "report", "auto"], required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "report":
        render_report()
        return
    for name in (list(STEPS) if args.stage == "auto" else [args.step]):
        if name is None:
            raise ValueError("--step required")
        if args.stage == "auto" and (ROOT / name / "qualification.json").exists():
            historical = json.loads((ROOT / name / "preregistered.json").read_text())
            for path, sha in historical["input_sha256"].items():
                if file_hash(path) != sha:
                    raise ValueError("historical input changed")
            for path, sha in historical["source_sha256"].items():
                if file_hash(ROOT / name / "source_snapshot" / path) != sha:
                    raise ValueError("historical source snapshot changed")
            if json.loads((ROOT / name / "qualification.json").read_text())["passed"]:
                break
            continue
        p = register(name)
        if args.stage in ("train", "auto"):
            fit_feature_fm(DATA, ROOT / name, p["spec"])
            render_report()
        if args.stage in ("qualify", "auto") and qualify(name)["passed"]:
            break


if __name__ == "__main__":
    main()
