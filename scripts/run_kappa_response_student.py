#!/usr/bin/env python3
"""Step19: test explicit action response using unchanged numerical-teacher supervision."""

import json
import shutil
from pathlib import Path

import torch
from improve_kappa_fm import DATA, ROOT, now
from run_kappa_rank_students import QUALIFICATION, TEACHER, teacher_agreement

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import distribution_validation
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_rank_distillation import qualified_teacher
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw
from rlharness.experiments.kappa_response_student import (
    load_response_student,
    prepare_response_cache,
    train_response,
)

FOLDER = ROOT / "rank_response19"
SOURCE = ROOT / "rank_students15"
REPORT = Path("docs/algorithms/kappa_response_student.md")


def register():
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / "preregistered.json"
    if path.exists():
        p = json.loads(path.read_text())
        for f, sha in p["inputs"].items():
            assert file_hash(f) == sha
        for f, sha in p["sources"].items():
            assert file_hash(FOLDER / "source_snapshot" / f if (FOLDER / "qualification.json").exists() else f) == sha
        return p
    original = json.loads((SOURCE / "preregistered.json").read_text())
    endpoint = json.loads((SOURCE / "endpoint/qualification.json").read_text())
    coverage = json.loads((SOURCE / "teacher_selection_coverage/results.json").read_text())
    assert not endpoint["passed"] and coverage["distribution"]["passed"]
    spec = {**original["spec"], "response_gain": ((9 + 512) / 2) ** .5}
    inputs = [SOURCE / "transport_cache.pt", SOURCE / "preregistered.json", SOURCE / "cache_manifest.json",
              SOURCE / "endpoint/qualification.json", SOURCE / "teacher_selection_coverage/results.json",
              TEACHER, QUALIFICATION, DATA / "data.npz", DATA / "data.pt", DATA / "reference.pt", DATA / "label_bank.pt",
              DATA / "protocol.json", DATA / "calibration.json"]
    sources = ["scripts/run_kappa_response_student.py", "src/rlharness/experiments/kappa_response_student.py",
               "src/rlharness/experiments/kappa_rank_distillation.py", "scripts/run_kappa_rank_students.py",
               "src/rlharness/experiments/kappa_fm_improvements.py", "src/rlharness/experiments/kappa_film_net.py",
               "src/rlharness/experiments/kappa_student_loss.py", "tests/unit/test_kappa_response_student.py"]
    p = {"time": now(), "step": 19, "change": "新增两个归一化动作响应特征，保持旧特征归一化并以零列扩展条件编码器",
         "motivation": "端点基线完整KS=0.862，而教师在相同8个选模状态KS=0.0365；检验单独Q值内部特征是否缺少直接动作偏好线索，而非继续增大网络。",
         "spec": spec, "fixed": "512状态、4κ、256源噪声、全部端点/Jac/密度权重与第15步缓存逐项相同；同20k更新、LR、source/time RNG、选择和门槛",
         "new_features": "冻结均值Q的ε=-1,0,+1；[(Q(-1)-Q(0)),(Q(+1)-Q(0))]除以L2范数，floor=1e-6；不筛选候选动作",
         "gain": "新两维先用训练状态std归一化（floor .1），再乘sqrt(521/2)平衡模态维数；非验证集调参",
         "initialization": "原1045条件列映射到1049列，新增两维及κ交互列为0，旧权重逐项复制；初始策略函数不变，增加512参数",
         "inference_cost": "额外固定Q动作探针；不再是无Q评分的内部特征学生，必须计入完整策略成本，不声称部署提速",
         "pending_comparisons_not_used": "端点基线是主要比较对象；时间JVP结果已知失败，Sobolev仍在运行；不改变它们的预算，不用它们作初始化或参数搜索",
         "final_test_used": False, "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in sources}}
    save_json(path, p)
    for source in sources:
        dest = FOLDER / "source_snapshot" / source
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
    report()
    return p


def report():
    p = json.loads((FOLDER / "preregistered.json").read_text())
    summary = json.loads((FOLDER / "summary.json").read_text()) if (FOLDER / "summary.json").exists() else None
    q = json.loads((FOLDER / "qualification.json").read_text()) if (FOLDER / "qualification.json").exists() else None
    lines = ["# 第19步：显式动作响应学生", "", f"更新：{now()}", "", f"改动：{p['change']}。", "", f"动机：{p['motivation']}", "",
             f"- 固定：{p['fixed']}。", f"- 特征：{p['new_features']}。", f"- 增益：{p['gain']}。",
             f"- 初始化：{p['initialization']}。", f"- 成本：{p['inference_cost']}。", f"- 选择依据：{p['pending_comparisons_not_used']}。"]
    if summary:
        lines += [f"- 完成：{summary['steps']}次更新；最坏代理KS={summary['best_validation_worst']:.6f}。"]
    if q:
        lines += [f"- 完整直接分布KS：**{q['distribution']['worst_error']:.6f}**；教师一致性KS：**{q['teacher_agreement']['worst_error']:.6f}**；通过：**{q['passed']}**。",
                  f"- 新增环境步：{q['new_environment_steps']}；最终测试使用：False。"]
    else:
        lines += ["- 状态：进行中，尚无通过结论。"]
    lines += ["", "这是端点监督的表示改进对照，不是原时间JVP目标。固定Q响应探针的代价不能隐藏。", "",
              "复现：`.venv/bin/python scripts/run_kappa_response_student.py`。原始材料：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/rank_response19/`。"]
    REPORT.write_text("\n".join(lines) + "\n")
    save_json(FOLDER / "results.json", {"protocol": p, "summary": summary, "qualification": q,
              "scientific_stage_passed": False, "final_test_used": False})


def main():
    torch.set_num_threads(1)
    p = register()
    if (FOLDER / "qualification.json").exists():
        report()
        return
    cache_path = FOLDER / "transport_cache.pt"
    cache = prepare_response_cache(DATA, TEACHER, QUALIFICATION, SOURCE / "transport_cache.pt", cache_path, p["spec"])
    save_json(FOLDER / "cache_manifest.json", {"source_cache_sha256": file_hash(SOURCE / "transport_cache.pt"),
        "response_cache_sha256": file_hash(cache_path), "same_teacher_supervision": True,
        "new_feature_shape": list(cache["features"].shape), "old_feature_normalization_unchanged": True,
        "new_environment_steps": 0})
    train_response(DATA, TEACHER, QUALIFICATION, cache_path, FOLDER, p["spec"])
    actor, norm, state = load_response_student(FOLDER / "best.pt")
    teacher = qualified_teacher(DATA, TEACHER, QUALIFICATION)[0]
    distribution = distribution_validation(actor, DATA, samples=8192, states=16)
    agreement = teacher_agreement(actor, norm, teacher)
    save_json(FOLDER / "distribution.json", distribution)
    save_json(FOLDER / "teacher_agreement.json", agreement)
    tq = json.loads(QUALIFICATION.read_text())
    calibration = json.loads((DATA / "calibration.json").read_text())
    margin = .05 * (calibration["reference"]["return_mean"] - calibration["random"]["return_mean"])
    performance = None
    if distribution["passed"] and agreement["passed"]:
        protocol = json.loads((DATA / "protocol.json").read_text())
        reference = load_reference(DATA, protocol)
        performance = evaluate_policy(protocol["env_id"], lambda obs, g: sample_generator_raw(actor, norm, obs, 4, g, reference=reference),
                                      episodes=100, seed_base=2100000, gamma=.99)
        save_json(FOLDER / "performance.json", performance)
    passed = bool(distribution["passed"] and agreement["passed"] and performance["return_mean"] >= tq["performance"]["return_mean"] - margin)
    q = {"passed": passed, "distribution": distribution, "teacher_agreement": agreement, "performance": performance,
         "teacher_return": tq["performance"]["return_mean"], "margin": margin, "selected_step": state["step"], "selected_variant": state["variant"],
         "checkpoint_sha256": file_hash(FOLDER / "best.pt"), "new_environment_steps": performance["steps"] if performance else 0,
         "scientific_stage_passed": False, "final_test_used": False}
    save_json(FOLDER / "qualification.json", q)
    report()
    print("response student complete", distribution["worst_error"], agreement["worst_error"], passed, flush=True)


if __name__ == "__main__":
    main()
