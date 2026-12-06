#!/usr/bin/env python3
"""Matched endpoint/Sobolev/time-JVP development using the qualified rank teacher."""

import argparse
import json
import shutil

import numpy as np
import torch
from improve_kappa_fm import DATA, ROOT, now

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import distribution_validation, empirical_ks, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash, load_dataset
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_rank_distillation import (
    load_distilled_student,
    prepare_student_cache,
    qualified_teacher,
    train_student,
)
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw

FOLDER = ROOT / "rank_students15"
TEACHER = ROOT / "rank_transport14/qualified_teacher.pt"
QUALIFICATION = ROOT / "rank_transport14/qualification.json"
METHODS = ("endpoint", "sobolev", "time_jvp")
SOURCES = ["scripts/run_kappa_rank_students.py", "src/rlharness/experiments/kappa_rank_distillation.py",
           "src/rlharness/experiments/kappa_rank_transport.py", "src/rlharness/experiments/kappa_fm_improvements.py",
           "src/rlharness/experiments/kappa_film_net.py", "src/rlharness/experiments/kappa_student_loss.py",
           "src/rlharness/experiments/kappa_reference_coordinates.py", "src/rlharness/algorithms/best_of_kappa/policy.py",
           "src/rlharness/math/meanflow_target.py", "src/rlharness/networks/critics.py", "src/rlharness/networks/mlp.py",
           "tests/unit/test_kappa_rank_distillation.py"]


def register():
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / "preregistered.json"
    if path.exists():
        p = json.loads(path.read_text())
        for f, sha in p["inputs"].items():
            assert file_hash(f) == sha, f
        complete = all((FOLDER / m / "qualification.json").exists() or (FOLDER / m / "failure.json").exists() for m in METHODS)
        for f, sha in p["sources"].items():
            assert file_hash(FOLDER / "source_snapshot" / f if complete else f) == sha, f
        return p
    qualified_teacher(DATA, TEACHER, QUALIFICATION)
    spec = {"obs_dim": 9, "feature_mode": "q_state", "method": "meanflow", "condition_arch": "film",
            "condition_hidden": 128, "hidden": [128, 128, 128], "kappa_features": "log_scale", "anchor": True,
            "feature_scale_floor": .1, "initialization_seed": 17017, "steps": 20000, "lr": .0003, "check_every": 5000}
    inputs = [TEACHER, QUALIFICATION, TEACHER.parent / "teacher.pt", DATA / "label_bank.pt", DATA / "data.npz",
              DATA / "data.pt", DATA / "reference.pt", DATA / "protocol.json", DATA / "calibration.json"]
    changes = [
        {"step": 15, "change": "独立数值教师的共享端点/Jacobian缓存和训练特征归一化",
         "motivation": "教师已合格；固定监督数据和初始化，避免教师采样差异混淆目标函数对照。特征仅来自训练状态。"},
        {"step": 16, "change": "单步端点学生，移除Q动作网格",
         "motivation": "先检查单次生成网络及固定Q零残差内部特征能否复现教师；提供匹配基线。"},
        {"step": 17, "change": "相同学生增加噪声/归一化状态/logκ导数监督",
         "motivation": "检验第一阶段的局部几何监督是否有助于MuJoCo未见状态/κ；除导数项外与端点基线相同。"},
        {"step": 18, "change": "相同架构/数据的原始时间JVP MeanFlow对照",
         "motivation": "区分端点/导数蒸馏与原MeanFlow目标，避免把前两者的结果当作时间JVP通过。"}]
    p = {"time": now(), "family": "numerical_teacher_student_development", "changes": changes, "spec": spec,
         "methods": list(METHODS), "noise_count": 256, "noise_seed": 53017,
         "sampling": "32训练状态×4κ×16缓存噪声=2048；source RNG=18017；独立time RNG=28017",
         "endpoint": "教师潜变量密度平方加权L2；双方都按公开PPO解码器裁剪尾部",
         "sobolev": "端点+λ导数；λ=.05，前2k更新渐入；噪声/9维状态/logκ三组等权；尺度=.25+|教师Jac|",
         "time_jvp": "同一缓存配对，原ConditionalFlow.loss；uniform r,t、50%对角；无端点/导数辅助项",
         "warmup": "0：结构精确保证κ1恒等，取消无梯度的κ1暖身；三个目标均20k有效更新",
         "normalization": "教师/环境使用原Dtrain统计；学生Q-state特征仅按512训练状态的均值/std归一化，std floor .1，无额外裁剪",
         "inference": "PPO解码+固定Q的两个零残差内部特征体+一次生成网络；不做Q动作网格或候选筛选，不声称只有一个网络的总成本",
         "selection": "原8验证状态×6κ×1024样本的最坏动作/评分KS，每5k检查raw/EMA",
         "audit": "16原验证状态×6κ×8192，直接Best-of-κ与同噪声数值教师的动作/评分KS均<.05",
         "return_gate": "仅两项CDF均通过后，固定100验证种子2100000..2100099，平均回报>=数值教师-.05*(校准PPO-随机)",
         "original_fm_branch_unchanged": True, "formal_independent_runs": 0, "final_test_used": False,
         "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in SOURCES}}
    save_json(path, p)
    for source in SOURCES:
        target = FOLDER / "source_snapshot" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    from report_kappa_rank_students import report
    report()
    return p


def prepare(p):
    cache_path = FOLDER / "transport_cache.pt"
    cache = prepare_student_cache(DATA, TEACHER, QUALIFICATION, cache_path, p["spec"],
                                  noise_count=p["noise_count"], noise_seed=p["noise_seed"])
    save_json(FOLDER / "cache_manifest.json", {
        "cache_sha256": file_hash(cache_path), "bindings": cache["bindings"],
        "target_shape": list(cache["targets"].shape), "jacobian_shape": list(cache["jacobians"].shape),
        "feature_shape": list(cache["features"].shape), "feature_jacobian_shape": list(cache["feature_jacobians"].shape),
        "max_abs_teacher_jacobian": float(cache["jacobians"].abs().max()),
        "kappa1_state_jacobian_max": float(cache["jacobians"][:, 0, :, 1:10].abs().max()),
        "new_environment_steps": 0, "train_states_only": True})


@torch.no_grad()
def teacher_agreement(actor, norm, teacher, *, samples=8192, states=16):
    arrays, data, _ = load_dataset(DATA / "data.npz")
    protocol = json.loads((DATA / "protocol.json").read_text())
    reference = load_reference(DATA, protocol)
    scorer = load_actor_scorer(DATA)[0]
    indices = np.random.default_rng(12017).choice(data["splits"]["validation"], states, replace=False)
    rows = []
    for i, index in enumerate(indices):
        raw = torch.as_tensor(arrays["obs"][index:index + 1]).expand(samples, -1)
        noise = torch.randn(samples, 1, generator=torch.Generator().manual_seed(54017 + i))
        for k in protocol["evaluation_kappas"]:
            target = sample_generator_raw(teacher, norm, raw, k, noise=noise, reference=reference)
            generated = sample_generator_raw(actor, norm, raw, k, noise=noise, reference=reference)
            action_ks = empirical_ks(generated[:, 0].numpy(), target[:, 0].numpy())
            score_ks = empirical_ks(scorer.min_q(raw, generated).numpy(), scorer.min_q(raw, target).numpy())
            rows.append({"index": int(index), "kappa": k, "action_ks": action_ks, "score_ks": score_ks,
                         "paired_action_rmse": float((generated - target).square().mean().sqrt())})
    return {"rows": rows, "worst_error": max(max(r["action_ks"], r["score_ks"]) for r in rows),
            "passed": all(max(r["action_ks"], r["score_ks"]) < .05 for r in rows), "coupled_source_noise": True,
            "states": states, "samples_per_case": samples, "split": "validation"}


def qualify(method, p):
    folder = FOLDER / method
    path = folder / "qualification.json"
    if path.exists():
        return json.loads(path.read_text())
    teacher, norm, _ = qualified_teacher(DATA, TEACHER, QUALIFICATION)
    actor, student_norm, state = load_distilled_student(folder / "best.pt")
    assert torch.equal(norm.mean, student_norm.mean) and torch.equal(norm.std, student_norm.std)
    if state["recipe"]["teacher_sha256"] != file_hash(TEACHER) or state["recipe"]["cache_sha256"] != file_hash(FOLDER / "transport_cache.pt"):
        raise ValueError("student checkpoint teacher/cache binding changed")
    audit_path = folder / "distribution.json"
    if audit_path.exists():
        distribution = json.loads(audit_path.read_text())
        assert distribution["checkpoint_sha256"] == file_hash(folder / "best.pt")
    else:
        distribution = {**distribution_validation(actor, DATA, samples=8192, states=16), "checkpoint_sha256": file_hash(folder / "best.pt")}
        save_json(audit_path, distribution)
    agreement_path = folder / "teacher_agreement.json"
    if agreement_path.exists():
        agreement = json.loads(agreement_path.read_text())
        assert agreement["checkpoint_sha256"] == file_hash(folder / "best.pt")
    else:
        agreement = {**teacher_agreement(actor, norm, teacher), "checkpoint_sha256": file_hash(folder / "best.pt")}
        save_json(agreement_path, agreement)
    tq = json.loads(QUALIFICATION.read_text())
    calibration = json.loads((DATA / "calibration.json").read_text())
    margin = .05 * (calibration["reference"]["return_mean"] - calibration["random"]["return_mean"])
    performance = None
    if distribution["passed"] and agreement["passed"]:
        protocol = json.loads((DATA / "protocol.json").read_text())
        reference = load_reference(DATA, protocol)
        rows = []
        progress_path = folder / "performance_progress.json"
        if progress_path.exists():
            old = json.loads(progress_path.read_text())
            assert old["checkpoint_sha256"] == file_hash(folder / "best.pt")
            rows = old["rows"]
        assert [r["seed"] for r in rows] == list(range(2100000, 2100000 + len(rows)))
        for i in range(len(rows), 100):
            one = evaluate_policy(protocol["env_id"], lambda obs, g: sample_generator_raw(actor, norm, obs, 4, g, reference=reference),
                                  episodes=1, seed_base=2100000 + i, gamma=.99)
            rows.extend(one["rows"])
            save_json(progress_path, {"rows": rows, "steps": sum(r["length"] for r in rows), "checkpoint_sha256": file_hash(folder / "best.pt")})
        performance = {"rows": rows, "episodes": 100, "steps": sum(r["length"] for r in rows), "gamma": .99, "cap": None,
                       "return_mean": float(np.mean([r["return"] for r in rows]))}
    passed = bool(distribution["passed"] and agreement["passed"] and performance["return_mean"] >= tq["performance"]["return_mean"] - margin)
    result = {"objective": method, "passed": passed, "distribution": distribution, "teacher_agreement": agreement,
              "performance": performance, "margin": margin, "teacher_return": tq["performance"]["return_mean"],
              "selected_step": state["step"], "selected_variant": state["variant"],
              "checkpoint_sha256": file_hash(folder / "best.pt"), "teacher_sha256": file_hash(TEACHER),
              "new_environment_steps": performance["steps"] if performance else 0, "final_test_used": False,
              "original_time_jvp": method == "time_jvp", "scientific_stage_passed": False}
    save_json(path, result)
    print("student qualified", method, "direct KS", distribution["worst_error"], "agreement KS", agreement["worst_error"], "passed", passed, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["register", "cache", "train", "qualify", "run", "report", "all"], default="all")
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    from report_kappa_rank_students import report
    if args.stage == "report":
        report()
        return
    p = register()
    if args.stage in ("cache", "all"):
        prepare(p)
        report()
    if args.stage in ("train", "run", "qualify", "all"):
        for method in METHODS if args.stage == "all" else [args.method]:
            if method is None:
                raise ValueError("--method required")
            try:
                if args.stage in ("train", "run", "all"):
                    train_student(DATA, TEACHER, QUALIFICATION, FOLDER / "transport_cache.pt", FOLDER / method,
                                  p["spec"], method, noise_count=p["noise_count"], noise_seed=p["noise_seed"])
                if args.stage in ("qualify", "run", "all"):
                    qualify(method, p)
            except Exception as error:
                save_json(FOLDER / method / "failure.json", {"error": str(error), "time": now(), "stage": args.stage,
                                                            "scientific_stage_passed": False})
                report()
                raise
            report()


if __name__ == "__main__":
    main()
