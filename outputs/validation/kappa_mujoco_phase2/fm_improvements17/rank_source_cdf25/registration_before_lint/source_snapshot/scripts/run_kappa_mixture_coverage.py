#!/usr/bin/env python3
"""Step22 changes only state coverage in the frozen step21 density model."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from improve_kappa_fm import BASE, DATA, ROOT, now
from run_kappa_rank_students import QUALIFICATION, TEACHER, teacher_agreement

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mixture_coverage import prepare_coverage_cache, train_coverage
from rlharness.experiments.kappa_mixture_student import load_mixture_student
from rlharness.experiments.kappa_mujoco_actor import distribution_validation
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_rank_distillation import qualified_teacher
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw

FOLDER = ROOT / "rank_coverage22"
SOURCE = ROOT / "rank_response19/transport_cache.pt"
CACHE = FOLDER / "transport_cache.pt"


def register():
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / "preregistered.json"
    if path.exists():
        p = json.loads(path.read_text())
        for f, sha in p["inputs"].items():
            assert file_hash(f) == sha, f
        for f, sha in p["sources"].items():
            assert file_hash(FOLDER / "source_snapshot" / f) == sha, f
            if not (FOLDER / "qualification.json").exists():
                assert file_hash(f) == sha, f
        return p
    parent_path = ROOT / "rank_mixture21/preregistered.json"
    parent = json.loads(parent_path.read_text())
    q = json.loads((ROOT / "rank_mixture21/qualification.json").read_text())
    assert not q["passed"]
    spec = {**parent["spec"], "coverage_states": 4096}
    inputs = [*parent["inputs"], parent_path, ROOT / "rank_mixture21/qualification.json",
              ROOT / "rank_mixture21/summary.json"]
    sources = [*parent["sources"], "scripts/run_kappa_mixture_coverage.py",
               "src/rlharness/experiments/kappa_mixture_coverage.py", "tests/unit/test_kappa_mixture_coverage.py"]
    p = {**parent, "time": now(), "step": 22, "family": "conditional_mixture_state_coverage", "spec": spec,
         "change": "仅把混合密度学生的训练状态库512扩至4096，使用现有Dtrain中的3584个新状态",
         "motivation": "第21步混合模型直接KS=.75586仍失败，且既有诊断显示未见状态误差更大；检验固定更新预算下增加状态覆盖能否改善泛化。",
         "fixed": "模型271356参数、初始化、NLL、32状态×4κ×16标签、20k更新、LR/EMA/clip、选模和门槛全部不变；旧512状态的端点/噪声/特征逐项保留；所有白化统计继续使用旧512状态，不重新拟合",
         "coverage": "新增状态从原41230条Dtrain转移中排除旧bank后均匀无放回抽样，seed61017；新Gaussian标签噪声seed63017，每状态每κ256个；冻结同一数值教师，无新环境交互，无验证/test状态",
         "budget_note": "均匀采样4096状态，梯度更新总数及每步标签数相同，因此每状态重复次数减少；不是等epoch比较",
         "cache_note": "新缓存明确独立类型，只生成NLL所需标签，不生成未使用的全量Jacobian；首个新增状态四κ与原teacher.transport_with_jacobian标签逐元素bit-exact核对",
         "comparison_limit": "对第21步只改变训练状态覆盖；对更早传输学生仍是不同模型家族。单开发种子，不作独立管线或最终测试推断",
         "diagnostic": "完成后在原相同32训练状态/16验证状态和相同2048新噪声上与21步比较，另查新状态库；完整推理成本同时测量",
         "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in sources}}
    corrections = FOLDER / "implementation_corrections.json"
    if corrections.exists():
        p["implementation_corrections"] = json.loads(corrections.read_text())
        p["inputs"][str(corrections)] = file_hash(corrections)
    for f in [BASE / "results.json", Path("docs/algorithms/kappa_mujoco_phase2.md"), Path("docs/algorithms/kappa_fm_improvement_log.md")]:
        dest = FOLDER / "report_archive" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
    save_json(path, p)
    for f in sources:
        dest = FOLDER / "source_snapshot" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
    return p


def qualify():
    path = FOLDER / "qualification.json"
    if path.exists():
        q = json.loads(path.read_text())
        assert q["checkpoint_sha256"] == file_hash(FOLDER / "best.pt")
        return q
    actor, norm, state = load_mixture_student(FOLDER / "best.pt")
    assert state["recipe"]["cache_sha256"] == file_hash(CACHE)
    teacher, teacher_norm, _ = qualified_teacher(DATA, TEACHER, QUALIFICATION)
    assert torch.equal(norm.mean, teacher_norm.mean) and torch.equal(norm.std, teacher_norm.std)
    audits = {}
    for name, callback in [("distribution", lambda: distribution_validation(actor, DATA, samples=8192, states=16)),
                           ("teacher_agreement", lambda: teacher_agreement(actor, norm, teacher))]:
        audit_path = FOLDER / f"{name}.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            assert audit["checkpoint_sha256"] == file_hash(FOLDER / "best.pt")
        else:
            audit = {**callback(), "checkpoint_sha256": file_hash(FOLDER / "best.pt")}
            save_json(audit_path, audit)
        audits[name] = audit
    tq = json.loads(QUALIFICATION.read_text())
    calibration = json.loads((DATA / "calibration.json").read_text())
    margin = .05 * (calibration["reference"]["return_mean"] - calibration["random"]["return_mean"])
    performance = None
    if all(a["passed"] for a in audits.values()):
        protocol = json.loads((DATA / "protocol.json").read_text())
        reference = load_reference(DATA, protocol)
        progress = FOLDER / "performance_progress.json"
        old = json.loads(progress.read_text()) if progress.exists() else None
        if old:
            assert old["checkpoint_sha256"] == file_hash(FOLDER / "best.pt")
        rows = old["rows"] if old else []
        assert [r["seed"] for r in rows] == list(range(2100000, 2100000 + len(rows)))
        for i in range(len(rows), 100):
            one = evaluate_policy(protocol["env_id"], lambda obs, g: sample_generator_raw(actor, norm, obs, 4, g, reference=reference),
                                  episodes=1, seed_base=2100000 + i, gamma=.99)
            rows.extend(one["rows"])
            save_json(progress, {"rows": rows, "steps": sum(r["length"] for r in rows),
                                "checkpoint_sha256": file_hash(FOLDER / "best.pt")})
        performance = {"rows": rows, "episodes": 100, "gamma": .99, "cap": None,
                       "return_mean": float(np.mean([r["return"] for r in rows])), "steps": sum(r["length"] for r in rows)}
        save_json(FOLDER / "performance.json", performance)
    passed = bool(all(a["passed"] for a in audits.values()) and performance["return_mean"] >= tq["performance"]["return_mean"] - margin)
    q = {**audits, "passed": passed, "performance": performance, "teacher_return": tq["performance"]["return_mean"],
         "margin": margin, "selected_step": state["step"], "selected_variant": state["variant"],
         "checkpoint_sha256": file_hash(FOLDER / "best.pt"), "new_environment_steps": performance["steps"] if performance else 0,
         "family": "conditional_gaussian_mixture", "scientific_stage_passed": False, "final_test_used": False}
    save_json(path, q)
    print("mixture complete", audits["distribution"]["worst_error"], audits["teacher_agreement"]["worst_error"], passed, flush=True)
    return q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["register", "cache", "train", "qualify", "run", "report"], default="run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    p = register()
    from report_kappa_mixture_coverage import report
    report()
    try:
        if args.stage in ("cache", "train", "run"):
            cache = prepare_coverage_cache(DATA, TEACHER, QUALIFICATION, SOURCE, CACHE, p["spec"])
            save_json(FOLDER / "cache_manifest.json", {"cache_sha256": file_hash(CACHE), "bindings": cache["coverage_bindings"],
                      "states": len(cache["indices"]), "original_states": cache["original_states"],
                      "target_shape": list(cache["targets"].shape), "feature_shape": list(cache["features"].shape),
                      "target_formula_bit_exact_checked": cache["target_formula_bit_exact_checked"], "new_environment_steps": 0})
        if args.stage in ("train", "run"):
            train_coverage(DATA, TEACHER, QUALIFICATION, CACHE, FOLDER, p["spec"])
        if args.stage in ("qualify", "run"):
            qualify()
    except Exception as error:
        save_json(FOLDER / "failure.json", {"time": now(), "error": str(error), "stage": args.stage})
        report()
        raise
    report()


if __name__ == "__main__":
    main()
