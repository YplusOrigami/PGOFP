#!/usr/bin/env python3
"""Step21: frozen-label conditional Gaussian mixture, explicitly separate from MeanFlow."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from improve_kappa_fm import BASE, DATA, ROOT, now
from run_kappa_rank_students import QUALIFICATION, SOURCES, TEACHER, teacher_agreement

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mixture_student import load_mixture_student, train_mixture
from rlharness.experiments.kappa_mujoco_actor import distribution_validation
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_rank_distillation import qualified_teacher
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw

FOLDER = ROOT / "rank_mixture21"
CACHE = ROOT / "rank_response19/transport_cache.pt"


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
    qualified_teacher(DATA, TEACHER, QUALIFICATION)
    manifest = json.loads((ROOT / "rank_response19/cache_manifest.json").read_text())
    assert manifest["response_cache_sha256"] == file_hash(CACHE)
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    metadata = torch.load(DATA / "data.pt", map_location="cpu", weights_only=False)
    assert set(cache["indices"].tolist()).issubset(set(metadata["splits"]["train"].tolist()))
    parent = json.loads((ROOT / "rank_response19/preregistered.json").read_text())
    spec = {**parent["spec"], "mixture_components": 4, "mixture_hidden": [200, 288]}
    inputs = [CACHE, ROOT / "rank_response19/cache_manifest.json", ROOT / "rank_students15/transport_cache.pt",
              ROOT / "rank_students15/round_audit/results.json", ROOT / "rank_response19/qualification.json",
              ROOT / "rank_response20_sobolev/qualification.json", TEACHER, QUALIFICATION,
              DATA / "data.npz", DATA / "data.pt", DATA / "reference.pt", DATA / "label_bank.pt",
              DATA / "protocol.json", DATA / "calibration.json"]
    sources = list(dict.fromkeys(["scripts/run_kappa_mixture_student.py",
               "src/rlharness/experiments/kappa_mixture_student.py", "tests/unit/test_kappa_mixture_student.py",
               "src/rlharness/experiments/kappa_response_student.py", *SOURCES]))
    p = {"time": now(), "step": 21, "family": "conditional_gaussian_mixture_density_control", "spec": spec,
         "runtime": {"torch": torch.__version__, "threads": torch.get_num_threads(), "device": "cpu"},
         "change": "将条件单步噪声传输换成四分量高斯混合密度，以普通最大似然拟合已有教师潜变量",
         "motivation": "五组传输学生均未通过CDF，训练状态也存在残差；先做原设计的条件密度表达能力对照，再单独考虑增加状态覆盖。",
         "fixed": "同一512训练状态、κ=1/2/4/8、256源标签、523维响应特征及归一化；32状态×4κ×16样本；source RNG18017逐次消费完全一致；20k更新、LR3e-4、clip10、EMA.001与选模/验收均不变",
         "architecture": "1049→200→288→12，SiLU，无LayerNorm，271356个生成参数；原响应学生270977，相差379（约0.14%），不是严格等参数消融",
         "loss": "未加权负对数似然，logsumexp稳定计算；不乘原端点L2的密度平方权重，不使用教师Jacobian或时间JVP；它们会改变似然目标",
         "bounds": "均值4*(logκ/log8)*tanh(raw/4)，logstd=(logκ/log8)*clip(raw,-4,1)，四权重softmax；保持κ1标准正态",
         "initialization": "seed17017；末层weight为0，四分量均值bias固定等距[-.2,.2]，logstd/logit bias为0；避免相同分量在Adam下退化。κ1严格等于参考，高κ初始分布与传输基线不完全匹配，未用验证调初始化",
         "sampling": "单Gaussian的CDF选择分量并在该分量概率区间重映射到Gaussian分位；边界处不连续，只有边缘分布正确，不作为教师耦合/Jacobian近似",
         "comparison_limit": "生成参数化、损失与高κ初始化一起改变，不能将结果归因于单独损失或网络；同标签家族对照，不是MeanFlow成功",
         "selection": "原8验证状态×6κ×1024，5k检查raw/EMA，按最坏动作/评分KS选模",
         "gate": "16原验证状态×6κ×8192，直接Best-of-κ与数值教师一致性两项所有动作/评分KS<.05；仅两项通过后才进行原100验证种子回报容差检查",
         "diagnostic": "完成后沿用32训练/16验证状态及2048新噪声，仅看潜变量KS；混合采样不保持教师耦合，故不比较配对RMSE；完整策略时延含PPO与Q探针",
         "new_environment_steps": 0, "formal_independent_runs": 0, "scientific_stage_passed": False, "final_test_used": False,
         "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in sources}}
    # Preserve the preceding report state before appending this development trial.
    for f in [BASE / "results.json", Path("docs/algorithms/kappa_mujoco_phase2.md"),
              Path("docs/algorithms/kappa_fm_improvement_log.md")]:
        target = FOLDER / "report_archive" / f
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
    save_json(path, p)
    for f in sources:
        target = FOLDER / "source_snapshot" / f
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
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
    parser.add_argument("--stage", choices=["register", "train", "qualify", "run", "report"], default="run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    p = register()
    from report_kappa_mixture_student import report
    report()
    try:
        if args.stage in ("train", "run"):
            train_mixture(DATA, TEACHER, QUALIFICATION, CACHE, FOLDER, p["spec"])
        if args.stage in ("qualify", "run"):
            qualify()
    except Exception as error:
        save_json(FOLDER / "failure.json", {"error": str(error), "time": now(), "stage": args.stage})
        report()
        raise
    report()


if __name__ == "__main__":
    main()
