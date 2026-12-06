#!/usr/bin/env python3
"""Steps23/24: separate additional NLL updates from fixed-budget CDF alignment."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from improve_kappa_fm import BASE, DATA, ROOT, now
from run_kappa_rank_students import QUALIFICATION, TEACHER, teacher_agreement

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_density_refinement import load_refinement, train_refinement
from rlharness.experiments.kappa_mujoco_actor import distribution_validation
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_rank_distillation import qualified_teacher
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw

PARENT = ROOT / "rank_coverage22"
CACHE = PARENT / "transport_cache.pt"
FOLDERS = {"budget": ROOT / "rank_budget23", "cdf": ROOT / "rank_cdf24"}
GROUP = ROOT / "density_refinement23"


def register(variant):
    folder = FOLDERS[variant]
    folder.mkdir(exist_ok=True)
    path = folder / "preregistered.json"
    if path.exists():
        p = json.loads(path.read_text())
        for f, sha in p["inputs"].items():
            assert file_hash(f) == sha, f
        for f, sha in p["sources"].items():
            assert file_hash(folder / "source_snapshot" / f) == sha, f
            if not (folder / "qualification.json").exists():
                assert file_hash(f) == sha, f
        return p
    qualified_teacher(DATA, TEACHER, QUALIFICATION)
    parent = json.loads((PARENT / "preregistered.json").read_text())
    assert json.loads((PARENT / "cache_manifest.json").read_text())["cache_sha256"] == file_hash(CACHE)
    spec = {**parent["spec"], "steps": 60000} if variant == "budget" else {**parent["spec"], "cdf_weight": 10., "cdf_ramp": 2000}
    inputs = [*parent["inputs"], CACHE, *[PARENT / name for name in ["preregistered.json", "cache_manifest.json",
              "best.pt", "last.pt", "qualification.json", "summary.json", "diagnostic.json"]]]
    sources = list(dict.fromkeys([*parent["sources"], "scripts/run_kappa_density_refinement.py",
               "src/rlharness/experiments/kappa_density_refinement.py", "tests/unit/test_kappa_density_refinement.py"]))
    p = {"time": now(), "step": 23 if variant == "budget" else 24, "variant": variant,
         "family": "conditional_mixture_budget_control" if variant == "budget" else "conditional_mixture_empirical_cdf_control",
         "spec": spec, "total_updates": spec["steps"], "inherited_updates": 20000 if variant == "budget" else 0,
         "extra_gradient_updates": 40000 if variant == "budget" else 20000,
         "change": ("从第22步最后检查点完整续训，NLL累计20k扩至60k" if variant == "budget" else "同20k预算中增加经验CDF辅助项，重新从相同初始化训练"),
         "motivation": ("状态库扩充后部分旧状态最坏误差变大；单独检验每状态重复训练减少导致的训练不足" if variant == "budget" else "NLL下降未使完整KS合格；单独检验显式分布CDF对齐能否改善尾部及多峰概率质量"),
         "fixed": "原4096状态/4κ/256标签缓存、523维Q响应特征、旧512状态白化、271356生成参数、seed17017、source RNG18017、batch2048、LR3e-4、clip10、EMA.001全部不变；不训练教师/Q或采集环境",
         "continuation": "完整继承第22步20k的actor、Adam、EMA、source RNG以及原最佳15k EMA候选；不会将20k prefix重复计费" if variant == "budget" else "不使用第23步结果或权重；与第22步相同初始化及20k随机批次，只有CDF辅助损失改变",
         "cdf": "CDF由同一四分量解析混合CDF计算；教师经验mid-CDF来自全部256缓存标签，重复标签用左右排名平均；解码裁剪原子处只在辅助项屏蔽，NLL与正式审计均保留全部标签",
         "cdf_weight": "固定lambda10，2k更新线性渐入，不做验证搜索；这是一个预先固定配置，负结果不能否定全部CDF权重" if variant == "cdf" else "无CDF辅助项，沿用原NLL",
         "sampling": "NLL保持原选中标签；CDF的16个阈值由同一次ni索引查询排序标签，不额外消费RNG；有限256标签经验CDF有采样误差，不是精确教师CDF",
         "compute_limit": "CDF辅助训练多一次同条件生成网络前向及解析CDF，不声称两组训练FLOPs相同；推理结构及完整Q/PPO成本相同",
         "selection": "原8验证状态×6κ×1024，每5k同时检查raw/EMA；预算对照增加选模机会且保留所有旧候选，CDF对照维持20k的4次检查",
         "gate": "16原验证状态×6κ×8192的全部动作/评分KS<.05，直接Best-of-κ与数值教师两项同时通过才运行原100验证种子回报容差检查",
         "diagnostic": "同32原训练状态、16原验证状态及2048新噪声，比较边缘KS，不用不同混合耦合的RMSE；原4096库另查32状态；全部训练/回归结束后测完整策略耗时",
         "comparison_limit": "单个开发管线，反复使用验证；不是独立种子复现、封存测试或原时间JVP MeanFlow成功",
         "runtime": {"torch": torch.__version__, "device": "cpu", "threads": 1},
         "formal_independent_runs": 0, "scientific_stage_passed": False, "final_test_used": False,
         "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in sources}}
    for f in [BASE / "results.json", Path("docs/algorithms/kappa_fm_improvement_log.md"), Path("docs/algorithms/kappa_mujoco_phase2.md")]:
        dest = folder / "report_archive" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
    save_json(path, p)
    for f in sources:
        dest = folder / "source_snapshot" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
    return p


def qualify(variant):
    folder = FOLDERS[variant]
    path = folder / "qualification.json"
    if path.exists():
        q = json.loads(path.read_text())
        assert q["checkpoint_sha256"] == file_hash(folder / "best.pt")
        return q
    actor, norm, state = load_refinement(folder / "best.pt")
    assert state["recipe"]["cache_sha256"] == file_hash(CACHE)
    teacher, teacher_norm, _ = qualified_teacher(DATA, TEACHER, QUALIFICATION)
    assert torch.equal(norm.mean, teacher_norm.mean) and torch.equal(norm.std, teacher_norm.std)
    audits = {}
    for name, callback in [("distribution", lambda: distribution_validation(actor, DATA, samples=8192, states=16)),
                           ("teacher_agreement", lambda: teacher_agreement(actor, norm, teacher))]:
        audit_path = folder / f"{name}.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            assert audit["checkpoint_sha256"] == file_hash(folder / "best.pt")
        else:
            audit = {**callback(), "checkpoint_sha256": file_hash(folder / "best.pt")}
            save_json(audit_path, audit)
        audits[name] = audit
    tq = json.loads(QUALIFICATION.read_text())
    calibration = json.loads((DATA / "calibration.json").read_text())
    margin = .05 * (calibration["reference"]["return_mean"] - calibration["random"]["return_mean"])
    performance = None
    if all(a["passed"] for a in audits.values()):
        protocol = json.loads((DATA / "protocol.json").read_text())
        reference = load_reference(DATA, protocol)
        progress = folder / "performance_progress.json"
        old = json.loads(progress.read_text()) if progress.exists() else None
        if old:
            assert old["checkpoint_sha256"] == file_hash(folder / "best.pt")
        rows = old["rows"] if old else []
        assert [r["seed"] for r in rows] == list(range(2100000, 2100000 + len(rows)))
        for i in range(len(rows), 100):
            one = evaluate_policy(protocol["env_id"], lambda obs, g: sample_generator_raw(actor, norm, obs, 4, g, reference=reference),
                                  episodes=1, seed_base=2100000 + i, gamma=.99)
            rows.extend(one["rows"])
            save_json(progress, {"rows": rows, "steps": sum(r["length"] for r in rows),
                                "checkpoint_sha256": file_hash(folder / "best.pt")})
        performance = {"rows": rows, "episodes": 100, "gamma": .99, "cap": None,
                       "return_mean": float(np.mean([r["return"] for r in rows])), "steps": sum(r["length"] for r in rows)}
        save_json(folder / "performance.json", performance)
    passed = bool(all(a["passed"] for a in audits.values()) and performance["return_mean"] >= tq["performance"]["return_mean"] - margin)
    q = {**audits, "passed": passed, "performance": performance, "teacher_return": tq["performance"]["return_mean"],
         "margin": margin, "selected_step": state["step"], "selected_variant": state["variant"],
         "checkpoint_sha256": file_hash(folder / "best.pt"), "new_environment_steps": performance["steps"] if performance else 0,
         "family": "conditional_gaussian_mixture", "scientific_stage_passed": False, "final_test_used": False}
    save_json(path, q)
    print("mixture complete", audits["distribution"]["worst_error"], audits["teacher_agreement"]["worst_error"], passed, flush=True)
    return q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["budget", "cdf"])
    parser.add_argument("--stage", choices=["register", "train", "qualify", "run", "report"], default="run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for variant in ([args.variant] if args.variant else list(FOLDERS)):
        p = register(variant)
        from report_kappa_density_refinement import report
        report()
        try:
            if args.stage in ("train", "run"):
                train_refinement(DATA, TEACHER, QUALIFICATION, CACHE, FOLDERS[variant], p["spec"], variant,
                                 parent_last=PARENT / "last.pt" if variant == "budget" else None,
                                 parent_best=PARENT / "best.pt" if variant == "budget" else None,
                                 cdf_path=FOLDERS[variant] / "cdf_reference.pt" if variant == "cdf" else None)
            if args.stage in ("qualify", "run"):
                qualify(variant)
        except Exception as error:
            save_json(FOLDERS[variant] / "failure.json", {"time": now(), "error": str(error), "stage": args.stage})
            report()
            raise
        report()


if __name__ == "__main__":
    main()
