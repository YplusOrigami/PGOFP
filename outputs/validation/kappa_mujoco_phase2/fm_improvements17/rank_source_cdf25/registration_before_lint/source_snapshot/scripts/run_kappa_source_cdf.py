#!/usr/bin/env python3
"""Step25 changes only CDF probability labels to the known Gaussian source CDF."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from improve_kappa_fm import DATA, ROOT, now
from run_kappa_rank_students import QUALIFICATION, TEACHER, teacher_agreement

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_density_refinement import load_refinement
from rlharness.experiments.kappa_mujoco_actor import distribution_validation
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_rank_distillation import qualified_teacher
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw
from rlharness.experiments.kappa_source_cdf import train_source_cdf

FOLDER = ROOT / "rank_source_cdf25"
CACHE = ROOT / "rank_coverage22/transport_cache.pt"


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
    parent = json.loads((ROOT / "rank_cdf24/preregistered.json").read_text())
    assert not json.loads((ROOT / "rank_cdf24/qualification.json").read_text())["passed"]
    inputs = [*parent["inputs"], *[ROOT / "rank_cdf24" / name for name in ["preregistered.json", "qualification.json", "cdf_reference.pt", "summary.json"]],
              ROOT / "rank_budget23/qualification.json"]
    sources = list(dict.fromkeys([*parent["sources"], "scripts/run_kappa_source_cdf.py",
               "src/rlharness/experiments/kappa_source_cdf.py", "tests/unit/test_kappa_source_cdf.py"]))
    p = {**parent, "time": now(), "step": 25, "variant": "source_cdf", "family": "conditional_mixture_gaussian_source_cdf",
         "change": "仅把经验mid-CDF概率标签替换为同批源噪声的Gaussian CDF，阈值、掩码、模型与训练完全固定",
         "motivation": "续训60k与经验CDF辅助均未改善；数值教师是源Gaussian的单调逆CDF，现有噪声可给出连续数值教师的CDF概率，避免256标签经验排名的估计误差",
         "cdf": "按缓存源噪声排序并检查全部4096状态×4κ的教师端点单调不降；源概率为Phi(z)，Float32量化有微小影响；只约束原解码器边界以内，与24步阈值/掩码逐项相同",
         "sampling": "保持原state/ni两次randint及NLL标签；CDF阈值仍为排序教师端点，对应概率换成排序源噪声Phi(z)，不采新噪声或重新查询教师",
         "comparison_limit": "概率关系针对已合格的数值教师，不是解析MuJoCo真值，也不证明直接Best-of-κ已被精确拟合；门槛仍由独立直接样本审计。其余限制与24步相同",
         "continuation": "从与22/24相同初始化重新训练20k，未继承23/24权重；与24仅改变辅助概率标签估计方式",
         "total_updates": 20000, "inherited_updates": 0, "extra_gradient_updates": 20000,
         "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in sources}}
    save_json(path, p)
    for f in sources:
        dest = FOLDER / "source_snapshot" / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
    return p


def qualify():
    folder = FOLDER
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
    parser.add_argument("--stage", choices=["register", "train", "qualify", "run", "report"], default="run")
    args = parser.parse_args()
    torch.set_num_threads(1)
    p = register()
    from report_kappa_density_refinement import report
    report()
    try:
        if args.stage in ("train", "run"):
            train_source_cdf(DATA, TEACHER, QUALIFICATION, CACHE, FOLDER, p["spec"], "cdf", cdf_path=FOLDER / "cdf_reference.pt")
        if args.stage in ("qualify", "run"):
            qualify()
    except Exception as error:
        save_json(FOLDER / "failure.json", {"time": now(), "error": str(error), "stage": args.stage})
        report()
        raise
    report()


if __name__ == "__main__":
    main()
