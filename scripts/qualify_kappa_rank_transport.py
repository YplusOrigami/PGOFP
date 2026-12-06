#!/usr/bin/env python3
"""Separate, gated differentiable numerical teacher after learned-generator controls."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from improve_kappa_fm import CONFIRMATION, DATA, ROOT, SOURCES, now

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import distribution_validation, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_rank_transport import RankTransport, load_rank_transport
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw
from rlharness.utils.normalization import NormSnapshot

FOLDER = ROOT / "rank_transport14"
REPORT = Path("docs/algorithms/kappa_rank_transport_teacher.md")


def register():
    FOLDER.mkdir(exist_ok=True)
    path = FOLDER / "preregistered.json"
    if path.exists():
        p = json.loads(path.read_text())
        for source, sha in p["inputs"].items():
            assert file_hash(source) == sha
        for source, sha in p["sources"].items():
            check = FOLDER / "source_snapshot" / source if (FOLDER / "qualification.json").exists() else Path(source)
            assert file_hash(check) == sha
        return p
    protocol = json.loads((DATA / "protocol.json").read_text())
    inputs = [DATA / f for f in ["protocol.json", "data.npz", "data.pt", "reference.pt", "label_bank.pt", "calibration.json"]]
    inputs += [ROOT / f for f in ["step11_film/qualification.json", "alternative_quantile12/qualification.json",
                                  "step13_rank_debias/qualification.json", "rank_temperature_diagnostic/results.json"]]
    inputs += [Path(protocol["scorer_checkpoint"]), CONFIRMATION / "mean.json", CONFIRMATION / "results.json"]
    own_sources = ["scripts/qualify_kappa_rank_transport.py", "src/rlharness/experiments/kappa_rank_transport.py",
                   "tests/unit/test_kappa_rank_transport.py", "src/rlharness/experiments/kappa_student_loss.py"]
    spec = {"obs_dim": 9, "curve_transform": "soft_rank", "curve_points": 129,
            "rank_points": 2049, "rank_temperature": .0003, "transport_points": 4097}
    p = {"time": now(), "change": "固定Q软CDF数值传输教师，新增解析输入Jacobian与独立资格门槛",
         "motivation": "神经FM与量化流仍未合格，但数值解码KS=0.0322；避免把额外学习教师当作不可替代前提，为后续独立导数蒸馏路线验证可微传输。",
         "family": "numerical_rank_transport", "not_neural_fm_or_time_jvp_meanflow": True,
         "spec": spec, "trainable_parameters": 0, "original_fm_failure_and_student_gate_unchanged": True,
         "distribution_gate": "16原验证状态×6κ×8192动作，全部动作/评分KS<.05",
         "return_gate": "100个原验证种子2100000..2100099；回报>=直接教师-.05*(校准PPO-随机)",
         "jacobian_gate": "解析Jacobian通过自动微分单测；3个训练状态×4κ×32噪声均有限，κ1状态Jacobian=0，公开采样路径一致",
         "no_formal_student_or_final_test": True, "inputs": {str(f): file_hash(f) for f in inputs},
         "sources": {f: file_hash(f) for f in SOURCES + own_sources}}
    save_json(path, p)
    for source in p["sources"]:
        target = FOLDER / "source_snapshot" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    report()
    return p


def report():
    p = json.loads((FOLDER / "preregistered.json").read_text())
    q = json.loads((FOLDER / "qualification.json").read_text()) if (FOLDER / "qualification.json").exists() else None
    progress = json.loads((FOLDER / "performance_progress.json").read_text()) if (FOLDER / "performance_progress.json").exists() else None
    lines = ["# 可微数值传输教师的独立开发验证", "", f"更新：{now()}", "", f"改动：{p['change']}。", "", f"动机：{p['motivation']}", "",
             "这是冻结学习Q构造的数值教师，训练参数为0；不是神经FM或时间JVP MeanFlow通过。原失败与原学生入口守卫保留。", "",
             f"- 配置：`{json.dumps(p['spec'], ensure_ascii=False)}`。", f"- 分布门槛：{p['distribution_gate']}。",
             f"- 闭环门槛：{p['return_gate']}。", f"- 导数门槛：{p['jacobian_gate']}。"]
    if q:
        lines += [f"- 完整分布最坏KS：**{q['distribution']['worst_error']:.6f}**；教师开发门槛通过：**{q['passed']}**。",
                  f"- 新增环境步：{q['new_environment_steps']}；最终测试使用：False。"]
        if q["performance"]:
            lines += [f"- 100回合回报：{q['performance']['return_mean']:.4f}；直接教师：{q['direct_return']:.4f}；容许差：{q['margin']:.4f}。"]
    else:
        lines += [f"- 状态：进行中；已记录闭环回合数：{len(progress['rows']) if progress else 0}，尚无通过结论。"]
    lines += ["", "解析输入Jacobian由归一化目标质量、累积质量和高斯逆CDF链式法则得到；仅在已有状态上求冻结Q特征导数，不查询相邻状态或相邻κ。参考潜变量坐标中的κ1状态Jacobian为0，物理动作仍跟随冻结PPO均值/尺度。分段插值节点上的导数按实现的局部支路处理。", "",
              "范围：仅当前标量动作与原生未混合tanh-Gaussian PPO。不再训练额外生成网络；冻结Q/PPO的预训练成本仍单列。", "",
              "成本：每个新状态计算129个Q查询节点和2049个积分节点；没有部署提速结论。需要后续独立学生去除这一评分成本并通过门槛。", "",
              "只代表单开发管线、复用验证种子；不是三独立训练管线，也不代表原算法全部通过。", "",
              "复现：`.venv/bin/python scripts/qualify_kappa_rank_transport.py`。原始材料：`outputs/validation/kappa_mujoco_phase2/fm_improvements17/rank_transport14/`。"]
    REPORT.write_text("\n".join(lines) + "\n")


def main():
    torch.set_num_threads(1)
    p = register()
    if (FOLDER / "qualification.json").exists():
        report()
        print("reused qualified numerical-teacher experiment", flush=True)
        return
    checkpoint = FOLDER / "teacher.pt"
    bank = torch.load(DATA / "label_bank.pt", map_location="cpu", weights_only=False)
    norm = NormSnapshot(**bank["norm"])
    if not checkpoint.exists():
        model = RankTransport(p["spec"], load_actor_scorer(DATA)[0].base.network)
        torch.save({"kind": "rank_transport.v1", "spec": p["spec"], "actor": model.state_dict(), "norm": norm.__dict__,
                    "actor_coordinates": "ppo_residual", "dataset_sha256": file_hash(DATA / "data.npz"),
                    "reference_sha256": file_hash(DATA / "reference.pt"), "label_bank_sha256": file_hash(DATA / "label_bank.pt")}, checkpoint)
    actor = load_rank_transport(checkpoint)[0]
    jac_rows = []
    for position in [0, 123, 456]:
        obs = norm.normalize(bank["obs_raw"][position:position + 1])
        features, jf = actor.encoding_with_state_jacobian(obs)
        noise = torch.randn(32, 1, generator=torch.Generator().manual_seed(50017 + position))
        for k in [1, 2, 4, 8]:
            target, jac = actor.transport_with_jacobian(features, jf, k, noise)
            actual = torch.atanh(actor.sample(obs.expand(32, -1), k, noise=noise).clamp(-.999, .999))
            assert torch.isfinite(jac).all() and torch.isfinite(target).all()
            assert torch.allclose(target, actual, atol=1e-6)
            assert (jac[:, 0] >= 0).all()
            if k == 1:
                assert torch.equal(jac[:, 1:10], torch.zeros_like(jac[:, 1:10]))
            jac_rows.append({"train_position": position, "kappa": k, "max_abs_jacobian": float(jac.abs().max())})
    save_json(FOLDER / "jacobian_check.json", {"passed": True, "rows": jac_rows, "checkpoint_sha256": file_hash(checkpoint)})
    distribution_path = FOLDER / "distribution.json"
    if distribution_path.exists():
        distribution = json.loads(distribution_path.read_text())
        assert distribution["checkpoint_sha256"] == file_hash(checkpoint)
    else:
        distribution = {**distribution_validation(actor, DATA, samples=8192, states=16), "checkpoint_sha256": file_hash(checkpoint)}
        save_json(distribution_path, distribution)
    print("numerical transport distribution", distribution["worst_error"], flush=True)
    direct = json.loads((CONFIRMATION / "mean.json").read_text())
    calibration = json.loads((DATA / "calibration.json").read_text())
    margin = .05 * (calibration["reference"]["return_mean"] - calibration["random"]["return_mean"])
    performance = None
    if distribution["passed"]:
        protocol = json.loads((DATA / "protocol.json").read_text())
        reference = load_reference(DATA, protocol)
        rows = []
        progress_path = FOLDER / "performance_progress.json"
        if progress_path.exists():
            old = json.loads(progress_path.read_text())
            assert old["checkpoint_sha256"] == file_hash(checkpoint)
            rows = old["rows"]
        assert [r["seed"] for r in rows] == list(range(2100000, 2100000 + len(rows)))
        for i in range(len(rows), 100):
            one = evaluate_policy(protocol["env_id"], lambda obs, g: sample_generator_raw(actor, norm, obs, 4, g, reference=reference),
                                  episodes=1, seed_base=2100000 + i, gamma=.99)
            rows.extend(one["rows"])
            save_json(progress_path, {"rows": rows, "steps": sum(r["length"] for r in rows), "checkpoint_sha256": file_hash(checkpoint)})
            print("numerical transport episode", i + 1, "return", rows[-1]["return"], flush=True)
            if (i + 1) % 10 == 0:
                report()
        performance = {"rows": rows, "return_mean": float(np.mean([r["return"] for r in rows])),
                       "return_std": float(np.std([r["return"] for r in rows], ddof=1)), "episodes": 100,
                       "steps": sum(r["length"] for r in rows), "gamma": .99, "cap": None}
        save_json(FOLDER / "performance.json", performance)
    passed = bool(distribution["passed"] and performance["return_mean"] >= direct["return_mean"] - margin)
    result = {"passed": passed, "family": p["family"], "distribution": distribution, "jacobian_check_passed": True,
              "performance": performance, "direct_return": direct["return_mean"], "margin": margin,
              "checkpoint_sha256": file_hash(checkpoint), "new_environment_steps": performance["steps"] if performance else 0,
              "not_neural_fm_or_time_jvp_meanflow": True, "original_fm_gate_unchanged": True,
              "scientific_stage_passed": False, "final_test_used": False}
    save_json(FOLDER / "qualification.json", result)
    report()
    print("numerical rank teacher passed", passed, flush=True)


if __name__ == "__main__":
    main()
