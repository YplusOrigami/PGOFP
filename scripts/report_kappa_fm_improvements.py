#!/usr/bin/env python3
"""Verify archived experiments, plot development results, and reconcile reports."""

import argparse
import json
import os
import platform
import re
import shutil
import sys
from pathlib import Path

import gymnasium
import mujoco
import numpy as np
import torch
from improve_kappa_fm import BASE, DATA, REPORT, ROOT, now, render_report

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_fm_improvements import load_feature_flow
from rlharness.experiments.kappa_mujoco_actor import load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import file_hash, load_dataset
from rlharness.experiments.kappa_paired_evaluation import paired_comparison
from rlharness.experiments.kappa_quantile_flow import load_quantile_flow
from rlharness.experiments.kappa_rank_transport import load_rank_transport


def verify_new_archive(folder):
    p = json.loads((folder / "preregistered.json").read_text())
    for path, sha in p["inputs"].items():
        assert file_hash(path) == sha, path
    for path, sha in p["sources"].items():
        assert file_hash(folder / "source_snapshot" / path) == sha, path
    return p


def verify_other_family(folder, filename, loader, bank, scorer, data):
    p = verify_new_archive(folder)
    q = json.loads((folder / "qualification.json").read_text())
    assert file_hash(folder / filename) == q["checkpoint_sha256"]
    actor, norm, state = loader(folder / filename)
    assert state["label_bank_sha256"] == file_hash(DATA / "label_bank.pt")
    if "dataset_sha256" in state:
        assert state["dataset_sha256"] == file_hash(DATA / "data.npz")
        assert state["reference_sha256"] == file_hash(DATA / "reference.pt")
    assert torch.equal(norm.mean, bank["norm"]["mean"]) and torch.equal(norm.std, bank["norm"]["std"])
    assert state["actor_coordinates"] == "ppo_residual"
    network = actor.encoder.score_network if actor.method == "rank_transport" else actor.score_network
    assert all(torch.equal(v, scorer.state_dict()[key].double()) for key, v in network.state_dict().items())
    noise = torch.tensor([[-1.], [0.], [1.]])
    assert torch.equal(actor.sample(norm.normalize(bank["obs_raw"][:3]), 1, noise=noise), noise.tanh())
    assert {r["index"] for r in q["distribution"]["rows"]}.issubset(set(data["splits"]["validation"].tolist()))
    assert q["passed"] == bool(q["distribution"]["passed"] and q["performance"] is not None
                                and q["performance"]["return_mean"] >= q["direct_return"] - q["margin"])
    if q["performance"]:
        performance = q["performance"]
        assert performance["episodes"] == 100 and performance["gamma"] == .99 and performance["cap"] is None
        assert [r["seed"] for r in performance["rows"]] == list(range(2100000, 2100100))
        assert sum(r["length"] for r in performance["rows"]) == q["new_environment_steps"] == performance["steps"]
        assert all((r["terminated"] or r["truncated"]) and not r["externally_capped"] for r in performance["rows"])
        assert np.isclose(performance["return_mean"], np.mean([r["return"] for r in performance["rows"]]))
    else:
        assert q["new_environment_steps"] == 0
    return {"protocol": p, "qualification": q, "norm_and_frozen_q_verified": True,
            "checkpoint": str(folder / filename), "archive_hashes_verified": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-log", type=Path, required=True)
    parser.add_argument("--lint-log", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    tests_text = args.tests_log.read_text()
    match = re.search(r"(\d+) passed, (\d+) deselected", tests_text)
    if match is None or re.search(r"\d+ failed", tests_text):
        raise ValueError("a successful complete regression log is required")
    if "All checks passed!" not in args.lint_log.read_text():
        raise ValueError("successful scoped lint log is required")
    bank = torch.load(DATA / "label_bank.pt", map_location="cpu", weights_only=False)
    _, data, _ = load_dataset(DATA / "data.npz")
    assert set(bank["indices"].tolist()).issubset(set(data["splits"]["train"].tolist()))
    scorer = load_actor_scorer(DATA)[0].base.network
    rows = []
    for folder in sorted(ROOT.glob("step*")):
        if not (folder / "preregistered.json").exists():
            continue
        p = json.loads((folder / "preregistered.json").read_text())
        q = json.loads((folder / "qualification.json").read_text())
        for path, sha in p["input_sha256"].items():
            assert file_hash(path) == sha, path
        for path, sha in p["source_sha256"].items():
            assert file_hash(folder / "source_snapshot" / path) == sha, path
        assert file_hash(folder / "best.pt") == q["checkpoint_sha256"]
        model, norm, state = load_feature_flow(folder / "best.pt")
        assert state["label_bank_sha256"] == file_hash(DATA / "label_bank.pt")
        assert torch.equal(norm.mean, bank["norm"]["mean"])
        assert torch.equal(norm.std, bank["norm"]["std"])
        assert norm.clip == bank["norm"]["clip"] and norm.version == bank["norm"]["version"]
        assert state["actor_coordinates"] == "ppo_residual"
        assert {row["index"] for row in q["distribution"]["rows"]}.issubset(set(data["splits"]["validation"].tolist()))
        if model.feature_mode != "state":
            assert all(torch.equal(v, scorer.state_dict()[key].double())
                       for key, v in model.score_network.state_dict().items())
            assert all(not parameter.requires_grad for parameter in model.score_network.parameters())
        if p["spec"]["anchor"]:
            noise = torch.tensor([[-1.], [0.], [1.]])
            assert torch.equal(model.sample(norm.normalize(bank["obs_raw"][:3]), 1, noise=noise), noise.tanh())
        assert q["passed"] == bool(q["distribution"]["passed"] and q["performance"] is not None
                                    and q["performance"]["return_mean"] >= q["direct_return"] - q["margin"])
        if p["spec"].get("starting_step"):
            parent = ROOT / p["spec"]["comparison_parent"]
            parent_history = torch.load(parent / "last.pt", weights_only=False)["history"]
            last = torch.load(folder / "last.pt", weights_only=False)
            assert last["history"][:len(parent_history)] == parent_history
            assert last["step"] == p["spec"]["steps"]
            assert all(int(v["step"]) == last["step"] for v in last["optimizer"]["state"].values())
        rows.append({"step": folder.name, "change": p["change"], "motivation": p["motivation"],
                     "worst_ks": q["distribution"]["worst_error"], "passed": q["passed"],
                     "parameters": sum(v.numel() for v in model.flow.parameters()),
                     "selected_step": q["selected_step"], "selected_variant": q["selected_variant"],
                     "new_environment_steps": q["new_environment_steps"],
                     "input_and_snapshot_hashes_verified": True,
                     "training_updates": p["spec"]["steps"] - p["spec"].get("starting_step", 0)})
    best = min(rows, key=lambda row: row["worst_ks"])
    qualified = any(row["passed"] for row in rows)
    quantile = verify_other_family(ROOT / "alternative_quantile12", "best.pt", load_quantile_flow, bank, scorer, data)
    numerical = verify_other_family(ROOT / "rank_transport14", "teacher.pt", load_rank_transport, bank, scorer, data)
    numerical_q = numerical["qualification"]
    exported_teacher = None
    if numerical_q["passed"]:
        source_path = ROOT / "rank_transport14/teacher.pt"
        export_path = ROOT / "rank_transport14/qualified_teacher.pt"
        qualification_sha = file_hash(ROOT / "rank_transport14/qualification.json")
        if not export_path.exists():
            exported = torch.load(source_path, map_location="cpu", weights_only=False)
            exported.update(qualification=numerical_q, qualification_sha256=qualification_sha,
                            source_teacher_sha256=file_hash(source_path))
            torch.save(exported, export_path)
        exported = torch.load(export_path, map_location="cpu", weights_only=False)
        source = torch.load(source_path, map_location="cpu", weights_only=False)
        assert exported["qualification_sha256"] == qualification_sha
        assert exported["source_teacher_sha256"] == file_hash(source_path)
        assert all(torch.equal(v, source["actor"][key]) for key, v in exported["actor"].items())
        exported_teacher = {"path": str(export_path), "sha256": file_hash(export_path)}
        numerical["qualified_artifact"] = exported_teacher
    descriptive = None
    if numerical_q["performance"]:
        direct_path = BASE / "ensemble_fqe17/closed_loop_confirmation100/mean.json"
        descriptive = paired_comparison(numerical_q["performance"], json.loads(direct_path.read_text()), seed=52017, repeats=10000)
        save_json(ROOT / "rank_transport14/paired_descriptive.json", {
            "post_hoc_descriptive_only": True, "not_used_for_qualification": True,
            "fixed_100_episodes_no_independent_training_seed_claim": True, "comparison": descriptive,
            "teacher_checkpoint_sha256": numerical_q["checkpoint_sha256"], "baseline_sha256": file_hash(direct_path)})
    assert numerical_q["jacobian_check_passed"]
    assert json.loads((ROOT / "rank_transport14/jacobian_check.json").read_text())["checkpoint_sha256"] == numerical_q["checkpoint_sha256"]
    information = json.loads((ROOT / "rank_feature_information_diagnostic/results.json").read_text())
    temperature = json.loads((ROOT / "rank_temperature_diagnostic/results.json").read_text())
    fit = json.loads((ROOT / "quantile_training_fit_diagnostic/results.json").read_text())
    for folder in ["rank_feature_information_diagnostic", "rank_temperature_diagnostic", "quantile_training_fit_diagnostic"]:
        verify_new_archive(ROOT / folder)
    total_environment_steps = sum(row["new_environment_steps"] for row in rows) + quantile["qualification"]["new_environment_steps"] + numerical_q["new_environment_steps"]
    aggregate_path = BASE / "results.json"
    aggregate = json.loads(aggregate_path.read_text())
    previous_steps = aggregate.get("followups", {}).get("fm_improvements17", {}).get("new_environment_steps", 0)
    delta_steps = total_environment_steps - previous_steps
    assert delta_steps >= 0
    cumulative_steps = aggregate["cumulative_double_pendulum_environment_steps"] + delta_steps
    axes_path = ROOT / "condition_axes_diagnostic/results.json"
    axes = json.loads(axes_path.read_text())
    assert len(axes["experiments"]) == 4 and axes["new_environment_steps"] == 0
    for folder in (ROOT / "condition_axes_diagnostic").glob("states*"):
        p = json.loads((folder / "preregistered.json").read_text())
        for path, sha in p["inputs"].items():
            assert file_hash(path) == sha
        for path, sha in p["sources"].items():
            assert file_hash(folder / "source_snapshot" / path) == sha
    latency_path = ROOT / "whole_policy_latency_diagnostic.json"
    latency = json.loads(latency_path.read_text())
    for path, sha in latency["checkpoints"].items():
        assert file_hash(path) == sha
    semantics_folder = ROOT / "label_semantics_recheck"
    semantics = json.loads((semantics_folder / "results.json").read_text())
    semantics_recipe = json.loads((semantics_folder / "preregistered.json").read_text())
    for path, sha in semantics_recipe["inputs"].items():
        assert file_hash(path) == sha
    for path, sha in semantics_recipe["sources"].items():
        assert file_hash(semantics_folder / "source_snapshot" / path) == sha
    assert json.loads((ROOT / "diagnostic_archive/grid_teacher_recheck.json").read_text())["all_distribution_rows_identical"]
    if not qualified:
        assert not (DATA / "transport_cache.pt").exists()
        assert not list(DATA.glob("student*/summary.json"))
    checks = ROOT / "checks"
    checks.mkdir(exist_ok=True)
    shutil.copy2(args.tests_log, checks / "regression.log")
    shutil.copy2(args.lint_log, checks / "lint.log")
    save_json(checks / "verification.json", {
        "time": now(), "rows": rows, "best": best,
        "alternative_quantile": quantile, "numerical_teacher": numerical,
        "regression": {"passed": int(match[1]), "deselected": int(match[2]), "log_sha256": file_hash(checks / "regression.log")},
        "runtime": {"python": platform.python_version(), "python_executable": sys.executable,
                    "torch": torch.__version__, "numpy": np.__version__, "gymnasium": gymnasium.__version__,
                    "mujoco": mujoco.__version__, "device": "cpu", "torch_threads": torch.get_num_threads(),
                    "float32_matmul_precision": torch.get_float32_matmul_precision()},
        "lint": {"passed": True, "ignored": "EXE002: executable-bit metadata on this external volume",
                 "log_sha256": file_hash(checks / "lint.log")},
        "training_states_from_train_only": True, "audit_states_from_validation_only": True,
        "teacher_frozen_q_exact": True, "native_kappa1_anchor_exact": True,
        "continuation_adam_steps_and_parent_history_verified": True,
        "condition_axis_recipes_and_archives_verified": True,
        "diagnostic_sha256": {str(f): file_hash(f) for f in ROOT.glob("*diagnostic.json") if not f.name.startswith("._")},
        "condition_axes_results_sha256": file_hash(axes_path),
        "label_semantics_recheck_sha256": file_hash(semantics_folder / "results.json"),
        "new_environment_steps": total_environment_steps,
        "cumulative_double_pendulum_environment_steps": cumulative_steps,
        "scientific_stage_passed": False, "final_test_used": False,
        "report_source_sha256": file_hash(Path(__file__))})

    os.environ.setdefault("MPLCONFIGDIR", str(checks / "matplotlib_cache"))
    os.environ.setdefault("XDG_CACHE_HOME", str(checks / "font_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.7))
    labels = ["Initial"] + [row["step"].split("_")[0].replace("step", "") for row in rows]
    values = [.7425537109375] + [row["worst_ks"] for row in rows]
    colors = ["#a3abb5"] * len(values)
    colors[1 + rows.index(best)] = "#2268aa"
    ax.bar(labels, values, color=colors)
    ax.axhline(.05, color="#b64242", linestyle="--", label="Gate: every action/score KS < 0.05")
    for i, value in enumerate(values):
        ax.text(i, value + .012, f"{value:.3f}", ha="center", fontsize=9)
    ax.set(ylabel="Worst action/score KS", xlabel="Controlled development trial", ylim=(0, .93),
           title="Conditional FM: 16 development states × 6 strengths × 8192 draws")
    ax.legend(loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "fm_improvements.png", dpi=160)
    fig.savefig(ROOT / "fm_improvements.svg")
    plt.close(fig)

    render_report()
    result = json.loads((ROOT / "results.json").read_text())
    result.update(best_trial=best["step"], best_development_worst_ks=best["worst_ks"],
                  teacher_qualified=qualified, total_updates=sum(row["training_updates"] for row in rows),
                  total_development_controls=len(rows) + 2, learned_generator_controls=len(rows) + 1,
                  alternative_quantile=quantile, numerical_rank_transport=numerical,
                  numerical_teacher_qualified=numerical_q["passed"], new_environment_steps=total_environment_steps,
                  qualified_numerical_teacher=exported_teacher,
                  verification="checks/verification.json")
    save_json(ROOT / "results.json", result)
    report = REPORT.read_text()
    table = ["## 本轮结果一览", "", "| 步骤 | 改动 | 最坏KS | 通过 |", "|---|---|---:|:---:|",
             "| 基线 | 原状态条件FM | 0.742554 | 否 |"]
    table += [f"| {row['step']} | {row['change']} | {row['worst_ks']:.6f} | {'是' if row['passed'] else '否'} |" for row in rows]
    table += ["", "![开发分布误差](../../outputs/validation/kappa_mujoco_phase2/fm_improvements17/fm_improvements.png)", ""]
    report = report.replace("## step01_rich", "\n".join(table) + "\n## step01_rich", 1)
    report += "\n## 条件轴分拆诊断\n\n每组固定5k更新、batch2048、128³与同一Q软排名特征，纯FM损失；复用训练标签。1状态组检查该训练状态，32状态组仅检查固定4个训练状态；均用新抽取的8192直接教师动作作比较。所有结果均为训练诊断，不替代正式门槛。\n\n"
    report += "| 训练状态数 | 训练κ档数 | 已见κ最坏KS | 含未见κ最坏KS |\n|---:|---:|---:|---:|\n"
    for e in axes["experiments"]:
        report += f"| {e['states']} | {len(e['kappas'])} | {e['worst_seen_kappa_ks']:.6f} | {e['worst_all_kappa_ks']:.6f} |\n"
    report += "\n动机：在单条件可学后，分拆状态与κ变化，避免把所有失败都归因于κ输入。一个状态配四档κ可达0.0371，32状态组仍有明显误差，支持优先定位跨状态拟合；固定总预算也降低了每条件曝光，不能据此单独证明容量不足。\n"
    report += "\n## 完整策略时延诊断\n\nCPU单线程、单状态、κ4，15次预热后150次计时，包含PPO、Q条件编码、64次速度场求值和解码；有并发训练负载，因此只能作成本诊断。模型尚未合格，不能用下表声称部署收益。\n\n"
    report += "| 策略 | 中位数(ms) | P95(ms) |\n|---|---:|---:|\n"
    for e in latency["rows"]:
        report += f"| {e['policy']} | {e['median_ms']:.4f} | {e['p95_ms']:.4f} |\n"
    report += "\nQ曲线条件改善了分布拟合，但增加了推理成本；只有后续学生去掉该评分编码成本并通过分布与闭环验证后，才能评价单步部署收益。\n"
    report += ("\n## 归档来源复核\n\n原网格诊断记录了代码格式化前的源哈希；旧结果保存在diagnostic_archive，当前代码重跑后96个分布条件逐项完全一致。"
               f"原临时标签核查缺少随机数配方，因此保留原记录，并用显式seed=48017在相同32个训练位置重新核查128个条件；最坏KS={semantics['worst_ks']:.6f}，完整协议及源码在label_semantics_recheck。上述复核均未改动任何训练输入或历史模型。\n")
    report += "\n## 工程修改及动机\n\n- 新增独立实验驱动、输入与源代码快照、事件日志和统一汇总，保证每步原因与失败可追溯；保留历史基线。\n- Q特征在训练时分块缓存以控制内存，输入求导时保留真实计算图；冻结编码器不参与EMA平均，避免评分器漂移。\n- 完整保存模型、EMA、Adam与两路RNG，并用模拟中断测试逐项比较；增加训练预算时从新目录延续，避免重新初始化造成不公平比较。\n- 统一报告分布门槛与真实推理成本，明确开发验证复用和未运行的学生/封存测试，防止把诊断误写成算法通过。\n"
    report += "\n## 本轮继续：11—14步与方法边界\n\n"
    report += (f"11：FiLM分离条件与噪声/时间，207,193参数对照207,361，相差0.08%；最坏KS=0.196533，未改善原最佳。\n\n"
               f"12：单步单调量化流，参数近似匹配但改为密度加权端点训练；最坏KS={quantile['qualification']['distribution']['worst_error']:.6f}。这是独立生成模型对照，不是FM或时间JVP MeanFlow；详见[量化流报告](kappa_quantile_control.md)。\n\n")
    report += "量化流训练状态的CDF重建诊断：\n\n| κ | 中位KS | P95 | 最坏KS |\n|---:|---:|---:|---:|\n"
    for e in fit["rows"]:
        report += f"| {e['kappa']:g} | {e['median']:.6f} | {e['p95']:.6f} | {e['worst']:.6f} |\n"
    report += "\n这同时显示训练拟合误差与验证泛化差距；不支持仅把失败归因于未见状态。\n\n无训练生成网络的数值解码，分拆特征分辨率和软排名偏差：\n\n| 相对温度 | 查询点 | 最坏KS |\n|---:|---:|---:|\n"
    for t, diagnostic in [(.003, information), (.0003, temperature)]:
        for e in diagnostic["rows"]:
            report += f"| {t:g} | {e['points']} | {e['distribution']['worst_error']:.6f} |\n"
    report += ("\n动机：129→513查询点几乎不改变原偏差，降低温度才使数值解码低于门槛；原始目标仍是冻结PPO/均值Q的直接Best-of-κ。"
               "13：仅把原最佳256³ FM温度.003降至.0003，其余条件保持不变；完整KS=0.302612，未改善。上述数值解码通过不计为神经FM通过。\n\n")
    report += (f"14：新增可微数值传输教师与解析输入Jacobian，训练参数为0。分布最坏KS={numerical_q['distribution']['worst_error']:.6f}，"
               f"独立教师开发门槛通过={numerical_q['passed']}；原FM学生入口仍拒绝该不同类型。详见[数值教师报告](kappa_rank_transport_teacher.md)。\n\n")
    report += "此数值教师限定当前标量动作与原生未混合tanh-Gaussian PPO；参考潜变量坐标中κ1状态Jacobian为0，物理动作仍随冻结PPO均值/尺度变化。不声称高维动作结果已验证。\n\n"
    if numerical_q["performance"]:
        report += (f"固定100验证种子的回报={numerical_q['performance']['return_mean']:.4f}，直接教师={numerical_q['direct_return']:.4f}，"
                   f"容许差={numerical_q['margin']:.4f}。这是预先固定的开发回报容差检查，不能声称优于直接教师；新增模拟器交互={numerical_q['new_environment_steps']:,}。\n\n")
        ci = descriptive["metrics"]["return"]["paired_bootstrap_95ci"]
        report += (f"数值教师减直接教师的配对平均回报差={descriptive['metrics']['return']['mean_difference']:.4f}，"
                   f"描述性95% bootstrap区间=[{ci[0]:.4f}, {ci[1]:.4f}]。这是事后诊断，不参与门槛；验证种子被复用，不能解释为独立训练或最终测试推断。\n\n")
    report += "原神经FM、时间JVP MeanFlow、正式学生及三独立训练管线均未因此获得通过结论。下一项问题是使用单独合格教师和匹配数据对照端点/导数学生，同时移除学生的Q网格推理成本。\n"
    if exported_teacher:
        report += f"\n合格数值教师快照：`{exported_teacher['path']}`，SHA256=`{exported_teacher['sha256']}`；包含资格记录及原始教师校验信息。\n"
    report += ("\n## 适用范围与验证\n\n"
               "本轮反复使用同一开发验证集选方案，16状态检查是开发门槛，不能解释为未参与调参的最终测试。封存测试与三个独立完整训练管线仍未运行。\n\n"
               "step04起加入冻结Q条件编码器；step06起每个新状态评估129个查询动作和2049个积分动作，再执行64次速度网络求值。训练时编码器特征已缓存。这里没有获得部署提速结论，完整推理成本须连同PPO、Q编码器一起计量。\n\n"
               f"本轮完成{len(rows)}步多条件对照，共新增{sum(row['training_updates'] for row in rows):,}次梯度更新（续训不重复计算父实验）；另有单条件5k及条件轴诊断。每步均独立保存登记、输入哈希、源代码快照、最佳/最后检查点与审计。最优为{best['step']}，最坏KS={best['worst_ks']:.6f}；门槛仍为0.05。\n\n"
               f"软件回归{match[1]}项通过、{match[2]}项slow排除；定向静态检查通过。另验证了带端点监督的中断恢复：模型、优化器、EMA及两路RNG逐项完全一致。输入/快照/检查点哈希、冻结Q、训练/验证划分和κ1恒等边界已核对，结果保存在checks/verification.json。\n\n"
               f"本目录累计新增环境步数{total_environment_steps:,}；双摆开发交互累计{cumulative_steps:,}。梯度训练不访问模拟器；数值教师的100回合资格验证单独计费。尚未合格的多条件FM不会启动原正式学生入口。\n\n"
               "复现：`.venv/bin/python scripts/improve_kappa_fm.py --stage auto`；随后`.venv/bin/python scripts/continue_kappa_fm_capacity.py`复现续训；已完成实验核对历史快照后复用结果，不覆盖既有失败。条件轴诊断：`.venv/bin/python scripts/diagnose_kappa_condition_axes.py`。完整报告：`.venv/bin/python scripts/report_kappa_fm_improvements.py --tests-log <完整回归日志> --lint-log <静态检查日志>`。\n")
    REPORT.write_text(report)

    main_report = Path("docs/algorithms/kappa_mujoco_phase2.md")
    text = main_report.read_text()
    original = text.split("\n\n", 2)[1]
    replacement = ("已完成接口实现、5k数据冒烟、FQE及直接教师验证，并开始单开发管线蒸馏。"
                   "**直接Best-of-4均值教师通过72.1875%的FQE排序门槛和新100种子的闭环增益门槛；"
                   f"自主完成{len(rows)}轮FM改进后，最佳开发分布最坏KS从0.7426降至{best['worst_ks']:.4f}，仍未达到0.05，正式学生训练尚未启动。** "
                   f"另建的可微数值教师分布KS={numerical_q['distribution']['worst_error']:.4f}，独立开发门槛通过={numerical_q['passed']}；它不代表神经FM或时间JVP MeanFlow通过。三个独立完整管线和封存测试均未运行；第一阶段解析蒸馏结论保持原样。")
    text = text.replace(original, replacement, 1)
    marker = "\n本轮自主改进工程复核："
    text = text.split(marker)[0]
    text += (f"{marker}{match[1]}项非slow回归通过、{match[2]}项slow排除；"
             "完整日志、实验输入/源快照/模型哈希及中断恢复复核见 `outputs/validation/kappa_mujoco_phase2/fm_improvements17/checks/`。"
             f"本目录新增环境交互{total_environment_steps:,}步，双摆开发交互累计{cumulative_steps:,}步。\n")
    main_report.write_text(text)
    aggregate["latest_followup"] = {"experiment": "fm_improvements17", "status": "development_batch_complete",
                                     "trials": len(rows), "fm_updates": result["total_updates"], "best_trial": best["step"],
                                     "total_development_controls": len(rows) + 2,
                                     "fm_worst_ks": best["worst_ks"], "new_environment_steps": result["new_environment_steps"],
                                     "numerical_teacher_qualified": numerical_q["passed"],
                                     "students_started": False, "results": "fm_improvements17/results.json"}
    aggregate.setdefault("followups", {})["fm_improvements17"] = {
        **aggregate["latest_followup"], "results_sha256": file_hash(ROOT / "results.json"),
        "verification": "fm_improvements17/checks/verification.json", "scientific_stage_passed": False}
    aggregate["current_gate"] = f"FM action/score KS {best['worst_ks']:.7f} >= .05; scientific student training blocked" if not qualified else "FM qualified; student validation pending"
    if numerical_q["passed"]:
        aggregate["current_gate"] = "Original neural FM remains unqualified; numerical teacher passed independent gates; alternate student development pending"
    aggregate["fm_teacher_qualified"] = qualified
    aggregate["numerical_rank_teacher_qualified"] = numerical_q["passed"]
    aggregate["cumulative_double_pendulum_environment_steps"] = cumulative_steps
    save_json(aggregate_path, aggregate)
    print(json.dumps({"trials": len(rows), "best": best, "tests_passed": int(match[1]), "teacher_qualified": qualified}), flush=True)


if __name__ == "__main__":
    main()
