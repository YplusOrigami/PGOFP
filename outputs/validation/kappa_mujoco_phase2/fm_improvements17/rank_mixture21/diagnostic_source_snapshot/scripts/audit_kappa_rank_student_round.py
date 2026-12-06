#!/usr/bin/env python3
"""Post-training fit/generalization and complete-policy timing, never a gate substitute."""

import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from improve_kappa_fm import DATA, ROOT, now
from run_kappa_rank_students import QUALIFICATION, TEACHER

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import empirical_ks, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import file_hash, load_dataset
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_rank_distillation import (
    effective_latent,
    load_distilled_student,
    qualified_teacher,
)
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw
from rlharness.experiments.kappa_residual_q import critic_condition
from rlharness.experiments.kappa_response_student import load_response_student

FOLDER = ROOT / "rank_students15/round_audit"
STUDENTS = {
    "endpoint": (ROOT / "rank_students15/endpoint", load_distilled_student),
    "sobolev": (ROOT / "rank_students15/sobolev", load_distilled_student),
    "time_jvp": (ROOT / "rank_students15/time_jvp", load_distilled_student),
    "response_endpoint": (ROOT / "rank_response19", load_response_student),
    "response_sobolev": (ROOT / "rank_response20_sobolev", load_response_student),
}


def register():
    FOLDER.mkdir(exist_ok=True)
    inputs = [TEACHER, QUALIFICATION, DATA / "reference.pt", DATA / "data.npz", DATA / "data.pt",
              DATA / "protocol.json", ROOT / "rank_students15/transport_cache.pt",
              ROOT / "rank_response19/transport_cache.pt"]
    for folder, _ in STUDENTS.values():
        inputs.extend(folder / name for name in ["best.pt", "last.pt", "qualification.json", "preregistered.json"]
                      if (folder / name).exists())
        assert (folder / "qualification.json").exists(), "all five audits must finish first"
    sources = [__file__, "src/rlharness/experiments/kappa_rank_distillation.py",
               "src/rlharness/experiments/kappa_response_student.py",
               "src/rlharness/experiments/kappa_rank_transport.py"]
    # Absolute script names are normalized so archived sources remain portable.
    sources = [str(Path(path).resolve().relative_to(Path.cwd())) for path in sources]
    p = {"time": now(), "diagnostic_only": True,
         "motivation": "分布门槛失败；区分训练条件拟合、源噪声记忆与未见状态泛化，再决定后续改动，避免只按代理KS增加模型。",
         "selection": "训练bank用seed55017抽32状态；验证使用原16资格状态seed12017；不据此重新选择检查点",
         "fresh_samples": 2048, "cached_samples": 256, "noise_seed": 56017,
         "metric": "解码器裁剪后的PPO残差潜变量KS和耦合RMSE；不含Q评分，不替代96项动作/评分正式门槛",
         "timing": "CPU单线程batch1；全部策略包含采样、状态归一化、PPO解码、固定Q特征/探针和生成；20次暖身、7组各50次，轮次交替策略顺序",
         "interpretation": "开发后诊断，单管线描述性结果；不进行回报模拟、不读取封存test，不反向改动训练或验收",
         "inputs": {str(path): file_hash(path) for path in inputs},
         "sources": {path: file_hash(path) for path in sources}, "new_environment_steps": 0,
         "final_test_used": False}
    path = FOLDER / "preregistered.json"
    if path.exists():
        old = json.loads(path.read_text())
        p["time"] = old["time"]
        assert p == old, "post-training diagnostic inputs changed"
    else:
        save_json(path, p)
        for source in sources:
            target = FOLDER / "source_snapshot" / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return p


@torch.no_grad()
def fitting(p, students, teacher, norm, cache, arrays, metadata):
    train = np.random.default_rng(55017).choice(len(cache["indices"]), 32, replace=False)
    validation = np.random.default_rng(12017).choice(metadata["splits"]["validation"], 16, replace=False)
    rows = []
    for split, positions in [("train_cached_noise", train), ("train_fresh_noise", train), ("validation_fresh_noise", validation)]:
        for position, index in enumerate(positions):
            raw = (cache["obs_raw"][index:index + 1] if split.startswith("train")
                   else torch.as_tensor(arrays["obs"][index:index + 1]))
            obs = norm.normalize(raw)
            encoded = teacher.encoder.features(obs)
            features = {name: actor.features(obs) for name, actor in students.items()}
            for j, kappa in enumerate(cache["train_kappas"]):
                noise = (cache["noise"][index, j] if split == "train_cached_noise" else
                         torch.randn(p["fresh_samples"], 1, generator=torch.Generator().manual_seed(p["noise_seed"] + position)))
                target = (cache["targets"][index, j] if split == "train_cached_noise" else
                          effective_latent(teacher.latent_from_features(encoded, kappa, noise).float()))
                for name, actor in students.items():
                    phi = features[name].expand(len(noise), -1)
                    prediction = effective_latent(actor.net.one_step(noise, actor.flow.condition(phi, kappa)))
                    rows.append({"student": name, "split": split,
                                 "index": int(cache["indices"][index]) if split.startswith("train") else int(index),
                                 "kappa": kappa, "latent_ks": empirical_ks(prediction[:, 0].numpy(), target[:, 0].numpy()),
                                 "coupled_latent_rmse": float((prediction - target).square().mean().sqrt())})
            print("fit audit", split, position + 1, "/", len(positions), flush=True)
    summaries = []
    for name in students:
        for split in ["train_cached_noise", "train_fresh_noise", "validation_fresh_noise"]:
            group = [r for r in rows if r["student"] == name and r["split"] == split and r["kappa"] > 1]
            summaries.append({"student": name, "split": split, "conditions_excluding_identity": len(group),
                              "median_ks": float(np.median([r["latent_ks"] for r in group])),
                              "worst_ks": max(r["latent_ks"] for r in group),
                              "median_rmse": float(np.median([r["coupled_latent_rmse"] for r in group]))})
    return {"rows": rows, "summaries": summaries, "diagnostic_only": True, "new_environment_steps": 0}


@torch.no_grad()
def timing(students, teacher, norm, raw):
    protocol = json.loads((DATA / "protocol.json").read_text())
    reference = load_reference(DATA, protocol)
    scorer = load_actor_scorer(DATA)[0]
    generators = {name: torch.Generator().manual_seed(57017) for name in ["ppo", "direct_best4", "numerical_teacher", *students]}

    def direct(obs, g):
        pool = reference.sample(obs, 4, g)
        score = scorer.min_q(critic_condition(scorer, norm, obs), pool)
        return pool[torch.arange(len(obs)), score.argmax(-1)]

    callbacks = {"ppo": lambda obs, g: reference.sample(obs, 1, g)[:, 0], "direct_best4": direct,
                 "numerical_teacher": lambda obs, g: sample_generator_raw(teacher, norm, obs, 4, g, reference=reference)}
    callbacks.update({name: (lambda obs, g, actor=actor: sample_generator_raw(actor, norm, obs, 4, g, reference=reference))
                      for name, actor in students.items()})
    # Warm all paths before measuring. Reuse the same ten existing training states.
    for name, callback in callbacks.items():
        for i in range(20):
            result = callback(raw[i % len(raw):i % len(raw) + 1], generators[name])
            assert result.shape == (1, 1) and torch.isfinite(result).all()
    elapsed = {name: [] for name in callbacks}
    names = list(callbacks)
    for repeat in range(7):
        for name in names[repeat:] + names[:repeat]:
            callback, g = callbacks[name], generators[name]
            start = time.perf_counter_ns()
            for i in range(50):
                callback(raw[i % len(raw):i % len(raw) + 1], g)
            elapsed[name].append((time.perf_counter_ns() - start) / 1e6 / 50)
    rows = [{"policy": name, "batch1_ms_by_repeat": values, "median_ms": float(np.median(values)),
             "min_ms": min(values), "max_ms": max(values)} for name, values in elapsed.items()]
    return {"hardware": platform.machine(), "processor": platform.processor(), "torch": torch.__version__,
            "threads": torch.get_num_threads(), "batch": 1, "warmup": 20, "repeats": 7, "calls_per_repeat": 50,
            "rows": rows, "includes_frozen_feature_cost": True, "includes_ppo_decoding": True,
            "other_training_finished": True, "scope": "CPU Python调用端到端策略时间，不包含环境step；不是GPU/编译部署基准",
            "new_environment_steps": 0}


def main():
    torch.set_num_threads(1)
    p = register()
    if (FOLDER / "results.json").exists():
        print("post-training audit already complete", flush=True)
        return
    teacher, norm, _ = qualified_teacher(DATA, TEACHER, QUALIFICATION)
    cache = torch.load(ROOT / "rank_students15/transport_cache.pt", weights_only=False)
    arrays, metadata, _ = load_dataset(DATA / "data.npz")
    students = {name: loader(folder / "best.pt")[0] for name, (folder, loader) in STUDENTS.items()}
    fit = fitting(p, students, teacher, norm, cache, arrays, metadata)
    save_json(FOLDER / "fitting.json", fit)
    cost = timing(students, teacher, norm, cache["obs_raw"][:10])
    save_json(FOLDER / "latency.json", cost)
    save_json(FOLDER / "results.json", {"time": now(), "fitting": fit, "latency": cost,
              "diagnostic_only": True, "new_environment_steps": 0, "scientific_stage_passed": False, "final_test_used": False})
    print(json.dumps({"fit": fit["summaries"], "latency": cost["rows"]}), flush=True)


if __name__ == "__main__":
    main()
