#!/usr/bin/env python3
"""Local phase-2 development: frozen PPO data, FQE validation gates and scalar actors."""

import argparse
import csv
import json
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gymnasium as gym
import mujoco
import numpy as np
import torch

from rlharness.algorithms.best_of_kappa import best_of_kappa
from rlharness.algorithms.best_of_kappa.learner import Reference
from rlharness.algorithms.best_of_kappa.ppo_reference import PPOReference
from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import (
    choose_scorer,
    distribution_validation,
    evaluate_generator,
    load_generator,
    train_fm,
    train_student,
)
from rlharness.experiments.kappa_mujoco_data import collect_fixed_dataset, evaluate_policy, file_hash
from rlharness.experiments.kappa_mujoco_fqe import fit_fqe, load_fqe, load_reference, qualify_fqe
from rlharness.experiments.kappa_residual_q import critic_condition

BASE = Path("outputs/validation/kappa_mujoco_phase2")
PRIORS = Path("artifacts/priors/mujoco_prior_beta_30k_v1")


def prepare(root, smoke=False, reference_path=None, env_id=None, seed=17):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "protocol.json").exists():
        p = json.loads((root / "protocol.json").read_text())
        if smoke and p["scientific_acceptance"]:
            raise ValueError("existing run is scientific; use a new smoke output directory")
        if reference_path and str(reference_path) != p["reference_artifact"]:
            raise ValueError("fixed reference path changed")
        if env_id and env_id != p["env_id"]:
            raise ValueError("fixed environment changed")
    else:
        env_id = env_id or ("InvertedPendulum-v5" if smoke else "InvertedDoublePendulum-v5")
        reference_path = reference_path or (
            PRIORS / "attempts/inverted_pendulum_e7c44a41/inverted_pendulum_ppo_seed100/stage_500000"
            if smoke
            else PRIORS / "inverted_double_pendulum_ppo_seed100/stage_500000"
        )
        env = gym.make(env_id)
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]
        env.close()
        if action_dim != 1:
            raise ValueError(
                "Phase 2A requires scalar actions; multidimensional matching is a separate experiment"
            )
        reference = PPOReference.from_artifact(reference_path, env_id, obs_dim, action_dim)
        p = {
            "kind": "mujoco_phase2_smoke" if smoke else "mujoco_phase2_development",
            "env_id": env_id,
            "seed": seed,
            "reference_artifact": str(reference_path),
            "reference_hash": reference.artifact_hash,
            "exploration": 0.0,
            "data_steps": 5000 if smoke else 50000,
            "collection_episode_cap": 200 if smoke else None,
            "train_kappas": [1, 2, 4, 8],
            "evaluation_kappas": [1, 2, 3, 4, 6, 8],
            "deploy_kappa": 4,
            "gamma": 0.99,
            "target_tau": 0.005,
            "fqe_samples": 8,
            "fqe_hidden": [256, 256],
            "fqe_lr": 0.0003,
            "fqe_steps": 500 if smoke else 20000,
            "fqe_max_steps": 500 if smoke else 50000,
            "fqe_batch": 256,
            "actor_hidden": [128, 128, 128],
            "probe_states": 4 if smoke else 16,
            "probe_actions": 4 if smoke else 8,
            "probe_repeats": 3 if smoke else 8,
            "probe_horizon": 30 if smoke else 500,
            "rank_accuracy_gate": 0.7,
            "reliable_pair_coverage_gate": 0.1,
            "scientific_acceptance": not smoke,
            "pilot_not_formal_independent_pipeline": True,
            "reference_prior_seed": 100,
            "fm_steps": 500 if smoke else 20000,
            "student_steps": 200 if smoke else 20000,
            "fm_state_bank": 16 if smoke else 512,
            "label_bank": 256 if smoke else 4096,
            "student_noise_cache": 16 if smoke else 256,
            "normalization": "train split only; PPO keeps own normalizer",
            "evaluation_seeds": {"calibration": 1700000, "direct_validation": 1800000, "final_test": 1900000},
            "selection": "Offline Bellman residual first; simulator-assisted validation gates. Final test remains sealed.",
            "counting": "Pretraining, collection, simulator diagnostics and policy evaluation reported separately.",
        }
        save_json(root / "protocol.json", p)
        torch.save(reference.state_dict(), root / "reference.pt")
        save_json(
            root / "reference_manifest.json",
            {"snapshot_sha256": file_hash(root / "reference.pt"), "artifact_hash": reference.artifact_hash},
        )
    reference = load_reference(root, p)
    if not (root / "calibration.json").exists() and p["scientific_acceptance"]:
        results = {}
        for label, ref in [("reference", reference), ("random", Reference(1))]:
            results[label] = evaluate_policy(
                p["env_id"],
                lambda obs, g, ref=ref: ref.sample(obs, 1, g)[:, 0],
                episodes=30,
                seed_base=p["evaluation_seeds"]["calibration"],
            )
        if p["env_id"] == "InvertedDoublePendulum-v5":
            strong = PPOReference.from_artifact(
                PRIORS / "inverted_double_pendulum_ppo_seed100/stage_250000", p["env_id"], 9, 1
            )
            results["strong_reference"] = evaluate_policy(
                p["env_id"],
                lambda obs, g: strong.sample(obs, 1, g)[:, 0],
                episodes=30,
                seed_base=p["evaluation_seeds"]["calibration"],
            )
        save_json(root / "calibration.json", results)
    if not (root / "data.npz").exists():
        report = collect_fixed_dataset(
            p["env_id"],
            reference,
            root / "data.npz",
            seed=p["seed"] * 100,
            minimum_steps=p["data_steps"],
            episode_cap=p["collection_episode_cap"],
        )
        save_json(root / "data_report.json", report)
    return p


def direct_validation(root, trial="fqe", diagnostic=False):
    p = json.loads((root / "protocol.json").read_text())
    reference = load_reference(root, p)
    if p["scientific_acceptance"] and not diagnostic and not (root / trial / "qualified.pt").exists():
        raise ValueError("Direct scientific teacher requires a ranking-qualified scorer")
    critic, norm, _ = load_fqe(root / trial / "best.pt", root)
    folder = root / "direct_validation"
    folder.mkdir(exist_ok=True)
    episodes = 20 if p["scientific_acceptance"] else 2
    cap = None if p["scientific_acceptance"] else 50
    base = folder / "reference.json"
    seed = p["evaluation_seeds"]["direct_validation"]
    if base.exists():
        ref = json.loads(base.read_text())
    else:
        ref = evaluate_policy(
            p["env_id"],
            lambda obs, g: reference.sample(obs, 1, g)[:, 0],
            episodes=episodes,
            seed_base=seed,
            cap=cap,
        )
        ref["reference_sha256"] = file_hash(root / "reference.pt")
        save_json(base, ref)
    if ref["reference_sha256"] != file_hash(root / "reference.pt"):
        raise ValueError("reference validation changed")
    out = folder / f"{trial}.json"
    if out.exists():
        old = json.loads(out.read_text())
        if old["scorer_sha256"] != file_hash(root / trial / "best.pt"):
            raise ValueError("cached direct scorer changed")
        return old

    def act(obs, g):
        pool = reference.sample(obs, p["deploy_kappa"], g)
        scores = critic.min_q(critic_condition(critic, norm, obs), pool)
        return best_of_kappa(pool, scores, [p["deploy_kappa"]], g)[0][:, 0]

    result = evaluate_policy(p["env_id"], act, episodes=episodes, seed_base=seed, cap=cap)
    difference = np.array([a["return"] - b["return"] for a, b in zip(result["rows"], ref["rows"])])
    rng = np.random.default_rng(p["seed"] + 22000)
    means = difference[rng.integers(len(difference), size=(5000, len(difference)))].mean(1)
    ci = np.quantile(means, [0.025, 0.975]).tolist()
    result.update(
        {
            "paired_mean_improvement": float(difference.mean()),
            "paired_bootstrap_95ci": ci,
            "improvement_confirmed": ci[0] > 0,
            "diagnostic_only": diagnostic or not p["scientific_acceptance"],
            "reference_return": ref["return_mean"],
            "scorer_sha256": file_hash(root / trial / "best.pt"),
            "kappa": p["deploy_kappa"],
            "split": "validation_environment_seeds",
        }
    )
    save_json(out, result)
    print(
        "Direct teacher",
        trial,
        "return",
        result["return_mean"],
        "paired gain",
        result["paired_mean_improvement"],
        flush=True,
    )
    return result


def actor_stages(root):
    p = json.loads((root / "protocol.json").read_text())
    completed = root / ("actor_validation.json" if p["scientific_acceptance"] else "actor_smoke.json")
    if completed.exists():
        print("Existing actor evaluation retained:", completed)
        return
    scorer = choose_scorer(root)
    if p["scientific_acceptance"]:
        trial = scorer.parent.name
        direct = direct_validation(root, trial)
        if not direct["improvement_confirmed"]:
            raise ValueError("Direct teacher improvement is not confirmed on validation episodes")
    train_fm(root)
    if p["scientific_acceptance"]:
        actor, _, _ = load_generator(root / "fm/best.pt")
        distribution = distribution_validation(actor, root, samples=8192, states=16)
        performance = evaluate_generator(root, root / "fm/best.pt", episodes=20)
        calibration = json.loads((root / "calibration.json").read_text())
        margin = 0.05 * max(0, calibration["reference"]["return_mean"] - calibration["random"]["return_mean"])
        passed = distribution["passed"] and performance["return_mean"] >= direct["return_mean"] - margin
        save_json(
            root / "fm/qualification.json",
            {
                "passed": passed,
                "distribution": distribution,
                "validation_return": performance,
                "return_tolerance": margin,
                "teacher_sha256": file_hash(root / "fm/best.pt"),
            },
        )
        if not passed:
            raise ValueError("FM teacher failed held-out distribution / validation-return gate")
    results = {}
    if not p["scientific_acceptance"]:
        results["fm"] = evaluate_generator(root, root / "fm/best.pt", episodes=2, seed_base=1750000, cap=50)
    else:
        train_fm(root, method="meanflow")
        results["jvp_time_target"] = evaluate_generator(
            root, root / "jvp/best.pt", episodes=20, seed_base=1800000
        )
    for sobolev, label in [(False, "student_endpoint"), (True, "student_sobolev")]:
        if p["scientific_acceptance"]:
            train_student(root, sobolev=sobolev, out_name=label + "_initial")
            train_student(
                root,
                sobolev=sobolev,
                initial_checkpoint=root / (label + "_initial") / "best.pt",
                learning_rate=0.0001,
            )
        else:
            train_student(root, sobolev=sobolev)
        results[label] = evaluate_generator(
            root,
            root / label / "best.pt",
            episodes=20 if p["scientific_acceptance"] else 2,
            seed_base=1800000 if p["scientific_acceptance"] else 1750000,
            cap=None if p["scientific_acceptance"] else 50,
        )
    save_json(
        root / ("actor_validation.json" if p["scientific_acceptance"] else "actor_smoke.json"),
        {
            "models": results,
            "smoke_only": not p["scientific_acceptance"],
            "scientific_claim": False,
            "training_environment_steps": 0,
        },
    )


def report(root):
    p = json.loads((root / "protocol.json").read_text())
    trials = []
    for q in sorted(root.glob("fqe*/qualification.json")):
        r = json.loads(q.read_text())
        s = json.loads((q.parent / "summary.json").read_text())
        trials.append({"trial": q.parent.name, "qualification": r, "training": s})

    def read(name):
        return json.loads((root / name).read_text()) if (root / name).exists() else None

    data = read("data_report.json")
    cal = read("calibration.json")
    probe = read("mc_probe.json")
    smoke = read("actor_smoke.json")
    actor_validation = read("actor_validation.json")
    fm_qualification = read("fm/qualification.json")
    tail_check = read("mc_tail_check.json")
    direct_reports = (
        {
            path.stem: json.loads(path.read_text())
            for path in sorted((root / "direct_validation").glob("*.json"))
            if not path.name.startswith("._")
        }
        if (root / "direct_validation").exists()
        else {}
    )
    sources = [
        "src/rlharness/controllers/artifacts.py",
        "src/rlharness/algorithms/best_of_kappa/ppo_reference.py",
        "src/rlharness/algorithms/best_of_kappa/learner.py",
        "src/rlharness/algorithms/best_of_kappa/config.py",
        "src/rlharness/training/kappa_runner.py",
        "src/rlharness/experiments/kappa_student_loss.py",
        "src/rlharness/experiments/kappa_mujoco_data.py",
        "src/rlharness/experiments/kappa_mujoco_fqe.py",
        "src/rlharness/experiments/kappa_mujoco_actor.py",
        "src/rlharness/experiments/kappa_residual_q.py",
        "scripts/run_kappa_mujoco_phase2.py",
        "tests/unit/test_kappa_phase2_interfaces.py",
        "tests/integration/test_kappa_mujoco_snapshots.py",
        "tests/integration/test_prior_artifact.py",
        "scripts/check_kappa_mujoco_mc_tail.py",
        "scripts/plot_kappa_mujoco_phase2.py",
    ]
    qualified = any(t["qualification"]["passed"] for t in trials) and p["scientific_acceptance"]
    table = [
        {
            "trial": t["trial"],
            "updates": t["training"]["steps"],
            "best_step": t["qualification"]["best_step"],
            "pair_accuracy": t["qualification"]["reliable_pair_accuracy"],
            "pair_coverage": t["qualification"]["reliable_pair_coverage"],
            "mc_value_rmse": t["qualification"]["value_rmse"],
            "observation_clip": t["training"].get("observation_clip", "dataset"),
            "passed": t["qualification"]["passed"],
        }
        for t in trials
    ]
    if table:
        with (root / "fqe_trials.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    artifacts = [
        root / name
        for name in [
            "protocol.json",
            "reference.pt",
            "data.npz",
            "data.pt",
            "mc_probe.npz",
            "label_bank.pt",
            "transport_cache.pt",
        ]
    ]
    artifacts.extend(root.glob("*/best.pt"))
    artifacts.extend(root.glob("fqe*/last.pt"))
    result = {
        "protocol": p,
        "data": data,
        "calibration": cal,
        "fqe_trials": trials,
        "direct_validation": direct_reports,
        "smoke_actor_chain": smoke,
        "actor_validation": actor_validation,
        "reference_provenance": read("reference_manifest.json"),
        "fqe_qualified": bool(qualified),
        "scientific_stage_passed": False,
        "status": "smoke_complete" if smoke else "fqe_qualified" if qualified else "fqe_not_qualified",
        "formal_independent_runs": 0,
        "final_test_split_used": False,
        "ledger": {
            "collection_steps": data["steps"] if data else 0,
            "calibration_steps": sum(v["steps"] for v in cal.values()) if cal else 0,
            "mc_validation_steps": probe["steps"] if probe else 0,
            "mc_tail_validation_steps": tail_check["steps"] if tail_check else 0,
            "direct_policy_validation_steps": sum(v["steps"] for v in direct_reports.values()),
            "smoke_policy_evaluation_steps": sum(v["steps"] for v in smoke["models"].values())
            if smoke
            else 0,
            "actor_policy_validation_steps": sum(v["steps"] for v in actor_validation["models"].values())
            if actor_validation
            else 0,
            "fm_teacher_validation_steps": fm_qualification.get("validation_return", {}).get("steps", 0)
            if fm_qualification
            else 0,
            "offline_gradient_training_environment_steps": 0,
            "final_test_steps": 0,
        },
        "source_sha256": {path: file_hash(path) for path in sources},
        "artifact_sha256": {
            str(path.relative_to(root)): file_hash(path) for path in artifacts if path.is_file()
        },
        "execution": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gymnasium": gym.__version__,
            "mujoco": mujoco.__version__,
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
        },
    }
    save_json(root / "results.json", result)
    print("Status:", result["status"], "FQE qualified:", qualified)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=BASE / "pilot17")
    parser.add_argument(
        "--stage", choices=["prepare", "fqe", "qualify", "direct", "actors", "report", "all"], required=True
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--env")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--trial", default="fqe")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--action-features", choices=["raw", "ppo_residual"], default="raw")
    parser.add_argument("--layer-norm", action="store_true")
    parser.add_argument(
        "--critic-observation-clip", choices=["dataset", "none"], default="dataset",
        help="Critic-only clipping after D-train standardization; PPO normalization stays frozen.",
    )
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        if args.stage in ["prepare", "all"]:
            prepare(args.root, args.smoke, args.reference, args.env, args.seed)
        if args.stage in ["fqe", "all"]:
            fit_fqe(
                args.root,
                args.steps,
                trial=args.trial,
                learning_rate=args.lr,
                action_features=args.action_features,
                layer_norm=args.layer_norm,
                observation_clip=args.critic_observation_clip,
            )
        if args.stage in ["qualify", "all"]:
            qualify_fqe(args.root, trial=args.trial)
        if args.stage == "direct":
            direct_validation(args.root, args.trial, args.diagnostic)
        if args.stage in ["actors", "all"]:
            actor_stages(args.root)
    except ValueError as error:
        print("Stopped at validation gate:", error, file=sys.stderr)
        if (args.root / "protocol.json").exists():
            report(args.root)
        return 2
    result = report(args.root)
    return (
        0
        if not result["protocol"]["scientific_acceptance"]
        or result["fqe_qualified"]
        or args.stage in ["prepare", "fqe", "direct", "report"]
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
