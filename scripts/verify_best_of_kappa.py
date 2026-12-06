#!/usr/bin/env python3
"""Fresh-process online, offline and conditioned-checkpoint smoke acceptance."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys


def run_case(root, name, env, overrides):
    case = root / name
    case.mkdir(parents=True, exist_ok=True)
    args = ["algorithm=best_of_kappa", f"env={env}", "smoke=true", "train.total_env_steps=64", "train.batch_size=8",
            "algorithm.params.collection_steps=32", "algorithm.params.critic_steps=8", "algorithm.params.actor_steps=8",
            "algorithm.params.hidden=[16,16]", "algorithm.params.critic_hidden=[16,16]", "algorithm.params.candidate_pool=4",
            "algorithm.params.fqe_samples=2", "eval.episodes=2", "eval.max_steps=8", "logging.tensorboard=false",
            f"output_dir={case / 'runs'}", *overrides]
    with (case / "train.log").open("w") as f:
        subprocess.run([sys.executable, "-m", "rlharness", "train", *args], check=True, stdout=f, stderr=subprocess.STDOUT)
    manifest = next((case / "runs").glob("*/manifest.json"))
    result = json.loads(manifest.read_text())["summary"]
    records = [json.loads(line) for line in (manifest.parent / "metrics.jsonl").read_text().splitlines()]
    assert all(math.isfinite(v) for row in records for v in row.values() if isinstance(v, (int, float)))
    assert result["outcome"] == "completed"
    checkpoint = manifest.parent / "checkpoints" / "final.pt"
    with (case / "evaluate.log").open("w") as f:
        subprocess.run([sys.executable, "-m", "rlharness", "evaluate", f"checkpoint={checkpoint}",
                        "episodes=2", "max_steps=8", f"output_dir={case / 'evals'}"], check=True, stdout=f, stderr=subprocess.STDOUT)
    if "collect" not in name:
        assert result["gradient_steps"] > 0
        assert any("loss/actor" in r for r in records) and any("critic/loss" in r for r in records)
        with (case / "conditioned_evaluate.log").open("w") as f:
            subprocess.run([sys.executable, "-m", "rlharness", "evaluate", f"checkpoint={checkpoint}",
                            "kappa=3.5", "episodes=2", "max_steps=8", f"output_dir={case / 'conditioned_evals'}"],
                           check=True, stdout=f, stderr=subprocess.STDOUT)
        with (case / "teacher_evaluate.log").open("w") as f:
            subprocess.run([sys.executable, "-m", "rlharness", "evaluate", f"checkpoint={checkpoint}",
                            "teacher_kappa=4", "episodes=2", "max_steps=8", f"output_dir={case / 'teacher_evals'}"],
                           check=True, stdout=f, stderr=subprocess.STDOUT)
    return {"case": name, "environment": env, "checkpoint": str(checkpoint), **result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/validation/best_of_kappa_workflow"))
    parser.add_argument("--include-mujoco", action="store_true")
    args = parser.parse_args()
    results = []
    for env in (["toy", "inverted_pendulum"] if args.include_mujoco else ["toy"]):
        dataset = args.output_dir.resolve() / f"{env}_dataset.npz"
        results.append(run_case(args.output_dir, f"{env}_collect", env,
                                ["algorithm.params.mode=collect", f"algorithm.params.dataset_path={dataset}"]))
        for method in ("flow_matching", "meanflow"):
            results.append(run_case(args.output_dir, f"{env}_{method}_offline", env,
                                    [f"algorithm.params.method={method}", "algorithm.params.mode=offline",
                                     f"algorithm.params.dataset_path={dataset}"]))
            assert results[-1]["env_transitions"] == 0
            results.append(run_case(args.output_dir, f"{env}_{method}_online", env, [f"algorithm.params.method={method}"]))
    results.append(run_case(args.output_dir, "toy_adaptive", "toy", ["algorithm.params.selection=adaptive",
                    "algorithm.params.selection_episodes=2", "algorithm.params.selection_bootstrap=100"]))
    assert results[-1]["selection_steps"] > 0
    (args.output_dir / "summary.json").write_text(json.dumps({"status": "passed", "results": results,
        "scope": "Short workflow budgets; does not imply policy convergence or analytic distribution acceptance"}, indent=2))
    print(args.output_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
