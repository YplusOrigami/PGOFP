#!/usr/bin/env python
"""Exercise the public train/checkpoint/evaluate workflow with real learner updates.

Run with the repository's existing environment::

    .venv/bin/python scripts/verify_framework.py --include-mujoco

Each command runs in a fresh Python process. In particular, evaluation must rebuild
the algorithm from the checkpoint instead of inheriting an in-memory registration.
The budgets are integration checks, not evidence of policy convergence.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ("sac", "ppo", "gaussian_flame_m")


def _command(args: Sequence[str], log: Path, timeout: int, module_paths: Sequence[Path]) -> None:
    env = os.environ.copy()
    paths = [str(ROOT / "src"), *(str(p) for p in module_paths)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    with log.open("w") as stream:
        stream.write(json.dumps([sys.executable, "-m", "rlharness", *args]) + "\n")
        stream.flush()
        proc = subprocess.run(
            [sys.executable, "-m", "rlharness", *args], cwd=ROOT, env=env,
            stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=False,
        )
    if proc.returncode:
        tail = "\n".join(log.read_text().splitlines()[-15:])
        raise RuntimeError(f"command exited {proc.returncode}; log: {log}\n{tail}")


def _finite_metrics(path: Path) -> list[dict]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise AssertionError(f"no metrics written to {path}")
    for record in records:
        for key, value in record.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise AssertionError(f"non-finite metric {key}={value} in {path}")
    if not any(any("loss" in key for key in record) for record in records):
        raise AssertionError(f"no learner loss logged in {path}")
    return records


def verify_case(
    algorithm: str, environment: str, output_root: Path, *, steps: int = 64,
    timeout: int = 180, extra_overrides: Sequence[str] = (), module_paths: Sequence[Path] = (),
) -> dict:
    """Run one isolated case; raise on failure and return reviewable artifact paths."""
    case_dir = output_root / f"{environment}__{algorithm}"
    case_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    train_args = [
        "train", f"env={environment}", f"algorithm={algorithm}", "prior=gaussian",
        "source.kind=gaussian", "device=cpu", "seed=7", "smoke=true",
        f"output_dir={case_dir / 'runs'}", f"train.total_env_steps={steps}",
        "train.num_envs=1", "train.learning_starts=8", "train.batch_size=8", "train.utd_ratio=0.25",
        "train.log_interval=8", "network.actor_hidden=[16,16]", "network.critic_hidden=[16,16]",
        "algorithm.params.hidden=[16,16]", "algorithm.K_train=2", "algorithm.K_local=0",
        "algorithm.density.steps=1", "replay.capacity=256", f"eval.interval={steps}",
        "eval.episodes=2", "eval.max_steps=32", "eval.representative_action=false",
        f"checkpoint.interval={steps}", "logging.tensorboard=false", "logging.wandb.mode=disabled",
    ]
    if environment != "toy":
        train_args.append("env.kwargs.max_episode_steps=32")
    if algorithm == "ppo":
        train_args += ["algorithm.params.rollout_steps=16", "algorithm.params.minibatch_size=8", "algorithm.params.epochs=2"]
    train_args.extend(extra_overrides)
    _command(train_args, case_dir / "train.log", timeout, module_paths)
    manifests = list((case_dir / "runs").glob("*/manifest.json"))
    if len(manifests) != 1:
        raise AssertionError(f"expected one run manifest, found {len(manifests)} in {case_dir}")
    run_dir = manifests[0].parent
    manifest = json.loads(manifests[0].read_text())
    summary = manifest.get("summary", {})
    if manifest.get("outcome") != "completed":
        raise AssertionError(f"training did not complete: {manifest}")
    transitions = int(summary.get("env_transitions", summary.get("env_steps", 0)))
    updates = int(summary.get("gradient_steps", 0))
    if transitions != steps or updates <= 0:
        raise AssertionError(f"expected {steps} actual transitions and learner updates, got {transitions}, {updates}")
    records = _finite_metrics(run_dir / "metrics.jsonl")
    checkpoint = run_dir / "checkpoints" / "final.pt"
    if not checkpoint.is_file() or not checkpoint.with_suffix(".json").is_file():
        raise AssertionError(f"final checkpoint/checksum missing: {checkpoint}")

    eval_args = [
        "evaluate", f"checkpoint={checkpoint}", "episodes=2", "eval_seeds_base=21000",
        "representative_action=false", "device=cpu", f"output_dir={case_dir / 'evals'}",
    ]
    _command(eval_args, case_dir / "evaluate.log", timeout, module_paths)
    reports = list((case_dir / "evals").glob("*/evaluation/summary.json"))
    if len(reports) != 1:
        raise AssertionError(f"expected one evaluation report in {case_dir}, found {len(reports)}")
    report = json.loads(reports[0].read_text())
    ev = report["summary"]
    if report.get("env_transitions") != transitions:
        raise AssertionError("standalone evaluation did not restore the training step counter")
    if int(ev["eval/episodes"]) != 2 or not math.isfinite(ev["eval/return_mean"]):
        raise AssertionError(f"invalid evaluation summary: {ev}")
    episodes_path = reports[0].with_name("episodes.csv")
    with episodes_path.open(newline="") as stream:
        episodes = list(csv.DictReader(stream))
    if [int(row["seed"]) for row in episodes] != [21000, 21001]:
        raise AssertionError(f"evaluation seeds were not preserved: {episodes}")
    if any(not math.isfinite(float(row["return"])) or int(row["length"]) > 32 for row in episodes):
        raise AssertionError(f"invalid episode records: {episodes}")
    return {
        "status": "passed", "algorithm": algorithm, "environment": environment,
        "env_transitions": transitions, "gradient_steps": updates, "metric_records": len(records),
        "eval_return_mean": ev["eval/return_mean"], "eval_episodes": len(episodes),
        "wall_time_sec": round(time.monotonic() - started, 3),
        "run_dir": str(run_dir), "checkpoint": str(checkpoint),
        "evaluation_summary": str(reports[0]), "episodes_csv": str(episodes_path),
        "train_log": str(case_dir / "train.log"), "evaluate_log": str(case_dir / "evaluate.log"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "validation" / f"framework_{time.time_ns()}")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--include-mujoco", action="store_true", help="also exercise InvertedPendulum-v5 for each algorithm")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--timeout", type=int, default=180, help="timeout in seconds for each train/evaluate command")
    args = parser.parse_args(argv)
    if args.steps < 16:
        parser.error("--steps must be at least 16 so learner updates occur")
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    results = []
    environments = ["toy", "inverted_pendulum"] if args.include_mujoco else ["toy"]
    for environment in environments:
        for algorithm in args.algorithms:
            try:
                result = verify_case(algorithm, environment, root, steps=args.steps, timeout=args.timeout)
                print(f"[PASS] {environment}/{algorithm}: {result['env_transitions']} transitions, {result['gradient_steps']} updates", flush=True)
            except (AssertionError, RuntimeError, OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                result = {"status": "failed", "environment": environment, "algorithm": algorithm, "error": f"{type(error).__name__}: {error}"}
                print(f"[FAIL] {environment}/{algorithm}: {error}", file=sys.stderr, flush=True)
            results.append(result)
            payload = {"status": "passed" if all(r["status"] == "passed" for r in results) else "failed",
                       "scope": "short integration budgets; policy convergence is not assessed", "results": results}
            (root / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"verification summary: {root / 'summary.json'}")
    return 0 if all(r["status"] == "passed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
