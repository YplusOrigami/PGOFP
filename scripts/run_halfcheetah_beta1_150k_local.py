#!/usr/bin/env python3
"""Run or resume the CPU extension of a locomotion pilot."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "configs/experiment/locomotion_replay_action_beta_150k.yaml"
NAME = "halfcheetah_replay_action_beta1_150k_local_v1"
OUT = ROOT / "outputs/experiments" / NAME
WALKER_NAME = "walker2d_replay_action_beta1_150k_local_v1"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("half_cheetah", "walker2d", "hopper"), default="half_cheetah")
    parser.add_argument("--seeds", type=int, nargs="+", choices=(0, 1, 2))
    args = parser.parse_args()
    if args.seeds and len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds requires distinct values")
    return args


def local_settings(env, seeds=None):
    names = {"half_cheetah": NAME, "walker2d": WALKER_NAME, "hopper": "hopper_replay_action_beta1_150k_local_v1"}
    name = names[env]
    defaults = [0] if env == "walker2d" else [0, 1, 2]
    selected = sorted(seeds) if seeds else defaults
    if selected != defaults:
        name += "_seeds" + "".join(map(str, selected))
    return name, ROOT / "outputs/experiments" / name, selected


def main(env="half_cheetah", seeds=None) -> int:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[key] = "1"
    os.environ["PYTHONUNBUFFERED"] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    from rlharness.experiments import benchmark_suite

    name, out, seeds = local_settings(env, seeds)
    parallel = len(seeds)
    suite = benchmark_suite.load_suite(SPEC)
    suite.update(name=name, device="cpu", max_parallel=parallel, ppo_envs=[env], betas=[1.0], seeds=seeds)
    if env == "hopper":
        suite["reuse_prior_paths"][env] = "artifacts/priors/mujoco_prior_beta_30k_v1/hopper_ppo_seed100/stage_1000000"
    suite["flow_overrides"] += ["logging.console_progress=true"]
    return benchmark_suite.execute(
        suite, out, device="cpu", online=False, entity=None, smoke=False, max_parallel=parallel
    )


if __name__ == "__main__":
    args = parse_args()
    sys.exit(main(args.env, args.seeds))
