#!/usr/bin/env python3
"""Replay two uniform validation probe states to audit 500-step MC truncation."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import gymnasium as gym
import numpy as np
import torch
from rlharness.experiments.kappa_mujoco_data import load_dataset, restore, physical_action
from rlharness.experiments.kappa_mujoco_fqe import load_reference, get_probe
from rlharness.experiments.kappa_contextual_run import save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/validation/kappa_mujoco_phase2/pilot17"))
    args = parser.parse_args()
    root = args.root
    torch.set_num_threads(1)
    if (root / "mc_tail_check.json").exists():
        raise ValueError("tail check already recorded")
    p = json.loads((root / "protocol.json").read_text())
    arrays, _, _ = load_dataset(root / "data.npz")
    probe, _ = get_probe(root)
    reference = load_reference(root, p)
    env = gym.make(p["env_id"])
    env.reset(seed=0)
    rows = []
    steps = 0
    try:
        for position in [len(probe["indices"]) // 2, len(probe["indices"]) - 1]:
            index = int(probe["indices"][position])
            actions = probe["actions"][position]
            repeats = probe["returns"].shape[-1]
            prefix = np.zeros((len(actions), repeats))
            full = np.zeros_like(prefix)
            for action_index, first in enumerate(actions):
                for repeat in range(repeats):
                    restore(env, arrays["physics"][index], arrays["env_rng"][index])
                    g = torch.Generator().manual_seed(p["seed"] + 9000 + position * 10000 + repeat)
                    action = first
                    for t in range(2 * p["probe_horizon"]):
                        obs, reward, terminated, _, _ = env.unwrapped.step(physical_action(env, action))
                        steps += 1
                        full[action_index, repeat] += p["gamma"] ** t * reward
                        if t < p["probe_horizon"]:
                            prefix[action_index, repeat] += p["gamma"] ** t * reward
                        if terminated:
                            break
                        with torch.no_grad():
                            action = reference.sample(torch.as_tensor(obs[None], dtype=torch.float32), 1, g)[
                                0, 0
                            ].numpy()
            error = float(np.abs(prefix - probe["returns"][position]).max())
            if error > 1e-7:
                raise RuntimeError(f"long-rollout replay drift: {error}")
            a = prefix.mean(1)
            b = full.mean(1)
            valid = changed = 0
            for i in range(len(actions)):
                for j in range(i):
                    if abs(a[i] - a[j]) > 1e-8:
                        valid += 1
                        changed += bool(np.sign(a[i] - a[j]) != np.sign(b[i] - b[j]))
            rows.append(
                {
                    "index": index,
                    "position": position,
                    "prefix_max_abs_replay_error": error,
                    "extra_discounted_return_mean": float((full - prefix).mean()),
                    "extra_discounted_return_span_across_actions": float(np.ptp((full - prefix).mean(1))),
                    "action_order_pairs": valid,
                    "action_order_sign_changes": changed,
                }
            )
            print("MC horizon audit", index, rows[-1], flush=True)
    finally:
        env.close()
    save_json(
        root / "mc_tail_check.json",
        {
            "states": rows,
            "steps": steps,
            "horizon": p["probe_horizon"],
            "extended_horizon": 2 * p["probe_horizon"],
            "purpose": "post-hoc validation diagnostic; original qualification and model selection unchanged",
        },
    )


if __name__ == "__main__":
    main()
