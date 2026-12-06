"""Fixed native-reference trajectories, exact simulator snapshots and paired evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch

from ..algorithms.best_of_kappa.data import FIELDS
from ..utils.normalization import RunningNorm, NormSnapshot

STATE_SIGNATURE = int(mujoco.mjtState.mjSTATE_INTEGRATION)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(env):
    u = env.unwrapped
    state = np.empty(mujoco.mj_stateSize(u.model, STATE_SIGNATURE), dtype=np.float64)
    mujoco.mj_getState(u.model, u.data, state, STATE_SIGNATURE)
    return state, json.dumps(u.np_random.bit_generator.state)


def restore(env, state, rng_json):
    u = env.unwrapped
    mujoco.mj_setState(u.model, u.data, np.asarray(state, np.float64), STATE_SIGNATURE)
    u.np_random.bit_generator.state = json.loads(str(rng_json))
    mujoco.mj_forward(u.model, u.data)


def physical_action(env, normalized):
    low, high = env.action_space.low, env.action_space.high
    return ((low + high) / 2 + (high - low) / 2 * np.asarray(normalized)).astype(np.float32)


def trajectory_split(ids, seed):
    trajectories = np.random.default_rng(seed).permutation(np.unique(ids))
    if len(trajectories) < 3:
        raise ValueError("three complete trajectories required")
    n = max(1, int(0.1 * len(trajectories)))
    return {
        name: np.flatnonzero(np.isin(ids, values))
        for name, values in [
            ("validation", trajectories[:n]),
            ("test", trajectories[n : 2 * n]),
            ("train", trajectories[2 * n :]),
        ]
    }


def collect_fixed_dataset(env_id, reference, path, *, seed, minimum_steps, episode_cap=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError("fixed dataset already exists")
    env = gym.make(env_id)
    records = {k: [] for k in FIELDS}
    states = []
    random_states = []
    elapsed = []
    trajectory = 0
    steps = 0
    g = torch.Generator().manual_seed(seed + 1000)
    try:
        while steps < minimum_steps or trajectory < 3:
            obs, _ = env.reset(seed=seed + trajectory)
            t = 0
            while True:
                state, rng = snapshot(env)
                raw = torch.as_tensor(obs[None], dtype=torch.float32)
                action = reference.sample(raw, 1, g)[0, 0].numpy()
                nxt, reward, terminated, truncated, _ = env.step(physical_action(env, action))
                t += 1
                steps += 1
                truncated = bool(
                    truncated or (episode_cap is not None and t >= episode_cap and not terminated)
                )
                row = {
                    "obs": obs.copy(),
                    "action": action,
                    "reward": reward,
                    "next_obs": nxt.copy(),
                    "terminated": float(terminated),
                    "truncated": float(truncated),
                    "trajectory_id": trajectory,
                    "policy_version": reference.version,
                }
                for k in FIELDS:
                    records[k].append(row[k])
                states.append(state)
                random_states.append(rng)
                elapsed.append(t - 1)
                obs = nxt
                if terminated or truncated:
                    break
            trajectory += 1
    finally:
        env.close()
    arrays = {
        k: np.asarray(v, dtype=np.int64 if k in ["trajectory_id", "policy_version"] else np.float32)
        for k, v in records.items()
    }
    splits = trajectory_split(arrays["trajectory_id"], seed + 2000)
    norm = RunningNorm(arrays["obs"].shape[1])
    norm.update(arrays["obs"][splits["train"]])
    np.savez_compressed(
        path,
        **arrays,
        env_id=np.asarray(env_id),
        action_coordinates=np.asarray("normalized"),
        physics=np.asarray(states),
        physics_signature=np.asarray(STATE_SIGNATURE),
        env_rng=np.asarray(random_states),
        elapsed_steps=np.asarray(elapsed),
    )
    torch.save(
        {
            "reference": reference.state_dict(),
            "norm": norm.snapshot().__dict__,
            "splits": splits,
            "dataset_sha256": file_hash(path),
        },
        path.with_suffix(".pt"),
    )
    return {
        "steps": steps,
        "trajectories": trajectory,
        "episode_cap": episode_cap,
        "dataset_sha256": file_hash(path),
        "split_transitions": {k: len(v) for k, v in splits.items()},
        "split_trajectories": {k: np.unique(arrays["trajectory_id"][v]).tolist() for k, v in splits.items()},
        "state_signature": STATE_SIGNATURE,
        "normalizer_fit_split": "train_only",
    }


def load_dataset(path):
    path = Path(path)
    state = torch.load(path.with_suffix(".pt"), map_location="cpu", weights_only=False)
    if file_hash(path) != state["dataset_sha256"]:
        raise ValueError("fixed dataset hash changed")
    with np.load(path, allow_pickle=False) as source:
        arrays = {k: source[k].copy() for k in source.files}
    if int(arrays["physics_signature"]) != STATE_SIGNATURE:
        raise ValueError("simulator snapshot schema changed")
    return arrays, state, NormSnapshot(**state["norm"])


@torch.no_grad()
def evaluate_policy(env_id, act, *, episodes, seed_base, gamma=0.99, cap=None):
    env = gym.make(env_id)
    rows = []
    steps = 0
    try:
        for episode in range(episodes):
            seed = seed_base + episode
            obs, _ = env.reset(seed=seed)
            total = discounted = 0.0
            terminated = truncated = False
            limit = cap or env.spec.max_episode_steps
            for t in range(limit):
                # Per-step paired streams avoid candidate counts shifting future random draws.
                g = torch.Generator().manual_seed(seed * 100003 + t)
                raw = torch.as_tensor(obs[None], dtype=torch.float32)
                action = act(raw, g)[0].cpu().numpy()
                obs, reward, terminated, truncated, _ = env.step(physical_action(env, action))
                steps += 1
                total += reward
                discounted += gamma**t * reward
                if terminated or truncated:
                    break
            rows.append(
                {
                    "seed": seed,
                    "return": float(total),
                    "discounted_return": float(discounted),
                    "length": t + 1,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "externally_capped": bool(t + 1 == limit and not (terminated or truncated)),
                }
            )
    finally:
        env.close()
    returns = np.array([r["return"] for r in rows])
    return {
        "rows": rows,
        "return_mean": float(returns.mean()),
        "return_std": float(returns.std(ddof=1)) if len(rows) > 1 else 0.0,
        "length_mean": float(np.mean([r["length"] for r in rows])),
        "failure_rate": float(np.mean([r["terminated"] for r in rows])),
        "steps": steps,
        "episodes": episodes,
        "cap": cap,
        "gamma": gamma,
    }


def probe_indices(arrays, validation_indices, count, seed):
    """Half uniform and half pre-terminal states, using validation trajectories only."""
    rng = np.random.default_rng(seed)
    valid = set(map(int, validation_indices))
    critical = []
    for end in np.flatnonzero(arrays["terminated"]):
        for i in range(max(0, int(end) - 12), int(end) + 1):
            if i in valid and arrays["trajectory_id"][i] == arrays["trajectory_id"][end]:
                critical.append(i)
    chosen = []
    if critical:
        chosen = rng.choice(np.unique(critical), min(count // 2, len(set(critical))), replace=False).tolist()
    remainder = np.setdiff1d(validation_indices, chosen)
    chosen.extend(rng.choice(remainder, min(count - len(chosen), len(remainder)), replace=False).tolist())
    return chosen


@torch.no_grad()
def monte_carlo_probe(
    env_id, arrays, indices, reference, *, actions=8, repeats=8, horizon=500, seed=1700000, gamma=0.99
):
    env = gym.make(env_id)
    env.reset(seed=seed)
    values = []
    candidates = []
    observations = []
    steps = 0
    tail_checks = []
    g = torch.Generator().manual_seed(seed)
    try:
        for position, index in enumerate(indices):
            raw = torch.as_tensor(arrays["obs"][index : index + 1], dtype=torch.float32)
            choices = reference.sample(raw, actions, g)[0]
            returns = np.zeros((actions, repeats))
            partial = np.zeros_like(returns)
            limit = 2 * horizon if position < min(4, len(indices)) else horizon
            for j, action in enumerate(choices):
                for repeat in range(repeats):
                    restore(env, arrays["physics"][index], arrays["env_rng"][index])
                    source = torch.Generator().manual_seed(seed + position * 10000 + repeat)
                    command = action.numpy()
                    total = 0.0
                    for t in range(limit):
                        obs, reward, terminated, _, _ = env.unwrapped.step(physical_action(env, command))
                        steps += 1
                        total += gamma**t * reward
                        if t < horizon:
                            partial[j, repeat] += gamma**t * reward
                        if terminated:
                            break
                        raw_next = torch.as_tensor(obs[None], dtype=torch.float32)
                        command = reference.sample(raw_next, 1, source)[0, 0].numpy()
                    returns[j, repeat] = total
            values.append(returns)
            candidates.append(choices.numpy())
            observations.append(raw[0].numpy())
            if limit > horizon:
                tail_checks.append(
                    {
                        "index": int(index),
                        "extra_return_mean": float((returns - partial).mean()),
                        "extra_return_max_abs": float(np.abs(returns - partial).max()),
                        "horizon": horizon,
                        "extended_horizon": limit,
                    }
                )
            print(f"MC probe {position + 1}/{len(indices)}: {steps} simulation steps", flush=True)
    finally:
        env.close()
    return {
        "obs": np.asarray(observations),
        "actions": np.asarray(candidates),
        "returns": np.asarray(values),
        "indices": np.asarray(indices),
        "steps": steps,
        "horizon": horizon,
        "gamma": gamma,
        "tail_checks": tail_checks,
        "policy": "first forced action, then frozen reference; no TimeLimit termination",
    }
