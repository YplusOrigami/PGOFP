"""Training-only simulator branches for a matched failure-state coverage experiment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from ..algorithms.best_of_kappa.data import FIELDS
from .kappa_contextual_run import save_json
from .kappa_mujoco_data import file_hash, load_dataset, physical_action, restore, snapshot


def start_pool(arrays, train_indices, mode, window=32):
    """Use training labels only; all descendants remain in their parent's split."""
    train = np.asarray(train_indices, dtype=np.int64)
    if not len(train) or window < 1:
        raise ValueError("nonempty training indices and positive failure window required")
    if mode == "uniform":
        return train.copy()
    if mode != "failure":
        raise ValueError("unknown coverage arm")
    ends = train[arrays["terminated"][train].astype(bool)]
    candidates = []
    for end in ends:
        candidates.extend(train[
            (train >= end - window + 1) & (train <= end)
            & (arrays["trajectory_id"][train] == arrays["trajectory_id"][end])
        ].tolist())
    if not candidates:
        raise ValueError("training split has no pre-terminal states")
    return np.unique(candidates)


def collect_branches(
    env_id, arrays, train_indices, reference, *, mode, steps, horizon=64, window=32,
    start_seed=27017, action_seed=28017,
):
    """Execute the unmodified reference from restored train states; exact step budget.

    Resetting state visitation is the intervention. Actions, reward and dynamics are
    unchanged. Branch caps are truncations (bootstrap), never artificial terminals.
    """
    if steps < 1 or horizon < 1:
        raise ValueError("positive branch steps and horizon required")
    pool = start_pool(arrays, train_indices, mode, window)
    rng = np.random.default_rng(start_seed)
    action_rng = torch.Generator().manual_seed(action_seed)
    keys = (*FIELDS, "physics", "env_rng", "elapsed_steps")
    records = {key: [] for key in keys}
    parents, offsets = [], []
    source_counts = {}
    next_id = int(arrays["trajectory_id"].max()) + 1
    branch = 0
    count = 0
    env = gym.make(env_id)
    env.reset(seed=start_seed)
    try:
        while count < steps:
            index = int(pool[rng.integers(len(pool))])
            source_counts[index] = source_counts.get(index, 0) + 1
            restore(env, arrays["physics"][index], arrays["env_rng"][index])
            obs = arrays["obs"][index].copy()
            limit = min(horizon, steps - count)
            for t in range(limit):
                physics, env_rng = snapshot(env)
                raw = torch.as_tensor(obs[None], dtype=torch.float32)
                action = reference.sample(raw, 1, action_rng)[0, 0].cpu().numpy()
                nxt, reward, terminated, natural_truncated, _ = env.unwrapped.step(
                    physical_action(env, action)
                )
                truncated = bool(natural_truncated or (t + 1 == limit and not terminated))
                row = {
                    "obs": obs, "action": action, "next_obs": nxt, "reward": reward,
                    "terminated": terminated, "truncated": truncated,
                    "trajectory_id": next_id + branch, "policy_version": reference.version,
                    "physics": physics, "env_rng": env_rng,
                    "elapsed_steps": int(arrays["elapsed_steps"][index]) + t,
                }
                for key in keys:
                    records[key].append(row[key])
                parents.append(index)
                offsets.append(t)
                count += 1
                obs = nxt.copy()
                if terminated or truncated:
                    break
            branch += 1
    finally:
        env.close()
    result = {
        key: np.asarray(values, dtype=arrays[key].dtype) for key, values in records.items()
    }
    result["parent_transition_index"] = np.asarray(parents, np.int64)
    result["branch_step"] = np.asarray(offsets, np.int64)
    result["parent_trajectory_id"] = arrays["trajectory_id"][result["parent_transition_index"]]
    return result, {
        "mode": mode, "steps": count, "branches": branch,
        "true_terminal_transitions": int(result["terminated"].sum()),
        "truncated_branches": int(result["truncated"].sum()),
        "source_pool_states": len(pool), "unique_source_states": len(source_counts),
        "source_pool_parent_trajectories": len(np.unique(arrays["trajectory_id"][pool])),
        "sampled_parent_trajectories": len(np.unique(result["parent_trajectory_id"])),
        "window": window, "branch_horizon": horizon,
        "start_seed": start_seed, "action_seed": action_seed,
        "action_rng_final_state_sha256": hashlib.sha256(action_rng.get_state().numpy().tobytes()).hexdigest(),
        "behavior": "unchanged frozen PPO; simulator reset to training-only source states",
        "scope": "correlated branches of training parents, not independent new policy training seeds",
    }


def write_augmented_dataset(parent, root, branches, collection):
    """Append branches to train only; retain original train stats and heldout indices."""
    parent, root = Path(parent), Path(root)
    if (root / "data.npz").exists():
        raise ValueError("augmented fixed dataset already exists")
    arrays, data, _ = load_dataset(parent / "data.npz")
    n = len(arrays["obs"])
    train = data["splits"]["train"]
    parents = branches["parent_transition_index"]
    if not np.isin(parents, train).all():
        raise ValueError("branch parent must belong to training split")
    if not np.array_equal(branches["parent_trajectory_id"], arrays["trajectory_id"][parents]):
        raise ValueError("branch parent trajectory provenance mismatch")
    if np.intersect1d(branches["trajectory_id"], arrays["trajectory_id"]).size:
        raise ValueError("branch trajectory IDs must be distinct")
    keys = (*FIELDS, "physics", "env_rng", "elapsed_steps")
    merged = dict(arrays)
    for key in keys:
        merged[key] = np.concatenate([arrays[key], branches[key]])
        assert np.array_equal(merged[key][:n], arrays[key])
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "data.npz", **merged)
    extra = len(branches["obs"])
    splits = {key: value.copy() for key, value in data["splits"].items()}
    splits["train"] = np.concatenate([train, np.arange(n, n + extra, dtype=np.int64)])
    torch.save({
        **data, "splits": splits, "dataset_sha256": file_hash(root / "data.npz"),
        "base_dataset_sha256": file_hash(parent / "data.npz"),
        "normalization": "base training split statistics frozen; no heldout/new-data refit",
    }, root / "data.pt")
    provenance = {
        key: branches[key] for key in ("parent_transition_index", "parent_trajectory_id", "branch_step")
    }
    np.savez_compressed(root / "branch_provenance.npz", **provenance)
    report = {
        "steps": n + extra, "base_reused_steps": n, "new_collection_steps": extra,
        "trajectories": len(np.unique(merged["trajectory_id"])),
        "split_transitions": {key: len(value) for key, value in splits.items()},
        "split_trajectories": {
            key: np.unique(merged["trajectory_id"][value]).tolist() for key, value in splits.items()
        },
        "dataset_sha256": file_hash(root / "data.npz"),
        "dataset_sidecar_sha256": file_hash(root / "data.pt"),
        "base_dataset_sha256": file_hash(parent / "data.npz"),
        "branch_provenance_sha256": file_hash(root / "branch_provenance.npz"),
        "normalizer_fit_split": "base_train_only_frozen",
        "training_true_terminals": int(merged["terminated"][splits["train"]].sum()),
        "new_training_fraction": extra / len(splits["train"]),
        "collection": collection,
    }
    save_json(root / "data_report.json", report)
    return report


def inherit_probe(parent, root):
    """Rebind the exact original validation cache after checking unchanged observations."""
    import shutil

    parent, root = Path(parent), Path(root)
    with np.load(parent / "mc_probe.npz", allow_pickle=False) as source:
        indices, observations = source["indices"], source["obs"]
    arrays, data, _ = load_dataset(root / "data.npz")
    if not np.isin(indices, data["splits"]["validation"]).all():
        raise ValueError("inherited probe indices are not validation-only")
    if not np.array_equal(arrays["obs"][indices], observations):
        raise ValueError("inherited probe states changed")
    if file_hash(root / "reference.pt") != file_hash(parent / "reference.pt"):
        raise ValueError("inherited probe policy changed")
    shutil.copy2(parent / "mc_probe.npz", root / "mc_probe.npz")
    metadata = json.loads((parent / "mc_probe.json").read_text())
    metadata.update({
        "steps": 0, "inherited_environment_steps": metadata["steps"],
        "inherited_from": str(parent),
        "inherited_mc_probe_sha256": file_hash(parent / "mc_probe.npz"),
        "inherited_dataset_sha256": metadata["dataset_sha256"],
        "dataset_sha256": file_hash(root / "data.npz"),
        "rebind_reason": "original dataset prefix, heldout splits, policy and probe values preserved exactly",
    })
    save_json(root / "mc_probe.json", metadata)
