"""Versioned fixed transitions; trajectory-level validation split, never random transition leakage."""
from __future__ import annotations

import numpy as np
import torch

from ...core.exceptions import ConfigError

FIELDS = ("obs", "action", "reward", "next_obs", "terminated", "truncated", "trajectory_id", "policy_version")


class Transitions:
    def __init__(self, obs_dim, action_dim, capacity):
        self.obs_dim, self.action_dim, self.capacity = obs_dim, action_dim, int(capacity)
        self.arrays = {k: np.empty((0, obs_dim if k in ("obs", "next_obs") else action_dim), np.float32)
                       if k in ("obs", "next_obs", "action") else np.empty(0, np.int64 if k in ("trajectory_id", "policy_version") else np.float32)
                       for k in FIELDS}

    def __len__(self):
        return len(self.arrays["reward"])

    def extend(self, arrays):
        for k in FIELDS:
            self.arrays[k] = np.concatenate([self.arrays[k], np.asarray(arrays[k], dtype=self.arrays[k].dtype)])[-self.capacity:]

    def sample(self, batch, rng, device, indices=None):
        ids = rng.integers(len(self), size=batch) if indices is None else rng.choice(indices, size=batch, replace=True)
        return {k: torch.as_tensor(v[ids], device=device) for k, v in self.arrays.items()}

    def split(self, fraction=0.2, seed=0):
        trajectories = np.unique(self.arrays["trajectory_id"])
        if len(trajectories) < 2:
            return np.arange(len(self)), np.array([], dtype=np.int64)
        shuffled = np.random.default_rng(seed).permutation(trajectories)
        n = min(len(shuffled) - 1, max(1, int(len(shuffled) * fraction)))
        validation = np.isin(self.arrays["trajectory_id"], shuffled[:n])
        return np.flatnonzero(~validation), np.flatnonzero(validation)

    def save(self, path, env_id):
        np.savez_compressed(path, **self.arrays, env_id=np.asarray(env_id), action_coordinates=np.asarray("normalized"))

    def load(self, path, env_id):
        with np.load(path, allow_pickle=False) as f:
            if str(f["env_id"]) != env_id or str(f["action_coordinates"]) != "normalized":
                raise ConfigError("dataset environment / normalized action coordinates mismatch")
            arrays = {k: f[k].copy() for k in FIELDS}
        n = len(arrays["reward"])
        expected = {"obs": (n, self.obs_dim), "next_obs": (n, self.obs_dim), "action": (n, self.action_dim)}
        if n < 1 or any(v.shape != expected.get(k, (n,)) for k, v in arrays.items()):
            raise ConfigError("empty or malformed best-of-kappa dataset")
        if any(not np.isfinite(v).all() for v in arrays.values()) or (np.abs(arrays["action"]) > 1).any():
            raise ConfigError("dataset must contain finite values and normalized actions in [-1,1]")
        for k in ("terminated", "truncated"):
            if not np.isin(arrays[k], [0, 1]).all():
                raise ConfigError(f"dataset {k} must be binary")
        self.arrays = {k: v[-self.capacity:] for k, v in arrays.items()}
