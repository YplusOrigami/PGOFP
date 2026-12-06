"""Native frozen PPO as a self-contained Best-of-kappa reference distribution."""

from __future__ import annotations

import torch

from ...controllers.artifacts import load_prior_artifact
from ...core.exceptions import ConfigError
from ...networks.gaussian_policy import TanhGaussianPolicy
from ...utils.normalization import NormSnapshot
from ...utils.torch_utils import freeze


class PPOReference:
    actor = None  # A PPO reference is not a ConditionalFlow actor.
    kappa = 1.0

    def __init__(self, state, device="cpu"):
        self.obs_dim = int(state["obs_dim"])
        self.action_dim = int(state["action_dim"])
        self.config = state["policy_config"]
        self.artifact_hash = state["artifact_hash"]
        self.env_id = state["env_id"]
        self.exploration = float(state.get("exploration", 0.0))
        self.version = int(state.get("version", 0))
        if not 0 <= self.exploration < 1:
            raise ConfigError("invalid PPO reference exploration")
        self.policy = freeze(
            TanhGaussianPolicy(
                self.obs_dim,
                self.action_dim,
                tuple(self.config["hidden_dims"]),
                self.config.get("activation", "tanh"),
            ).to(device)
        )
        self.policy.load_state_dict(state["policy"])
        self.policy.eval()
        self.norm = NormSnapshot(**state["norm"]).to(device)
        if (
            self.norm.mean.shape != (self.obs_dim,)
            or self.norm.std.shape != (self.obs_dim,)
            or not (self.norm.std > 0).all()
            or not torch.isfinite(self.norm.mean).all()
            or not torch.isfinite(self.norm.std).all()
            or self.norm.clip <= 0
        ):
            raise ConfigError("invalid PPO reference normalizer")

    @classmethod
    def from_artifact(cls, path, env_id, obs_dim, action_dim, *, device="cpu", exploration=0.0):
        artifact = load_prior_artifact(
            path, expect_env=env_id, expect_obs_dim=obs_dim, expect_action_dim=action_dim
        )
        state = {
            "policy": artifact.weights["policy"],
            "policy_config": artifact.config,
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "env_id": env_id,
            "artifact_hash": artifact.content_hash,
            "exploration": exploration,
            "version": 0,
            "norm": {
                "mean": torch.as_tensor(artifact.normalizer["mean"], dtype=torch.float32),
                "std": torch.as_tensor(artifact.normalizer["std"], dtype=torch.float32),
                "clip": float(artifact.normalizer.get("clip", 10.0)),
                "version": 0,
            },
        }
        return cls(state, device)

    @torch.no_grad()
    def sample(self, obs, count, generator):
        raw = obs.repeat_interleave(count, dim=0)
        _, actions, _ = self.policy.sample(self.norm.normalize(raw), generator)
        actions = actions.reshape(len(obs), count, self.action_dim)
        if self.exploration:
            mask = torch.rand(len(obs), count, 1, generator=generator, device=obs.device) < self.exploration
            uniform = 2 * torch.rand(actions.shape, generator=generator, device=obs.device) - 1
            actions = torch.where(mask, uniform, actions)
        return actions

    @torch.no_grad()
    def deterministic_action(self, obs):
        return self.policy.sample(self.norm.normalize(obs), deterministic=True)[1]

    def state_dict(self):
        return {
            "kind": "ppo",
            "policy": self.policy.state_dict(),
            "policy_config": self.config,
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
            "env_id": self.env_id,
            "artifact_hash": self.artifact_hash,
            "norm": self.norm.__dict__,
            "exploration": self.exploration,
            "version": self.version,
            "kappa": 1.0,
        }
