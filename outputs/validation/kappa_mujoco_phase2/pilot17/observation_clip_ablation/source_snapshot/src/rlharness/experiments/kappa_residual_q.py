"""Equivalent action coordinates for a native tanh-Gaussian PPO reference."""

import torch
from torch import nn

from ..networks.critics import TwinQ


class PPOResidualTwinQ(nn.Module):
    """Q(raw_obs,a)=network(normalized_obs, standardized reference latent residual).

    The reference is fixed, public-state-only, and is not part of the optimizer.
    This changes the approximation coordinates, not the Bellman target or policy.
    """

    raw_observations = True

    def __init__(self, obs_dim, action_dim, hidden, reference, norm, layer_norm=False):
        super().__init__()
        self.network = TwinQ(obs_dim, action_dim, hidden, layer_norm=layer_norm)
        self.reference = reference
        self.norm = norm

    def action_features(self, obs, actions):
        with torch.no_grad():
            mu, log_std = self.reference.policy.dist_params(self.reference.norm.normalize(obs))
        if actions.ndim == 3:
            mu = mu[:, None]
            log_std = log_std[:, None]
        return ((torch.atanh(actions.clamp(-1 + 1e-6, 1 - 1e-6)) - mu) / log_std.exp()).clamp(-10, 10)

    def forward(self, obs, actions):
        return self.network(self.norm.normalize(obs), self.action_features(obs, actions))

    def min_q(self, obs, actions):
        q1, q2 = self(obs, actions)
        return torch.minimum(q1, q2)


def critic_condition(critic, norm, raw_obs):
    return raw_obs if getattr(critic, "raw_observations", False) else norm.normalize(raw_obs)
