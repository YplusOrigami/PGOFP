"""Frozen native-PPO coordinates shared by FM and one-step residual generators."""

import torch

from ..algorithms.best_of_kappa.ppo_reference import PPOReference


def to_reference_coordinates(reference, raw_obs, actions):
    """Return bounded pseudo-actions tanh((atanh(a)-mu_PPO)/sigma_PPO)."""
    if not isinstance(reference, PPOReference) or reference.exploration:
        raise ValueError("native unmixed PPO reference required for residual coordinates")
    mean, log_std = reference.policy.dist_params(reference.norm.normalize(raw_obs))
    while mean.ndim < actions.ndim:
        mean, log_std = mean.unsqueeze(1), log_std.unsqueeze(1)
    latent = torch.atanh(actions.clamp(-1 + 1e-6, 1 - 1e-6))
    return ((latent - mean) / log_std.exp()).tanh()


def from_reference_coordinates(reference, raw_obs, pseudo_actions):
    if not isinstance(reference, PPOReference) or reference.exploration:
        raise ValueError("native unmixed PPO reference required for residual coordinates")
    mean, log_std = reference.policy.dist_params(reference.norm.normalize(raw_obs))
    while mean.ndim < pseudo_actions.ndim:
        mean, log_std = mean.unsqueeze(1), log_std.unsqueeze(1)
    residual = torch.atanh(pseudo_actions.clamp(-0.999, 0.999))
    return (mean + log_std.exp() * residual).tanh()


@torch.no_grad()
def sample_generator_raw(actor, norm, raw_obs, kappa, generator=None, *, noise=None, reference=None):
    output = actor.sample(norm.normalize(raw_obs), kappa, generator, noise=noise)
    if reference is None:
        return output
    return from_reference_coordinates(reference, raw_obs, output)
