"""Scalar conditional minibatch OT diagnostic; preserve empirical marginals within (state,kappa)."""

import torch


class ScalarGaussianQuantileBank:
    """Large empirical target quantiles paired with the known scalar Gaussian CDF.

    Each row is an independent condition. Only sampled labels define the target;
    no target CDF or score formula is needed. Midpoint interpolation avoids the
    extra minibatch rank noise of sorting both samples on every update.
    """

    def __init__(self, targets):
        if (
            targets.ndim != 2
            or targets.shape[1] < 2
            or not targets.is_floating_point()
            or not torch.isfinite(targets).all()
        ):
            raise ValueError("quantile bank requires finite [conditions, samples>=2] labels")
        self.targets = targets.detach().sort(dim=1).values

    @torch.no_grad()
    def couple(self, noise, groups):
        if noise.ndim != 2 or noise.shape[1] != 1 or groups.shape != (len(noise),):
            raise ValueError("quantile coupling requires [N,1] noise and [N] condition indices")
        if groups.dtype != torch.long or (groups < 0).any() or (groups >= len(self.targets)).any():
            raise ValueError("invalid quantile bank condition indices")
        if (
            not noise.is_floating_point()
            or not torch.isfinite(noise).all()
            or noise.device != self.targets.device
            or groups.device != self.targets.device
        ):
            raise ValueError("quantile coupling requires finite noise")
        u = 0.5 * (1 + torch.erf(noise[:, 0] / (2.0**0.5)))
        position = (u * self.targets.shape[1] - 0.5).clamp(0, self.targets.shape[1] - 1)
        lower = position.floor().long()
        upper = (lower + 1).clamp_max(self.targets.shape[1] - 1)
        fraction = (position - lower).to(self.targets)
        return torch.lerp(self.targets[groups, lower], self.targets[groups, upper], fraction)[:, None]


@torch.no_grad()
def scalar_conditional_ot(noise, targets, states, strengths):
    if noise.ndim != 2 or noise.shape[1] != 1 or targets.shape != noise.shape:
        raise ValueError("scalar conditional OT requires matching [N,1] noise and targets")
    if len(states) != len(noise) or len(strengths) != len(noise):
        raise ValueError("condition batch mismatch")
    condition = torch.cat([states.detach(), strengths.reshape(-1, 1).to(states)], dim=1)
    _, groups = torch.unique(condition, dim=0, return_inverse=True)
    coupled = targets.detach().clone()
    for group in groups.unique():
        indices = torch.where(groups == group)[0]
        source_order = indices[noise[indices, 0].argsort()]
        coupled[source_order, 0] = targets[indices, 0].sort().values
    return coupled
