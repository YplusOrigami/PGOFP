"""Frozen-score moment preconditioning of a scalar FM velocity field."""

import math

import torch
from torch import nn


class AffineFMNet(nn.Module):
    """Exact affine displacement field plus a learned standardized residual.

    Moments use the same approximate Gaussian-weighted score ranks provided as
    conditions, never simulator truth. The full field is still fitted to the
    original paired FM labels and sampled with the original Heun integrator.
    """

    def __init__(self, inner, curve_points=129, kappa_max=8):
        super().__init__()
        self.inner, self.curve_points, self.kappa_max = inner, curve_points, kappa_max
        grid = torch.linspace(-3.8, 3.8, curve_points)
        boundaries = (grid[:-1].double() + grid[1:].double()) / 2
        cdf = .5 * (1 + torch.erf(boundaries / math.sqrt(2)))
        mass = torch.diff(torch.cat([cdf.new_zeros(1), cdf, cdf.new_ones(1)])).float()
        self.register_buffer("grid", grid)
        self.register_buffer("mass", mass)

    def moments(self, condition):
        rank = ((condition[:, :self.curve_points] + 1) / 2).clamp_min(1e-6)
        k = (condition[:, self.curve_points:self.curve_points + 1] * math.log(self.kappa_max)).exp()
        weight = self.mass * torch.exp((k - 1) * rank.log())
        weight = weight / weight.sum(-1, keepdim=True)
        reference = self.mass / self.mass.sum()
        mean = ((weight - reference) * self.grid).sum(-1, keepdim=True)
        raw_mean = (weight * self.grid).sum(-1, keepdim=True)
        variance = (weight * self.grid.square()).sum(-1, keepdim=True) - raw_mean.square()
        reference_variance = (reference * self.grid.square()).sum() - (reference * self.grid).sum().square()
        scale = (variance.clamp_min(1e-4) / reference_variance).sqrt()
        return mean, scale

    def forward(self, x, r, t, condition):
        mean, scale = self.moments(condition)
        path_scale = 1 + t * (scale - 1)
        standardized = (x - t * mean) / path_scale
        base_velocity = (mean + (scale - 1) * x) / path_scale
        return base_velocity + path_scale * self.inner(standardized, r, t, condition)

    def one_step(self, noise, condition):
        zero = torch.zeros_like(noise)
        return noise - self(noise, zero, zero + 1, condition)
