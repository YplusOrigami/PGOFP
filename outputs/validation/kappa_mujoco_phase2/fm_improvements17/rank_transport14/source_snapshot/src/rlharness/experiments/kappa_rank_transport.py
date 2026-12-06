"""Explicit numerical transport teacher with analytic transport Jacobians.

This family does not represent a successful learned FM or time-JVP MeanFlow.
It uses only the frozen learned scorer and known Gaussian reference coordinates.
"""

import math

import torch
from torch import nn

from ..networks.critics import TwinQ
from ..utils.normalization import NormSnapshot
from ..utils.torch_utils import freeze
from .kappa_fm_improvements import FeatureFlow


def normal_cdf(x):
    return .5 * (1 + torch.erf(x / math.sqrt(2)))


class RankEncoder(nn.Module):
    def __init__(self, spec, network=None):
        super().__init__()
        self.spec, self.obs_dim, self.feature_mode = dict(spec), spec["obs_dim"], "q_curve"
        self.score_network = freeze(TwinQ(self.obs_dim, 1, [256, 256], layer_norm=True).double())
        if network is not None:
            self.score_network.load_state_dict(network.state_dict())
        self.score_network.eval()

    features = FeatureFlow.features
    _features = FeatureFlow._features


class RankTransport(nn.Module):
    method = "rank_transport"
    action_dim = 1

    def __init__(self, spec, network=None):
        super().__init__()
        if spec.get("curve_transform") != "soft_rank":
            raise ValueError("soft-rank features required for differentiable numerical transport")
        self.spec, self.obs_dim = dict(spec), spec["obs_dim"]
        self.encoder = RankEncoder(spec, network)
        points = spec.get("curve_points", 129)
        query = torch.linspace(-3.8, 3.8, points, dtype=torch.double)
        grid = torch.linspace(-4.5, 4.5, spec.get("transport_points", 4097), dtype=torch.double)
        lower = (torch.searchsorted(query, grid) - 1).clamp(0, points - 2)
        fraction = ((grid - query[lower]) / (query[lower + 1] - query[lower])).clamp(0, 1)
        edges = torch.cat([grid.new_zeros(1), normal_cdf((grid[:-1] + grid[1:]) / 2), grid.new_ones(1)])
        self.register_buffer("interpolation_lower", lower)
        self.register_buffer("interpolation_fraction", fraction)
        self.register_buffer("reference_edges", edges)
        self.register_buffer("reference_mass", edges.diff())

    def geometry(self, features, kappa):
        k = torch.as_tensor(kappa, dtype=features.dtype, device=features.device).expand(len(features)).reshape(-1, 1)
        if not torch.isfinite(k).all() or (k < 1).any() or (k > 8).any():
            raise ValueError("kappa must be within [1,8]")
        rank = (features.double() + 1) / 2
        lo, fraction = self.interpolation_lower, self.interpolation_fraction
        rank = torch.lerp(rank[:, lo], rank[:, lo + 1], fraction).clamp_min(1e-12)
        weight = self.reference_mass * rank.pow(k.double() - 1)
        mass = weight / weight.sum(-1, keepdim=True)
        cumulative = torch.cat([mass.new_zeros(len(mass), 1), mass.cumsum(-1)[:, :-1], mass.new_ones(len(mass), 1)], -1)
        return rank, mass, cumulative

    def inverse(self, mass, cumulative, noise):
        u = normal_cdf(noise[:, 0].double())
        if len(mass) == 1:
            index = (torch.searchsorted(cumulative[0], u, right=True) - 1).clamp(0, mass.shape[-1] - 1)
            selected_mass, left = mass[0, index], cumulative[0, index]
        elif len(mass) == len(noise):
            index = (torch.searchsorted(cumulative.contiguous(), u[:, None].contiguous(), right=True)[:, 0] - 1).clamp(0, mass.shape[-1] - 1)
            row = torch.arange(len(noise), device=noise.device)
            selected_mass, left = mass[row, index], cumulative[row, index]
        else:
            raise ValueError("transport condition/source batch mismatch")
        fraction = (u - left) / selected_mass
        reference_u = self.reference_edges[index] + fraction * self.reference_mass[index]
        latent = math.sqrt(2) * torch.erfinv(2 * reference_u.clamp(1e-12, 1 - 1e-12) - 1)
        return latent, index, fraction

    def latent_from_features(self, features, kappa, noise):
        _, mass, cumulative = self.geometry(features, kappa)
        return self.inverse(mass, cumulative, noise)[0][:, None]

    @torch.no_grad()
    def sample(self, obs, kappa, generator=None, *, noise=None):
        if obs.ndim != 2 or obs.shape[-1] != self.obs_dim or not len(obs):
            raise ValueError("invalid rank-transport state batch")
        if noise is None:
            noise = torch.randn(len(obs), 1, generator=generator, device=obs.device)
        if noise.shape != (len(obs), 1) or not torch.isfinite(noise).all():
            raise ValueError("invalid rank-transport noise batch")
        k = torch.as_tensor(kappa, device=obs.device).expand(len(obs))
        if not torch.isfinite(k).all() or (k < 1).any() or (k > 8).any():
            raise ValueError("kappa must be within [1,8]")
        if (k == 1).all():
            return noise.tanh()
        if torch.equal(obs, obs[:1].expand_as(obs)) and (k == k[0]).all():
            features = self.encoder.features(obs[:1])
            output = self.latent_from_features(features, k[0], noise)
        else:
            features = self.encoder.features(obs)
            output = self.latent_from_features(features, k, noise)
        return output.to(noise.dtype).tanh()

    def encoding_with_state_jacobian(self, one_obs):
        if one_obs.shape != (1, self.obs_dim):
            raise ValueError("one existing normalized state required")
        with torch.enable_grad():
            features = self.encoder._features(one_obs)[0]
            jacobian = torch.func.jacfwd(lambda x: self.encoder._features(x[None])[0])(one_obs[0])
        return features.detach(), jacobian.detach()

    @torch.no_grad()
    def transport_with_jacobian(self, features, feature_jacobian, kappa, noise):
        """Columns d/dz, d/d(normalized state), d/dlog(kappa); no neighboring queries."""
        if features.ndim != 1 or feature_jacobian.shape != (len(features), self.obs_dim):
            raise ValueError("one encoded state and its state Jacobian required")
        rank, mass, cumulative = self.geometry(features[None], kappa)
        rank, mass = rank[0], mass[0]
        latent, index, fraction = self.inverse(mass[None], cumulative, noise)
        lo, mix = self.interpolation_lower, self.interpolation_fraction[:, None]
        rank_jacobian = .5 * torch.lerp(feature_jacobian.double()[lo], feature_jacobian.double()[lo + 1], mix)
        rank_jacobian = rank_jacobian * (rank > 1e-12)[:, None]
        dlog = (float(kappa) - 1) * rank_jacobian / rank[:, None]
        mass_jacobian = mass[:, None] * (dlog - (mass[:, None] * dlog).sum(0))
        kappa_jacobian = float(kappa) * mass * (rank.log() - (mass * rank.log()).sum())
        prefix = torch.cat([mass_jacobian.new_zeros(1, self.obs_dim), mass_jacobian.cumsum(0)[:-1]], 0)
        kappa_prefix = torch.cat([kappa_jacobian.new_zeros(1), kappa_jacobian.cumsum(0)[:-1]])
        density = (-.5 * latent.square()).exp() / math.sqrt(2 * math.pi)
        coefficient = self.reference_mass[index] / (mass[index] * density)
        gz = coefficient * (-.5 * noise[:, 0].double().square()).exp() / math.sqrt(2 * math.pi)
        gs = -coefficient[:, None] * (prefix[index] + fraction[:, None] * mass_jacobian[index])
        gk = -coefficient * (kappa_prefix[index] + fraction * kappa_jacobian[index])
        limit = float(torch.atanh(noise.new_tensor(.999)))
        active = latent.abs() < limit
        jacobian = torch.cat([gz[:, None], gs, gk[:, None]], -1) * active[:, None]
        target = torch.atanh(latent.to(noise.dtype).tanh().clamp(-.999, .999))[:, None]
        return target, jacobian.to(noise.dtype)


def load_rank_transport(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("kind") != "rank_transport.v1":
        raise ValueError("explicit numerical rank-transport teacher required")
    model = RankTransport(state["spec"])
    model.load_state_dict(state["actor"])
    return model.eval(), NormSnapshot(**state["norm"]), state
