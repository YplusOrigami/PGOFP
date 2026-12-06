"""Same labels, two generators: forward-time FM ODE and reverse-time one-step MeanFlow."""
from __future__ import annotations

import math

import torch
from torch import nn

from ...math.meanflow_target import meanflow_target
from ...networks.mean_flow import MeanFlowNet


class TimeConditionedNet(MeanFlowNet):
    """Keep JVP coordinates (x,r,t); apply the chain rule through (t,t-r) embedding."""
    def __init__(self, action_dim, cond_dim, *args, time_condition="r_t", raw_time=False, **kwargs):
        super().__init__(action_dim, cond_dim + (2 if raw_time else 0), *args, **kwargs)
        self.time_condition, self.raw_time = time_condition, raw_time

    def forward(self, z, r, t, cond):
        first = t - r if self.time_condition == "t_dt" else r
        if self.raw_time:
            cond = torch.cat([cond, first, t], dim=-1)
        return super().forward(z, first, t, cond)


def adaptive_regression_loss(error, power=0.0, epsilon=0.01):
    """Per-sample L2 norm, detached adaptive denominator (never differentiate the weight)."""
    squared = error.square().sum(dim=-1)
    weight = (squared.detach() + epsilon).pow(-power)
    return (squared * weight).mean() / error.shape[-1]


class ConditionalFlow(nn.Module):
    def __init__(self, obs_dim, action_dim, *, hidden=(128, 128, 128), kappa_max=16.0,
                 method="meanflow", ode_steps=32, diagonal_ratio=0.5, atanh_eps=1e-3,
                 time_embed_dim=16, time_max_freq=4.0, time_sampling="uniform",
                 time_mean=-0.4, time_std=1.0, loss_power=0.0, loss_epsilon=0.01,
                 time_condition="r_t", raw_time=False, fm_time_sampling="uniform",
                 fm_endpoint_fraction=0.5, fm_endpoint_power=8.0, kappa_features="log"):
        super().__init__()
        if method not in ("meanflow", "flow_matching"):
            raise ValueError("method must be meanflow|flow_matching")
        if kappa_max <= 1 or ode_steps < 1 or not 0 <= diagonal_ratio <= 1 or not 0 < atanh_eps < 1:
            raise ValueError("invalid kappa_max / ode_steps / diagonal_ratio / atanh_eps")
        if time_sampling not in ("uniform", "logit_normal") or time_condition not in ("r_t", "t_dt"):
            raise ValueError("invalid time_sampling / time_condition")
        if not (math.isfinite(time_mean) and math.isfinite(time_std) and time_std > 0 and
                math.isfinite(loss_power) and 0 <= loss_power <= 2 and math.isfinite(loss_epsilon) and loss_epsilon > 0):
            raise ValueError("invalid time distribution / adaptive loss parameters")
        self.time_sampling, self.time_mean, self.time_std = time_sampling, time_mean, time_std
        self.loss_power, self.loss_epsilon, self.time_condition = loss_power, loss_epsilon, time_condition
        if fm_time_sampling not in ("uniform", "endpoint_mixture") or not 0 <= fm_endpoint_fraction < 1 or not fm_endpoint_power >= 1:
            raise ValueError("invalid FM endpoint sampler")
        self.fm_time_sampling = fm_time_sampling
        self.fm_endpoint_fraction, self.fm_endpoint_power = fm_endpoint_fraction, fm_endpoint_power
        self.raw_time = raw_time
        self.obs_dim, self.action_dim = obs_dim, action_dim
        if kappa_features not in ("log", "log_scale"):
            raise ValueError("invalid kappa_features")
        self.kappa_features = kappa_features
        self.kappa_max, self.method, self.ode_steps = float(kappa_max), method, int(ode_steps)
        self.diagonal_ratio, self.atanh_eps = diagonal_ratio, atanh_eps
        cond_dim = obs_dim + 1 if kappa_features == "log" else 2 * obs_dim + 3
        self.net = TimeConditionedNet(action_dim, cond_dim, hidden, time_embed_dim,
                               "silu", False, time_max_freq, time_condition=time_condition, raw_time=raw_time)

    @property
    def nfe(self):
        return 1 if self.method == "meanflow" else 2 * self.ode_steps

    def condition(self, obs, kappa):
        k = torch.as_tensor(kappa, device=obs.device, dtype=obs.dtype)
        k = k.expand(len(obs)).reshape(-1, 1)
        if not torch.isfinite(k).all() or (k < 1).any() or (k > self.kappa_max).any():
            raise ValueError(f"kappa must be within [1,{self.kappa_max}]")
        base = [obs, k.log() / math.log(self.kappa_max)]
        if self.kappa_features == "log_scale":
            base.extend([k.reciprocal(), k / self.kappa_max, obs * (k / self.kappa_max)])
        return torch.cat(base, dim=-1)

    def time_pairs(self, n, generator, device):
        if self.time_sampling == "uniform":
            times = torch.rand(n, 2, generator=generator, device=device)
        else:
            times = torch.sigmoid(self.time_mean + self.time_std * torch.randn(n, 2, generator=generator, device=device))
        times = times.sort(dim=1).values
        r, t = times[:, :1], times[:, 1:]
        diagonal = torch.rand(n, 1, generator=generator, device=device) < self.diagonal_ratio
        return torch.where(diagonal, t, r), t

    def loss(self, obs, kappa, targets, generator=None, *, noise=None):
        # Labels and conditions are fixed in both the parameter regression and time JVP.
        cond = self.condition(obs.detach(), kappa).detach()
        clipped = targets.detach().clamp(-1 + self.atanh_eps, 1 - self.atanh_eps)
        y = torch.atanh(clipped)
        if noise is not None and noise.shape != y.shape:
            raise ValueError("noise shape must match teacher targets")
        z = torch.randn(y.shape, generator=generator, device=y.device) if noise is None else noise.detach().to(y)
        n = len(y)
        if self.method == "flow_matching":
            t = torch.rand(n, 1, generator=generator, device=y.device)
            if self.fm_time_sampling == "endpoint_mixture":
                focused = torch.rand(n,1,generator=generator,device=y.device) < self.fm_endpoint_fraction
                t = torch.where(focused, t.pow(1 / self.fm_endpoint_power), t)
            x = (1 - t) * z + t * y
            target = y - z
            prediction = self.net(x, torch.zeros_like(t), t, cond)
            jvp_norm = y.new_zeros(())
        else:
            # r remains fixed in the JVP even when the network embeds (t,t-r).
            r, t = self.time_pairs(n, generator, y.device)
            x = (1 - t) * y + t * z
            velocity = z - y
            target, jn = meanflow_target(lambda x, r, t: self.net(x, r, t, cond), x, r, t, velocity)
            prediction = self.net(x, r, t, cond)
            jvp_norm = jn.mean()
        error = prediction - target.detach()
        loss = adaptive_regression_loss(error, self.loss_power, self.loss_epsilon)
        return loss, {"actor/boundary_clip_fraction": float((targets != clipped).float().mean()),
                      "actor/jvp_norm": float(jvp_norm), "actor/raw_mse": float(error.detach().square().mean())}

    @torch.no_grad()
    def sample(self, obs, kappa, generator=None, *, noise=None):
        cond = self.condition(obs, kappa)
        z = torch.randn(len(obs), self.action_dim, generator=generator, device=obs.device) if noise is None else noise
        if self.method == "meanflow":
            return self.net.one_step(z, cond).tanh()
        # Heun from noise (t=0) to data (t=1). A full Euler jump is deliberately not used.
        x, dt = z, 1 / self.ode_steps
        r = torch.zeros(len(obs), 1, device=obs.device)
        for i in range(self.ode_steps):
            t = torch.full_like(r, i * dt)
            v = self.net(x, r, t, cond)
            v_next = self.net(x + dt * v, r, t + dt, cond)
            x = x + 0.5 * dt * (v + v_next)
        return x.tanh()
