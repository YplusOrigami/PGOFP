"""Teacher-only empirical density weights and exact condition-feature expansion."""

from __future__ import annotations

import torch


def teacher_transport_jacobian(teacher, obs, kappa, noise):
    """Scalar Heun endpoint and exact input Jacobian at existing training points.

    Differentiate through the frozen solver, bypassing sample's inference-only
    no_grad wrapper. No neighboring state or strength is queried. Columns are
    derivatives with respect to source noise, state, and log strength.
    """
    if teacher.action_dim != 1 or teacher.method != "flow_matching" or obs.shape[-1] != teacher.obs_dim:
        raise ValueError("scalar contextual FM teacher required for transport Jacobian")
    with torch.enable_grad():
        obs = obs.detach().requires_grad_()
        k = torch.full((len(obs),), float(kappa), dtype=obs.dtype, device=obs.device, requires_grad=True)
        z = noise.detach().requires_grad_()
        cond = teacher.condition(obs, k)
        x = z
        dt = 1 / teacher.ode_steps
        r = torch.zeros_like(z)
        for i in range(teacher.ode_steps):
            t = torch.full_like(r, i * dt)
            v = teacher.net(x, r, t, cond)
            vn = teacher.net(x + dt * v, r, t + dt, cond)
            x = x + 0.5 * dt * (v + vn)
        y = torch.atanh(x.tanh().clamp(-0.999, 0.999))
        gz, gs, gk = torch.autograd.grad(y.sum(), (z, obs, k))
    return y.detach(), torch.cat([gz, gs, gk[:, None] * k.detach()[:, None]], dim=-1).detach()


def grouped_transport_jacobian_loss(predicted, target, weights, obs_dim, scale_floor=0.25):
    """Equal source/state/log-strength group weights, independent of state dimension."""
    if predicted.shape != target.shape or predicted.shape[-1] != obs_dim + 2:
        raise ValueError("scalar transport Jacobian dimensions do not match")
    normalized = ((predicted - target.detach()) / (scale_floor + target.detach().abs())).square()
    groups = torch.stack(
        [normalized[..., 0], normalized[..., 1 : 1 + obs_dim].mean(-1), normalized[..., -1]], dim=-1
    )
    return (weights * groups).mean()


@torch.no_grad()
def transport_density_weights(cache, window=32, floor=0.05, ceiling=100.0):
    """Local latent density squared, clipped and globally mean-normalized.

    A latent error times the target density approximates a CDF error. Weights
    depend only on frozen teacher samples; they never query analytic truth.
    Shape [..., samples, 1] keeps every state/kappa condition independent.
    """
    if (
        cache.ndim < 2
        or cache.shape[-1] != 1
        or cache.shape[-2] < 2
        or window < 1
        or not 0 < floor <= ceiling
        or not torch.isfinite(cache).all()
    ):
        raise ValueError("invalid scalar transport cache / density window")
    y, order = cache.detach()[..., 0].sort(dim=-1)
    n = y.shape[-1]
    ranks = torch.arange(n, device=y.device)
    lo = (ranks - window).clamp_min(0)
    hi = (ranks + window).clamp_max(n - 1)
    density = ((hi - lo).to(y) / n) / (y[..., hi] - y[..., lo]).clamp_min(1e-4)
    sorted_weights = density.square().clamp(floor, ceiling)
    weights = torch.empty_like(sorted_weights).scatter_(-1, order, sorted_weights)
    return (weights / weights.mean())[..., None]


def load_transport_warm_start(actor, state):
    """Expand log-only condition inputs with zero weights, preserving the function.

    Noise, old state/log-kappa features, and both time embeddings retain their
    original columns. Other architecture changes are deliberately rejected.
    """
    weights = {k: v.clone() for k, v in state["actor"].items()}
    old_features = state.get("recipe", {}).get("kappa_features", "log")
    if old_features == actor.kappa_features:
        actor.load_state_dict(weights)
        return
    if (
        old_features != "log"
        or actor.kappa_features != "log_scale"
        or actor.raw_time
        or state.get("recipe", {}).get("raw_time")
    ):
        raise ValueError("unsupported warm-start feature change")
    key = "net.net.body.0.weight"
    old = weights[key]
    new = torch.zeros_like(actor.state_dict()[key])
    old_offset = actor.action_dim + actor.obs_dim + 1
    new_offset = actor.action_dim + 2 * actor.obs_dim + 3
    if old.shape[0] != new.shape[0] or old.shape[1] - old_offset != new.shape[1] - new_offset:
        raise ValueError("warm start requires the same hidden and time architecture")
    new[:, :old_offset] = old[:, :old_offset]
    new[:, new_offset:] = old[:, old_offset:]
    weights[key] = new
    actor.load_state_dict(weights)
