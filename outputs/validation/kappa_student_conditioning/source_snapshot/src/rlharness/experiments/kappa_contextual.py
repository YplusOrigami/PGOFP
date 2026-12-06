"""State-dependent bimodal benchmark with exact score/action CDFs and mode masses.

The reference and score both depend on state. No learned model is used to define
acceptance targets, and no state averaging is used to declare a pass.
"""

from __future__ import annotations

import numpy as np
import torch

from ..algorithms.best_of_kappa.diagnostics import ks_distance

TRAIN_STATES = [-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]
VALID_STATES = [-0.875, -0.375, 0.125, 0.625]
TEST_STATES = [-0.625, -0.125, 0.375, 0.875]
TRAIN_KAPPAS = [1.0, 2.0, 4.0, 8.0, 16.0]
TEST_KAPPAS = [1.0, 2.0, 4.0, 8.0, 16.0, 3.5, 6.0, 12.0]


def parameters(s):
    s = np.asarray(s, dtype=np.float64)
    return (
        0.5 + 0.15 * s,
        -1 + 0.2 * s,
        1 + 0.2 * np.sin(np.pi * s / 2),
        0.45 + 0.05 * np.cos(np.pi * s / 2),
        0.45 - 0.05 * np.cos(np.pi * s / 2),
        -0.1 * s,
        0.1 * s,
    )


def score_cdf(y, s):
    p, _, _, _, _, bl, br = parameters(s)
    y = np.asarray(y, dtype=np.float64)
    return (1 - p) * np.clip(y - bl, 0, 1) + p * np.clip(y - br, 0, 1)


def score_integral(lo, hi, s, k):
    """Integral of k*F_mu(y)^(k-1) dy, split at all score-density breakpoints."""
    _, _, _, _, _, bl, br = parameters(s)
    cuts = sorted(set([float(bl), float(bl + 1), float(br), float(br + 1)]))
    lo, hi = np.broadcast_arrays(np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64))
    out = np.zeros_like(lo)
    for a, b in zip(cuts[:-1], cuts[1:]):
        low = np.maximum(lo, a)
        high = np.minimum(hi, b)
        valid = high > low
        slope = (score_cdf(b, s) - score_cdf(a, s)) / (b - a)
        if slope > 0:
            out += np.where(valid, (score_cdf(high, s) ** k - score_cdf(low, s) ** k) / slope, 0)
    return out


def mode_mass(s, k):
    p, _, _, _, _, bl, br = parameters(s)
    return float(p * score_integral(br, br + 1, s, k))


def expected_score(s, k):
    _, _, _, _, _, bl, br = parameters(s)
    cuts = sorted(set([float(bl), float(bl + 1), float(br), float(br + 1)]))
    integral = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        low, high = score_cdf(a, s), score_cdf(b, s)
        slope = (high - low) / (b - a)
        if slope > 0:
            integral += (high ** (k + 1) - low ** (k + 1)) / (slope * (k + 1))
    return cuts[-1] - integral


def action_cdf(a, s, k, variant="half_uniform"):
    p, ml, mr, wl, wr, bl, br = parameters(s)
    a = np.asarray(a, dtype=np.float64)
    total = np.zeros_like(a)
    intervals = (
        [(ml - wl, ml, ml + wl, 1 - p, bl), (mr - wr, mr, mr + wr, p, br)]
        if variant == "gapped"
        else [(-2.0, ml, 0.0, 1 - p, bl), (0.0, mr, 2.0, p, br)]
    )
    for lo, center, hi, weight, bias in intervals:
        rising = bias + (a - lo) / (center - lo)
        falling = bias + (hi - a) / (hi - center)
        at_score = np.clip(np.where(a <= center, rising, falling), bias, bias + 1)
        left = weight * (center - lo) / (hi - lo) * score_integral(bias, at_score, s, k)
        right = weight * (hi - center) / (hi - lo) * score_integral(bias, at_score, s, k)
        full = weight * score_integral(bias, bias + 1, s, k)
        total += np.where(a <= center, left, full - right)
    return total


def score_np(a, s, variant="half_uniform"):
    _, ml, mr, wl, wr, bl, br = parameters(s)
    a = np.asarray(a)
    if variant == "gapped":
        return np.maximum(bl + 1 - np.abs(a - ml) / wl, br + 1 - np.abs(a - mr) / wr)
    left = bl + np.where(a <= ml, (a + 2) / (ml + 2), -a / (-ml))
    right = br + np.where(a <= mr, a / mr, (2 - a) / (2 - mr))
    return np.where(a <= 0, left, right)


def score_torch(actions, states, variant="half_uniform"):
    # actions [B,M,1] in physical coordinates; states [B,1].
    s = states[:, 0, None]
    ml = -1 + 0.2 * s
    mr = 1 + 0.2 * torch.sin(torch.pi * s / 2)
    wl = 0.45 + 0.05 * torch.cos(torch.pi * s / 2)
    wr = 0.45 - 0.05 * torch.cos(torch.pi * s / 2)
    a = actions[..., 0]
    if variant == "gapped":
        return torch.maximum(-0.1 * s + 1 - (a - ml).abs() / wl, 0.1 * s + 1 - (a - mr).abs() / wr)
    left = -0.1 * s + torch.where(a <= ml, (a + 2) / (ml + 2), -a / (-ml))
    right = 0.1 * s + torch.where(a <= mr, a / mr, (2 - a) / (2 - mr))
    return torch.where(a <= 0, left, right)


@torch.no_grad()
def reference_sample(states, count, generator, variant="half_uniform"):
    s = states[:, 0, None]
    p = 0.5 + 0.15 * s
    right = torch.rand(len(states), count, generator=generator, device=states.device) < p
    offset = 2 * torch.rand(len(states), count, generator=generator, device=states.device) - 1
    ml = -1 + 0.2 * s
    mr = 1 + 0.2 * torch.sin(torch.pi * s / 2)
    wl = 0.45 + 0.05 * torch.cos(torch.pi * s / 2)
    wr = 0.45 - 0.05 * torch.cos(torch.pi * s / 2)
    if variant == "gapped":
        physical = torch.where(right, mr + wr * offset, ml + wl * offset)
    else:
        physical = torch.where(right, 1 + offset, -1 + offset)
    return physical[..., None] / 2  # actor uses normalized [-1,1], physical domain [-2,2]


def metrics(actions, s, k, variant="half_uniform"):
    a = np.asarray(actions).reshape(-1)
    p, ml, mr, wl, wr, _, _ = parameters(s)
    q = score_np(a, s, variant)
    mass = float(np.mean(a > ((ml + mr) / 2 if variant == "gapped" else 0)))
    expected = mode_mass(s, k)
    outside = (
        ((np.abs(a - ml) > wl) & (np.abs(a - mr) > wr)) if variant == "gapped" else (np.abs(a) > 2)
    ).mean()
    return {
        "score_ks": ks_distance(q, lambda x: score_cdf(x, s) ** k),
        "action_ks": ks_distance(a, lambda x: action_cdf(x, s, k, variant)),
        "mode_mass_error": abs(mass - expected),
        "right_mass": mass,
        "expected_right_mass": expected,
        "out_of_support_fraction": float(outside),
        "score_mean": float(q.mean()),
        "reference_right_mass": float(p),
        "score_mean_theory": float(expected_score(s, k)),
        "score_mean_error": float(abs(q.mean() - expected_score(s, k))),
    }
