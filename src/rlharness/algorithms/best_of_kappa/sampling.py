"""Detached shared-pool teacher labels, with unbiased randomized tie breaking."""
from __future__ import annotations

import math

import torch


def ideal_kl(kappa: float) -> float:
    if not math.isfinite(kappa) or kappa < 1:
        raise ValueError("kappa must be finite and >= 1")
    return math.log(kappa) - 1 + 1 / kappa


@torch.no_grad()
def best_of_kappa(actions, scores, strengths, generator=None, mode="auto"):
    """[B,M,A], [B,M] -> [B,L,A], diagnostics.

    Integers use the first n IID candidates exactly. Reals sample ranks from the
    empirical pool CDF. Each level shares candidates but has its own quantile draw.
    Ties use independent continuous keys shared across the levels of one pool.
    """
    if actions.ndim != 3 or scores.shape != actions.shape[:2] or actions.shape[1] < 1:
        raise ValueError("expected actions[B,M,A] and scores[B,M] with M >= 1")
    if not torch.isfinite(actions).all() or not torch.isfinite(scores).all():
        raise ValueError("teacher candidates and scores must be finite")
    if mode not in ("auto", "integer", "empirical"):
        raise ValueError("sampler must be auto|integer|empirical")
    levels = [float(k) for k in strengths]
    if not levels or any(not math.isfinite(k) or k < 1 for k in levels):
        raise ValueError("strengths must be nonempty, finite and >= 1")
    b, m, _ = actions.shape
    keys = torch.rand(b, m, generator=generator, device=actions.device)
    # Stable sort on the scores after a random-key permutation randomizes equal ranks.
    perm = keys.argsort(dim=1)
    order = perm.gather(1, scores.gather(1, perm).argsort(dim=1, stable=True))
    labels = []
    rows = torch.arange(b, device=actions.device)
    for k in levels:
        integer = k.is_integer() and mode != "empirical"
        if mode == "integer" and not integer:
            raise ValueError("integer sampler requires integer strengths")
        if integer:
            n = int(k)
            if n > m:
                raise ValueError("candidate pool must cover every integer strength")
            subset = scores[:, :n]
            tied = subset == subset.max(dim=1, keepdim=True).values
            index = keys[:, :n].masked_fill(~tied, -1).argmax(dim=1)
        else:
            v = torch.rand(b, generator=generator, device=actions.device)
            rank = (m * v.pow(1 / k)).ceil().long().clamp(1, m) - 1
            index = order[rows, rank]
        labels.append(actions[rows, index])
    sorted_scores = scores.sort(dim=1).values
    ties = (sorted_scores[:, 1:] == sorted_scores[:, :-1]).float().mean() if m > 1 else scores.new_zeros(())
    # Mean pairwise squared distance without constructing an M x M tensor.
    spread = 2 * actions.var(dim=1, unbiased=False).sum(dim=-1).mean() * m / max(m - 1, 1)
    return torch.stack(labels, dim=1).detach(), {
        "teacher/tie_fraction": float(ties), "teacher/score_span": float((scores.max(1).values - scores.min(1).values).mean()),
        "teacher/pairwise_squared_distance": float(spread),
    }
