"""Paired bootstrap selection uses actual environment returns, never training-Q scores."""
import numpy as np


def select_paired(old_returns, candidates, *, confidence=0.95, bootstrap=2000, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    old = np.asarray(old_returns)
    if len(old) < 2:
        raise ValueError("paired selection requires at least two episodes")
    indices = rng.integers(len(old), size=(bootstrap, len(old)))
    reports = {}
    eligible = []
    for k, returns in candidates.items():
        values = np.asarray(returns)
        if values.shape != old.shape or not np.isfinite(values).all() or not np.isfinite(old).all():
            raise ValueError("paired returns must be finite and have equal shapes")
        delta = values - old
        lower = float(np.quantile(delta[indices].mean(axis=1), 1 - confidence))
        reports[str(k)] = {"mean_return": float(values.mean()), "mean_paired_gain": float(delta.mean()), "gain_lower_bound": lower}
        if lower > 0:
            eligible.append((float(values.mean()), float(k)))
    # Smaller strength wins exact/tolerance ties, with stable sorting.
    selected = None
    if eligible:
        best = max(v for v, _ in eligible)
        selected = min(k for v, k in eligible if np.isclose(v, best, rtol=1e-5, atol=1e-8))
    return selected, reports
