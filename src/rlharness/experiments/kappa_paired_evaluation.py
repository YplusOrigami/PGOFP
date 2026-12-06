"""Paired episode diagnostics with strict seed alignment and no training-seed claims."""

import numpy as np


def paired_comparison(first, second, *, seed=22017, repeats=5000):
    """first-minus-second bootstrap, pairing on seed rather than row position."""
    if first["gamma"] != second["gamma"] or first.get("cap") != second.get("cap"):
        raise ValueError("paired evaluation gamma or cap mismatch")
    if repeats < 1:
        raise ValueError("positive bootstrap repeat count required")

    def indexed(result):
        rows = result["rows"]
        indexed_rows = {row["seed"]: row for row in rows}
        if not rows or len(indexed_rows) != len(rows):
            raise ValueError("nonempty unique episode seeds required")
        return indexed_rows

    a, b = indexed(first), indexed(second)
    if a.keys() != b.keys():
        raise ValueError("paired evaluations must have identical seed sets")
    seeds = sorted(a)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(seeds), size=(repeats, len(seeds)))
    metrics = {}
    for field in ("return", "discounted_return", "length", "terminated"):
        delta = np.array([float(a[s][field]) - float(b[s][field]) for s in seeds])
        if not np.isfinite(delta).all():
            raise ValueError("paired episode values must be finite")
        means = delta[indices].mean(1)
        metrics[field] = {
            "mean_difference": float(delta.mean()),
            "paired_bootstrap_95ci": np.quantile(means, [0.025, 0.975]).tolist(),
            "per_seed_difference": delta.tolist(),
        }
    returns = np.asarray(metrics["return"]["per_seed_difference"])
    return {
        "direction": "first minus second", "seeds": seeds, "episodes": len(seeds),
        "bootstrap_seed": seed, "bootstrap_repeats": repeats, "metrics": metrics,
        "return_wins": int((returns > 1e-9).sum()),
        "return_ties": int((np.abs(returns) <= 1e-9).sum()),
        "return_losses": int((returns < -1e-9).sum()),
        "uncertainty": "paired resampling of environment episodes; no independent training-seed inference",
        "multiplicity": "unadjusted descriptive intervals; primary contrast preregistered separately",
    }
