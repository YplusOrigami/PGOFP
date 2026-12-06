"""Analytic diagnostics: score CDF alone cannot detect loss of one action mode."""
import numpy as np


def bimodal_score(action):
    return 1 - (action.abs() - 1).abs()


def ks_distance(samples, cdf):
    x = np.sort(np.asarray(samples).reshape(-1))
    f = cdf(x)
    n = len(x)
    return float(max(np.max(np.arange(1, n + 1) / n - f), np.max(f - np.arange(n) / n)))


def action_cdf(a, k):
    a = np.asarray(a).clip(-2, 2)
    return np.select([a < -1, a < 0, a < 1],
                     [(a + 2).clip(0, 1) ** k / 4, 0.5 - (-a).clip(0, 1) ** k / 4,
                      0.5 + a.clip(0, 1) ** k / 4], default=1 - (2 - a).clip(0, 1) ** k / 4)


def analytic_metrics(actions, kappa):
    a = np.asarray(actions).reshape(-1)
    q = 1 - np.abs(np.abs(a) - 1)
    return {"score_ks": ks_distance(q, lambda x: x.clip(0, 1) ** kappa),
            "action_ks": ks_distance(a, lambda x: action_cdf(x, kappa)),
            "right_mass": float(np.mean(a > 0)), "mode_mass_error": float(abs(np.mean(a > 0) - 0.5)),
            "score_mean": float(q.mean()), "score_mean_theory": kappa / (kappa + 1),
            "score_mean_error": float(abs(q.mean() - kappa / (kappa + 1)))}
