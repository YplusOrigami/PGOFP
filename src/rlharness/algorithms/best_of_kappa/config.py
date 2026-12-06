"""Reproducible defaults and preflight constraints for the staged algorithm."""
import math

from ...core.exceptions import ConfigError
from .sampling import ideal_kl

DEFAULTS = {
    "mode": "online", "method": "meanflow", "strengths": [1.0, 2.0, 4.0], "kappa_max": 16.0,
    "deploy_kappa": 2.0, "selection": "fixed", "selection_strengths": [1.0, 2.0, 4.0],
    "selection_episodes": 10, "selection_seed_base": 40000, "selection_bootstrap": 2000,
    "selection_confidence": 0.95, "kl_budget": None, "exploration_fraction": 0.05,
    "candidate_pool": 128, "sampler": "auto", "fqe_samples": 8,
    "critic_steps": 1000, "actor_steps": 1000, "collection_steps": 1000,
    "hidden": [128, 128, 128], "critic_hidden": [128, 128], "ode_steps": 32,
    "diagonal_ratio": 0.5, "atanh_eps": 0.001, "validation_fraction": 0.2,
    "time_sampling": "uniform", "time_mean": -0.4, "time_std": 1.0,
    "loss_power": 0.0, "loss_epsilon": 0.01, "time_condition": "r_t", "ema_decay": 0.0, "raw_time": False,
    "fm_time_sampling": "uniform", "fm_endpoint_fraction": 0.5, "fm_endpoint_power": 8.0,
    "coupling": "independent", "labels_per_state": 1,
    "kappa_features": "log",
    "dataset_path": None, "reference_checkpoint": None,
    "reference_ppo_artifact": None,
}


def validate(cfg):
    p = dict(cfg.algorithm.params)
    def require(ok, message):
        if not ok:
            raise ConfigError(f"best_of_kappa: {message}")
    require(p.get("time_sampling", "uniform") in ("uniform", "logit_normal"), "invalid time_sampling")
    require(p.get("kappa_features", "log") in ("log", "log_scale"), "invalid kappa_features")
    require(not (p.get('reference_checkpoint') and p.get('reference_ppo_artifact')),
            'choose either reference_checkpoint or reference_ppo_artifact')
    require(isinstance(p.get("raw_time", False), bool), "raw_time must be boolean")
    require(p.get("time_condition", "r_t") in ("r_t", "t_dt"), "invalid time_condition")
    require(math.isfinite(p.get("time_mean", -0.4)) and math.isfinite(p.get("time_std", 1.0)) and p.get("time_std", 1.0) > 0,
            "invalid time distribution")
    require(0 <= p.get("ema_decay", 0.0) < 1 and 0 <= p.get("loss_power", 0.0) <= 2 and p.get("loss_epsilon", 0.01) > 0,
            "invalid EMA / adaptive loss parameters")
    require(p.get("fm_time_sampling", "uniform") in ("uniform", "endpoint_mixture"), "invalid fm_time_sampling")
    require(0 <= p.get("fm_endpoint_fraction",.5) < 1 and math.isfinite(p.get("fm_endpoint_power",8)) and p.get("fm_endpoint_power",8) >= 1,
            "invalid FM endpoint mixture")
    require(p.get("coupling", "independent") in ("independent", "scalar_ot"), "invalid coupling")
    require(isinstance(p.get("labels_per_state",1),int) and p.get("labels_per_state",1) >= 1,
            "labels_per_state must be a positive integer")
    if p.get("coupling") == "scalar_ot":
        require(p.get("labels_per_state",1) >= 2, "scalar_ot requires labels_per_state>=2")
    require(p["mode"] in ("online", "offline", "collect"), "mode must be online|offline|collect")
    require(p["method"] in ("meanflow", "flow_matching"), "method must be meanflow|flow_matching")
    require(cfg.train.num_envs == 1, "this staged runner currently requires train.num_envs=1")
    require(cfg.prior.type == "none" and cfg.condition.mode == "public_state", "uses uniform / frozen-actor reference and public state, not a control prior")
    for name in ("candidate_pool", "fqe_samples", "critic_steps", "actor_steps", "collection_steps", "ode_steps", "selection_bootstrap"):
        require(isinstance(p[name], int) and p[name] >= 1, f"{name} must be a positive integer")
    require(isinstance(p["selection_episodes"], int) and p["selection_episodes"] >= 2, "selection_episodes must be >= 2 for paired uncertainty estimates")
    require(p["selection"] in ("fixed", "adaptive"), "selection must be fixed|adaptive")
    require(p["sampler"] in ("auto", "integer", "empirical"), "invalid sampler")
    require(0 <= p["exploration_fraction"] < 1, "exploration_fraction must lie in [0,1)")
    require(0 < p["validation_fraction"] < 1, "validation_fraction must lie in (0,1)")
    require(0 < p["selection_confidence"] < 1 and 0 <= p["diagonal_ratio"] <= 1, "invalid confidence or diagonal_ratio")
    require(0 < p["atanh_eps"] < 1 and math.isfinite(p["kappa_max"]) and p["kappa_max"] > 1, "invalid action epsilon or kappa_max")
    require(p["hidden"] and p["critic_hidden"] and all(isinstance(h, int) and h > 0 for h in list(p["hidden"]) + list(p["critic_hidden"])), "hidden dimensions must be positive integers")
    for key in ("strengths", "selection_strengths"):
        require(p[key] and all(math.isfinite(k) and 1 <= k <= p["kappa_max"] for k in p[key]), f"invalid {key}")
        require(len(set(p[key])) == len(p[key]), f"duplicate {key}")
    require(1 in p["strengths"], "strengths must include kappa=1 to reproduce the frozen reference")
    require(math.isfinite(p["deploy_kappa"]) and 1 <= p["deploy_kappa"] <= p["kappa_max"], "deploy_kappa outside the conditioning range")
    if p["sampler"] == "integer":
        require(all(float(k).is_integer() for k in p["strengths"]), "integer sampler requires integer strengths")
    if p["sampler"] != "empirical":
        require(all(k <= p["candidate_pool"] for k in p["strengths"] if float(k).is_integer()), "pool too small for exact integer strengths")
    if p["kl_budget"] is not None:
        require(math.isfinite(p["kl_budget"]) and p["kl_budget"] >= 0, "kl_budget must be nonnegative")
        if p["selection"] == "fixed":
            require(ideal_kl(p["deploy_kappa"]) <= p["kl_budget"], "deploy_kappa exceeds the ideal-target KL budget")
    if p["mode"] == "offline":
        require(p["selection"] == "fixed", "offline mode requires predeclared fixed selection")
        require(bool(p["dataset_path"]), "offline mode requires dataset_path")
    return []
