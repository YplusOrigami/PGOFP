"""Algorithm extension points shared by configuration, training and checkpoint loading.

A plugin is an ordinary Python module that explicitly registers an agent or a complete
runner. Import it in every process with ``plugins=[my_package.algorithms]``; this list
is saved in the resolved configuration and checkpoint.
"""
from __future__ import annotations

import copy
import importlib
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Optional

from ..core.exceptions import ConfigError, UnsupportedCombinationError


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    agent_factory: Optional[Callable] = None
    runner_factory: Optional[Callable] = None
    defaults: Dict[str, Any] = field(default_factory=dict)
    validator: Optional[Callable] = None
    updates: bool = True
    description: str = ""


_ALGORITHMS: Dict[str, AlgorithmSpec] = {}


def register_algorithm(name: str, factory=None, *, runner_factory=None, defaults=None,
                       validator=None, updates: bool = True, description: str = ""):
    """Register an agent factory, as a decorator or a direct call.

    Agent factories receive ``(cfg, env_spec, condition_builder, device)`` and implement
    ``BaseAgent``. Complete runner factories receive ``(cfg, run_dir=None)`` and own
    collection, updates and checkpoint restoration. Supply exactly one kind of factory.
    Algorithm defaults use the structured ``algorithm`` schema, with custom options
    under ``params``. They may include ``forces`` (dotted configuration paths).
    """
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", name):
        raise ConfigError(f"invalid algorithm name {name!r}")
    if factory is not None and runner_factory is not None:
        raise ConfigError("provide an agent factory or runner_factory, not both")

    def install(fn):
        if name in _ALGORITHMS:
            raise ConfigError(f"algorithm {name!r} registered twice")
        if not callable(fn):
            raise ConfigError(f"algorithm {name!r} factory must be callable")
        values = copy.deepcopy(dict(defaults or {}))
        if values.get("name", name) != name:
            raise ConfigError(f"algorithm {name!r} defaults cannot change its name")
        values["name"] = name
        _ALGORITHMS[name] = AlgorithmSpec(
            name=name, agent_factory=fn if runner_factory is None else None,
            runner_factory=fn if runner_factory is not None else None,
            defaults=values, validator=validator, updates=bool(updates), description=description)
        return fn

    if runner_factory is not None:
        return install(runner_factory)
    return install(factory) if factory is not None else install


def get_algorithm(name: str) -> AlgorithmSpec:
    try:
        return _ALGORITHMS[name]
    except KeyError:
        raise UnsupportedCombinationError(
            f"unknown algorithm {name!r}; registered: {', '.join(algorithm_names())}. "
            "Load an extension with plugins=[your.module].") from None


def algorithm_names():
    return sorted(_ALGORITHMS)


def load_plugins(modules: Iterable[str]) -> None:
    """Import only modules explicitly selected by the user or saved configuration."""
    if isinstance(modules, str) or modules is None:
        raise ConfigError("plugins must be a list of Python module names, e.g. plugins=[my_package.algorithms]")
    for name in modules:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", name):
            raise ConfigError(f"invalid plugin module name {name!r}")
        try:
            importlib.import_module(name)
        except Exception as exc:
            raise ConfigError(f"cannot load algorithm plugin {name!r}: {type(exc).__name__}: {exc}") from exc


def _lazy_agent(module: str, cls: str):
    def build(cfg, env_spec, builder, device):
        factory = getattr(importlib.import_module(module, __package__), cls)
        return factory(cfg, env_spec, builder, device)
    return build


def _ppo_runner(cfg, run_dir=None):
    from ..training.ppo_runner import PPORunner

    return PPORunner(cfg, run_dir=run_dir)


def _validate_ppo(cfg):
    for key, default in (("rollout_steps", 2048), ("minibatch_size", 64), ("epochs", 10)):
        if int(cfg.algorithm.params.get(key, default)) < 1:
            raise ConfigError(f"algorithm.params.{key} must be >= 1")
    if cfg.train.total_env_steps % cfg.train.num_envs:
        raise ConfigError("PPO train.total_env_steps must be a multiple of train.num_envs")
    return []


# Imports stay lazy: listing algorithms or composing configs does not import learners.
for _name, _module, _cls, _description in (
    ("prior_flame_m", ".prior_flame", "PriorFlameAgent", "Prior-guided MeanFlow policy"),
    ("gaussian_flame_m", ".prior_flame", "PriorFlameAgent", "Gaussian-source MeanFlow control"),
    ("online_ofql", ".online_ofql", "OnlineOFQLAgent", "Online flow Q-learning baseline"),
    ("sac", ".baselines", "SACAgent", "Soft actor-critic"),
    ("controller_only", ".baselines", "ControllerOnlyAgent", "Frozen controller baseline"),
    ("flame_reference", ".flame_reference", "FlameReferenceAgent", "Unavailable reference placeholder"),
):
    register_algorithm(_name, _lazy_agent(_module, _cls), updates=_name != "controller_only",
                       description=_description)
register_algorithm("ppo", runner_factory=_ppo_runner, validator=_validate_ppo,
                   description="Proximal policy optimization")


def _kappa_runner(cfg, run_dir=None):
    from ..training.kappa_runner import BestOfKappaRunner

    return BestOfKappaRunner(cfg, run_dir=run_dir)


from .best_of_kappa.config import DEFAULTS as _KAPPA_DEFAULTS, validate as _validate_kappa

register_algorithm("best_of_kappa", runner_factory=_kappa_runner, validator=_validate_kappa,
                   defaults={"params": _KAPPA_DEFAULTS, "forces": {"source.kind": "gaussian"}},
                   description="Best-of-kappa conditional MeanFlow / FM distillation, FQE and frozen-reference iteration")
