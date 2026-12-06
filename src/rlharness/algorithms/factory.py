"""Build registered agents without algorithm-name branches in the training loop."""
from __future__ import annotations

from ..core.exceptions import ConfigError
from ..core.specs import EnvSpec
from ..networks.conditioning import ConditionBuilder
from .base import BaseAgent
from .registry import get_algorithm, load_plugins


def build_agent(cfg, env_spec: EnvSpec, builder: ConditionBuilder, device) -> BaseAgent:
    load_plugins(cfg.plugins)
    spec = get_algorithm(cfg.algorithm.name)
    if spec.agent_factory is None:
        raise ConfigError(f"algorithm {spec.name!r} uses its registered runner; construct it with build_runner")
    return spec.agent_factory(cfg, env_spec, builder, device)
