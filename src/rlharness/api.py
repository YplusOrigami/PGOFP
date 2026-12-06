"""Public extension and execution API for RL Harness."""
from .algorithms.base import BaseAgent, UpdateContext
from .algorithms.registry import algorithm_names, get_algorithm, register_algorithm
from .config.compose import compose
from .core.exceptions import ConfigError, HarnessError
from .core.types import ActionResult, ContextBatch, ReplayBatch, UpdateResult
from .training.session import build_runner, runner_from_checkpoint

__all__ = [
    "BaseAgent", "ConfigError", "HarnessError", "UpdateContext", "ActionResult", "ContextBatch", "ReplayBatch", "UpdateResult",
    "register_algorithm", "get_algorithm", "algorithm_names", "compose", "build_runner", "runner_from_checkpoint",
]
