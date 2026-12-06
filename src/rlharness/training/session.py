"""Algorithm-independent training and checkpoint reconstruction."""
from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from ..algorithms.registry import get_algorithm, load_plugins
from ..config.compose import validate_schema
from .checkpoint import CheckpointManager


def build_runner(cfg, run_dir=None):
    """Create a lifecycle runner; call ``build()`` before using its policy."""
    load_plugins(cfg.plugins)
    spec = get_algorithm(cfg.algorithm.name)
    if spec.runner_factory is not None:
        return spec.runner_factory(cfg, run_dir=run_dir)
    from .runner import Runner

    return Runner(cfg, run_dir=run_dir)


def runner_from_checkpoint(path, overrides=None, run_dir=None, mode="episode_restart"):
    """Rebuild the algorithm recorded in a checkpoint, including explicit plugins."""
    path = Path(path)
    state = CheckpointManager(path.parent.parent).load(path)
    cfg = OmegaConf.create(state["cfg_yaml"])
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    cfg = validate_schema(cfg)
    runner = build_runner(cfg, run_dir=run_dir).build()
    try:
        runner.load_state(state, mode)
        runner._checkpoint_path = path
    except BaseException:
        runner.close()
        raise
    return runner
