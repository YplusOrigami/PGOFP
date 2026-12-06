"""Public CLI acceptance: training updates -> persisted state -> fresh-process evaluation."""
from pathlib import Path

import pytest

from scripts.verify_framework import verify_case


@pytest.mark.parametrize("algorithm", ["sac", "ppo", "gaussian_flame_m"])
def test_builtin_cli_train_checkpoint_and_evaluate(tmp_path: Path, algorithm: str):
    result = verify_case(algorithm, "toy", tmp_path, steps=32)
    assert result["gradient_steps"] > 0
    assert result["eval_episodes"] == 2


def test_external_algorithm_survives_fresh_process_checkpoint_evaluation(tmp_path: Path):
    """Evaluation imports the plugin stored in cfg_yaml without a second CLI override."""
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "acceptance_plugin.py").write_text(
        "from rlharness.algorithms.registry import register_algorithm\n"
        "from rlharness.algorithms.baselines import SACAgent\n\n"
        "@register_algorithm('external_sac', defaults={'forces': {'source.kind': 'gaussian'}})\n"
        "class ExternalSAC(SACAgent):\n"
        "    pass\n"
    )
    result = verify_case(
        "external_sac", "toy", tmp_path, steps=32,
        extra_overrides=["plugins=[acceptance_plugin]"], module_paths=[plugin_dir],
    )
    assert result["gradient_steps"] > 0
