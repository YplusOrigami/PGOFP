"""Extensions participate in composition, validation and dispatch without core edits."""
import pytest
from omegaconf import OmegaConf

from rlharness.algorithms import registry
from rlharness.algorithms.factory import build_agent
from rlharness.config.compose import compose, validate_schema
from rlharness.config.validate import validate_config
from rlharness.core.exceptions import ConfigError, UnsupportedCombinationError


@pytest.fixture(autouse=True)
def isolated_registry(monkeypatch):
    monkeypatch.setattr(registry, "_ALGORITHMS", dict(registry._ALGORITHMS))


def test_registration_defaults_and_factory_are_used_without_yaml():
    calls = []

    @registry.register_algorithm("test_custom", defaults={"params": {"coefficient": 2.0},
                                "forces": {"source.kind": "gaussian"}})
    def factory(cfg, env_spec, builder, device):
        calls.append((cfg.algorithm.params.coefficient, env_spec, builder, device))
        return "custom agent"

    cfg = compose(["env=toy", "algorithm=test_custom", "prior=gaussian",
                   "algorithm.params.coefficient=3.5"])
    validate_config(cfg)
    assert build_agent(cfg, "spec", "builder", "cpu") == "custom agent"
    assert calls == [(3.5, "spec", "builder", "cpu")]
    assert registry.get_algorithm("test_custom").agent_factory is factory
    assert cfg.source.kind == "gaussian"


def test_duplicate_unknown_and_wrong_factory_kind_are_errors():
    registry.register_algorithm("test_custom", lambda *args: None)
    with pytest.raises(ConfigError, match="registered twice"):
        registry.register_algorithm("test_custom", lambda *args: None)
    with pytest.raises(UnsupportedCombinationError, match="unknown algorithm"):
        compose(["algorithm=algorithm_that_does_not_exist"])
    with pytest.raises(ConfigError, match="not both"):
        registry.register_algorithm("test_both", lambda: None, runner_factory=lambda: None)
    cfg = compose(["env=toy", "prior=gaussian", "algorithm=ppo"])
    with pytest.raises(ConfigError, match="registered runner"):
        build_agent(cfg, None, None, "cpu")


def test_plugin_import_precedes_group_selection_and_persists(tmp_path, monkeypatch):
    module_name = "test_rlharness_extension_module"
    (tmp_path / f"{module_name}.py").write_text('''
from rlharness.algorithms.registry import register_algorithm
@register_algorithm("test_plugin", defaults={"params": {"gain": 0.5}, "forces": {"source.kind": "gaussian"}})
def make_agent(cfg, env_spec, builder, device):
    return cfg.algorithm.params.gain
''')
    monkeypatch.syspath_prepend(str(tmp_path))
    # Put plugins after algorithm deliberately; CLI argument order is immaterial.
    cfg = compose(["env=toy", "algorithm=test_plugin", f"plugins=[{module_name}]", "prior=gaussian"])
    try:
        restored = validate_schema(OmegaConf.create(OmegaConf.to_yaml(cfg)))
        validate_config(restored)
        assert build_agent(restored, None, None, "cpu") == 0.5
        assert list(restored.plugins) == [module_name]
    finally:
        import sys
        sys.modules.pop(module_name, None)


def test_custom_validator_and_structured_schema_stay_active():
    def check(cfg):
        if cfg.algorithm.params.scale < 0:
            raise ConfigError("scale must be nonnegative")
        return ["custom validator ran"]

    registry.register_algorithm("test_validated", lambda *args: None,
                                defaults={"params": {"scale": 1}, "forces": {"source.kind": "gaussian"}},
                                validator=check, updates=False)
    cfg = compose(["env=toy", "prior=gaussian", "algorithm=test_validated"])
    assert "custom validator ran" in validate_config(cfg)
    assert registry.get_algorithm("test_validated").updates is False
    cfg.algorithm.params.scale = -1
    with pytest.raises(ConfigError, match="nonnegative"):
        validate_config(cfg)
    with pytest.raises(ConfigError, match="invalid configuration"):
        compose(["algorithm=test_validated", "algorithm.unknown_field=1"])


@pytest.mark.parametrize("modules", ["os", None, ["module/path"], [1], ["missing_rlharness_extension"]])
def test_bad_plugin_selection_has_actionable_error(modules):
    with pytest.raises(ConfigError, match="plugin"):
        registry.load_plugins(modules)


def test_registered_runner_dispatches_without_agent_or_name_branch(tmp_path):
    from rlharness.training.session import build_runner

    def runner(cfg, run_dir=None):
        return (cfg.algorithm.name, run_dir)

    registry.register_algorithm("test_runner", runner_factory=runner)
    cfg = compose(["env=toy", "algorithm=test_runner", "prior=gaussian"])
    assert build_runner(cfg, run_dir=tmp_path) == ("test_runner", tmp_path)


@pytest.mark.parametrize("key", ["rollout_steps", "minibatch_size", "epochs"])
def test_ppo_invalid_collection_or_update_settings_rejected(key):
    cfg = compose(["algorithm=ppo", "env=toy", "prior=gaussian", f"algorithm.params.{key}=0"])
    with pytest.raises(ConfigError, match=key):
        validate_config(cfg)


def test_plugin_yaml_overrides_registered_defaults(tmp_path):
    from rlharness.config.compose import _load_group

    registry.register_algorithm("test_yaml", lambda *args: None,
                                defaults={"params": {"gain": 0.5, "bias": 1.0}})
    (tmp_path / "algorithm").mkdir()
    (tmp_path / "algorithm" / "test_yaml.yaml").write_text("params:\n  gain: 2.0\n")
    values = _load_group(tmp_path, "algorithm", "test_yaml")
    assert values["name"] == "test_yaml"
    assert values["params"] == {"gain": 2.0, "bias": 1.0}


def test_algorithm_name_cannot_bypass_group_defaults_or_constraints(tmp_path):
    with pytest.raises(ConfigError, match="use algorithm="):
        compose(["algorithm=sac", "algorithm.name=ppo"])
    (tmp_path / "algorithm").mkdir()
    (tmp_path / "experiment").mkdir()
    (tmp_path / "train.yaml").write_text("defaults:\n  - algorithm: sac\n  - experiment: switch\n")
    (tmp_path / "algorithm" / "sac.yaml").write_text("name: sac\n")
    (tmp_path / "experiment" / "switch.yaml").write_text("algorithm:\n  name: ppo\n")
    with pytest.raises(ConfigError, match="use algorithm="):
        compose(config_dir=tmp_path)


def test_plugin_parameters_participate_in_checkpoint_compatibility():
    from rlharness.training.checkpoint import check_resume_compat, compat_fingerprint
    from rlharness.core.exceptions import ResumeIncompatibleError
    from rlharness.core.specs import SCHEMA_VERSION

    cfg = compose(["env=toy", "algorithm=sac"])
    cfg.plugins = ["my_plugin"]
    previous = compat_fingerprint(cfg)
    state = {"compat": previous, "schema_version": SCHEMA_VERSION}
    cfg.algorithm.params.hidden = [16, 16]
    with pytest.raises(ResumeIncompatibleError):
        check_resume_compat(state, cfg, None, "episode_restart")
    assert previous != compat_fingerprint(cfg)
