"""PPO participates in framework training, checkpoints, frozen evaluation and restart resume."""
import pytest
import torch

from rlharness.config.compose import compose
from rlharness.core.exceptions import ResumeIncompatibleError
from rlharness.training.checkpoint import CheckpointManager
from rlharness.training.ppo_runner import PPORunner


def _config(tmp_path, steps=23):
    return compose(["algorithm=ppo", "env=toy", "prior=gaussian", f"output_dir={tmp_path}",
                    f"train.total_env_steps={steps}", "algorithm.params.rollout_steps=16",
                    "algorithm.params.minibatch_size=8", "algorithm.params.epochs=1",
                    "algorithm.params.hidden=[8,8]", "eval.episodes=2", "eval.max_steps=4",
                    "eval.interval=0", "checkpoint.interval=0", "logging.tensorboard=false"])


def test_ppo_trains_partial_rollout_and_checkpoint_restores_policy(tmp_path):
    runner = PPORunner(_config(tmp_path)).build()
    before = {key: value.clone() for key, value in runner.trainer.policy.state_dict().items()}
    result = runner.train()
    assert result["outcome"] == "completed"
    assert result["env_transitions"] == 23  # the final 7 transitions form a partial rollout
    assert result["gradient_steps"] == 3
    assert any(not torch.equal(before[key], value) for key, value in runner.trainer.policy.state_dict().items())
    for name in ("last", "final", "best"):
        assert (runner.run_dir / "checkpoints" / f"{name}.pt").is_file()
    state = CheckpointManager(runner.run_dir).load(runner.run_dir / "checkpoints" / "final.pt")
    restored = PPORunner(_config(tmp_path), run_dir=tmp_path / "restored").build()
    try:
        restored.load_state(state, "episode_restart")
        first, _ = runner.evaluate_frozen(2, 30_000, deterministic=True)
        second, _ = restored.evaluate_frozen(2, 30_000, deterministic=True)
        assert [(episode.ret, episode.length) for episode in first] == [(episode.ret, episode.length) for episode in second]
        assert restored.env_transitions == 23
        before_count = restored.trainer.norm.count
        before_rng = restored.trainer.rng.torch("behavior_source").get_state().clone()
        restored.evaluate_frozen(2, 30_010)
        assert restored.trainer.norm.count == before_count
        assert torch.equal(before_rng, restored.trainer.rng.torch("behavior_source").get_state())
    finally:
        restored.close()


def test_ppo_resume_continues_counts_and_rejects_exact_resume(tmp_path):
    original = PPORunner(_config(tmp_path, steps=16)).build()
    original.train()
    state = CheckpointManager(original.run_dir).load(original.run_dir / "checkpoints" / "last.pt")
    restarted = PPORunner(_config(tmp_path, steps=32), run_dir=tmp_path / "restart").build()
    try:
        with pytest.raises(ResumeIncompatibleError, match="exact_resume"):
            restarted.load_state(state, "exact_resume")
        restarted.load_state(state, "episode_restart")
        assert restarted.env_transitions == 16
        result = restarted.train()
        assert result["env_transitions"] == 32
        assert result["gradient_steps"] > state["counters"]["gradient_steps"]
    finally:
        restarted.close()


def test_ppo_singleton_minibatch_is_finite(tmp_path):
    cfg = _config(tmp_path, steps=1)
    cfg.algorithm.params.minibatch_size = 1
    runner = PPORunner(cfg).build()
    result = runner.train()
    assert result["gradient_steps"] == 1
    assert all(torch.isfinite(value).all() for value in runner.trainer.policy.state_dict().values())


def test_ppo_interrupt_saves_restartable_checkpoint(tmp_path, monkeypatch):
    runner = PPORunner(_config(tmp_path, steps=32)).build()
    collect = runner.trainer.collect

    def interrupted(*args, **kwargs):
        collect(*args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(runner.trainer, "collect", interrupted)
    summary = runner.train()
    assert summary["outcome"] == "interrupted"
    checkpoint = runner.run_dir / "checkpoints" / "last.pt"
    state = CheckpointManager(runner.run_dir).load(checkpoint)
    assert state["counters"]["env_transitions"] == 16
    restarted = PPORunner(_config(tmp_path, steps=32), run_dir=tmp_path / "restart").build()
    try:
        restarted.load_state(state, "episode_restart")
        assert restarted.train()["env_transitions"] == 32
    finally:
        restarted.close()


def test_ppo_prior_single_rollout_changes_policy(tmp_path):
    from rlharness.training.prior_trainer import PPOTrainer

    trainer = PPOTrainer(_config(tmp_path, steps=16), seed=17)
    before = {key: value.clone() for key, value in trainer.policy.state_dict().items()}
    try:
        trainer.run(16)
        assert trainer.env_steps == 16
        assert any(not torch.equal(before[key], value) for key, value in trainer.policy.state_dict().items())
    finally:
        trainer.close()
