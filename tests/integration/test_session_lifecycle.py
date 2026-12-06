"""The public checkpoint API restores replay from its original run and switches policy modes."""
from types import SimpleNamespace

import pytest

from rlharness.api import build_runner, compose, runner_from_checkpoint


def test_session_reconstructs_original_replay_in_a_new_output_directory(tmp_path, monkeypatch):
    cfg = compose(["env=toy", "algorithm=sac", "train.total_env_steps=16", "train.learning_starts=4",
                   "train.batch_size=4", "replay.capacity=32", "algorithm.params.hidden=[8,8]",
                   "eval.episodes=1", "eval.max_steps=2", "eval.interval=0", "checkpoint.interval=0",
                   "logging.tensorboard=false", f"output_dir={tmp_path}"])
    original = build_runner(cfg).build()
    original.train()
    resumed = runner_from_checkpoint(original.run_dir / "checkpoints" / "last.pt", run_dir=tmp_path / "resumed")
    try:
        resumed.logger = SimpleNamespace(event=lambda *args, **kwargs: None)
        resumed._start_collection()
        assert len(resumed.replay) == len(original.replay) == 16
        assert resumed.env_transitions == 16
        modes = []
        monkeypatch.setattr(resumed.agent, "eval_mode", lambda: modes.append("eval"))
        monkeypatch.setattr(resumed.agent, "train_mode", lambda: modes.append("train"))
        resumed.evaluate_frozen(1, 42, max_steps=2)
        assert modes == ["eval", "train"]

        def fail(*args, **kwargs):
            raise RuntimeError("policy failure")

        monkeypatch.setattr(resumed.evaluator, "run", fail)
        with pytest.raises(RuntimeError, match="policy failure"):
            resumed.evaluate_frozen(1, 42)
        assert modes == ["eval", "train", "eval", "train"]
    finally:
        resumed.close()
