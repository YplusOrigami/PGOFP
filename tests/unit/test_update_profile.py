import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rlharness.config.compose import compose
from rlharness.experiments.benchmark_suite import suite_lock
from rlharness.experiments.update_profile import main, snapshot_checkpoint
from rlharness.training.runner import Runner
from rlharness.utils.provenance import file_sha256


def make_checkpoint(path):
    cfg = compose(["env=toy", "algorithm=gaussian_flame_m", "prior=gaussian", "device=cpu",
                   "replay.capacity=32", "train.batch_size=8", "train.learning_starts=1",
                   "network.actor_hidden=[16,16]", "network.critic_hidden=[16,16]",
                   "algorithm.K_train=4", "algorithm.K_local=2", "algorithm.density.steps=1"])
    runner = Runner(cfg, run_dir=path).build()
    runner.logger = SimpleNamespace(wandb_id=None, last_step=0)
    runner.collector.reset()
    spec = runner.source_sched.spec_at(0)
    for _ in range(8):
        runner.env_transitions += runner.collector.step(None, spec, runner.norm.snapshot(), runner.env_transitions, True)
    checkpoint = runner.ckpt.save("last", runner.state_dict(), replay=runner.replay)
    runner.pool.close()
    runner.eval_pool.close()
    return checkpoint


def test_snapshot_checks_both_files_and_never_modifies_source(tmp_path):
    checkpoint = make_checkpoint(tmp_path / "original")
    original = {p: file_sha256(p) for p in checkpoint.parent.rglob("*") if p.is_file()}
    copied, replay, meta = snapshot_checkpoint(checkpoint, tmp_path / "copy/checkpoints")
    assert file_sha256(copied) == meta["sha256"]
    assert file_sha256(replay) == meta["replay"]["sha256"]
    assert original == {p: file_sha256(p) for p in original}
    checkpoint.parent.joinpath("replay/replay.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        snapshot_checkpoint(checkpoint, tmp_path / "bad-copy/checkpoints")


def test_refuses_to_profile_while_launcher_holds_lock(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": []}))
    with suite_lock(tmp_path), pytest.raises(Exception, match="already holds"):
        main(["--matrix", str(tmp_path), "--steps", "1"])


def test_real_cpu_profile_compares_workers_and_leaves_checkpoint_bytes_unchanged(tmp_path):
    checkpoint = make_checkpoint(tmp_path / "original")
    original = {p: file_sha256(p) for p in checkpoint.parent.rglob("*") if p.is_file()}
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "profile"
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    result = subprocess.run([sys.executable, str(root / "scripts/profile_flow_update.py"),
                             "--checkpoint", str(checkpoint), "--matrix", str(tmp_path / "no-matrix"),
                             "--device", "cpu", "--concurrency", "1,2", "--steps", "2", "--warmup", "1",
                             "--trace-steps", "1", "--output", str(output)],
                            env=env, capture_output=True, text=True, timeout=90, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "completed" and summary["formal_training"] is False
    assert [b["concurrency"] for b in summary["benchmarks"]] == [1, 2]
    assert all(b["total_updates_per_second"] > 0 for b in summary["benchmarks"])
    assert (output / "trace/worker0/trace.json").is_file()
    operators = json.loads((output / "trace/worker0/operators.json").read_text())
    assert any(o["name"] == "PGOFP/actor_diagnostics" for o in operators)
    assert any(o["name"] == "PGOFP/density_proxy" for o in operators)
    assert original == {p: file_sha256(p) for p in original}
    assert not list(output.glob("inputs_*"))
