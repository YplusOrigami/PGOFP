"""Training-parent isolation and exact simulator branch semantics."""

import json
import shutil

import gymnasium as gym
import numpy as np
import pytest
import torch

from rlharness.algorithms.best_of_kappa.learner import Reference
from rlharness.experiments.kappa_failure_coverage import (
    collect_branches,
    inherit_probe,
    start_pool,
    write_augmented_dataset,
)
from rlharness.experiments.kappa_mujoco_data import (
    collect_fixed_dataset,
    file_hash,
    load_dataset,
    physical_action,
    restore,
)


def test_failure_source_pool_uses_only_training_terminations_and_same_parent():
    arrays = {
        "trajectory_id": np.repeat(np.arange(3), 5),
        "terminated": np.array([0, 0, 0, 0, 1] * 3),
    }
    train = np.arange(5)
    assert np.array_equal(start_pool(arrays, train, "failure", 3), [2, 3, 4])
    assert np.array_equal(start_pool(arrays, train, "uniform"), train)
    arrays["terminated"][4] = 0
    with pytest.raises(ValueError, match="training split has no"):
        start_pool(arrays, train, "failure")


@pytest.mark.mujoco
def test_branches_preserve_policy_replay_split_and_frozen_train_normalization(tmp_path):
    parent = tmp_path / "parent"
    reference = Reference(1)
    collect_fixed_dataset(
        "InvertedDoublePendulum-v5", reference, parent / "data.npz",
        seed=11, minimum_steps=180, episode_cap=20,
    )
    arrays, state, norm = load_dataset(parent / "data.npz")
    branches, collection = collect_branches(
        "InvertedDoublePendulum-v5", arrays, state["splits"]["train"], reference,
        mode="failure", steps=31, horizon=3, window=8,
    )
    assert collection["steps"] == len(branches["obs"]) == 31
    assert np.isin(branches["parent_transition_index"], state["splits"]["train"]).all()
    assert np.all(branches["terminated"] + branches["truncated"] <= 1)
    assert collection["branches"] == int((branches["terminated"] + branches["truncated"]).sum())
    g = torch.Generator().manual_seed(28017)
    for obs, action in zip(branches["obs"], branches["action"]):
        expected = reference.sample(torch.as_tensor(obs[None]), 1, g)[0, 0].numpy()
        assert np.array_equal(expected, action)
    env = gym.make("InvertedDoublePendulum-v5")
    env.reset(seed=1)
    try:
        for i in [0, 15, 30]:
            restore(env, branches["physics"][i], branches["env_rng"][i])
            obs, reward, terminated, _, _ = env.unwrapped.step(physical_action(env, branches["action"][i]))
            assert np.allclose(obs, branches["next_obs"][i], atol=1e-6, rtol=1e-6)
            assert reward == pytest.approx(branches["reward"][i], abs=1e-5)
            assert bool(terminated) == bool(branches["terminated"][i])
    finally:
        env.close()
    root = tmp_path / "augmented"
    write_augmented_dataset(parent, root, branches, collection)
    augmented, new_state, new_norm = load_dataset(root / "data.npz")
    for key in arrays:
        expected = augmented[key][:len(arrays["obs"])] if key in branches else augmented[key]
        assert np.array_equal(arrays[key], expected)
    assert torch.equal(norm.mean, new_norm.mean) and torch.equal(norm.std, new_norm.std)
    assert norm.clip == new_norm.clip
    for split in ["validation", "test"]:
        assert np.array_equal(state["splits"][split], new_state["splits"][split])
    assert len(new_state["splits"]["train"]) == len(state["splits"]["train"]) + 31
    index = state["splits"]["validation"][:1]
    np.savez(parent / "mc_probe.npz", indices=index, obs=arrays["obs"][index])
    (parent / "mc_probe.json").write_text(json.dumps({
        "steps": 123, "dataset_sha256": file_hash(parent / "data.npz"),
    }))
    (parent / "reference.pt").write_bytes(b"identical frozen reference")
    shutil.copy2(parent / "reference.pt", root / "reference.pt")
    inherit_probe(parent, root)
    metadata = json.loads((root / "mc_probe.json").read_text())
    assert metadata["steps"] == 0 and metadata["inherited_environment_steps"] == 123
    assert metadata["dataset_sha256"] == file_hash(root / "data.npz")
    assert file_hash(root / "mc_probe.npz") == file_hash(parent / "mc_probe.npz")
    bad = dict(branches)
    bad["parent_transition_index"] = np.full(31, state["splits"]["validation"][0])
    with pytest.raises(ValueError, match="training split"):
        write_augmented_dataset(parent, tmp_path / "bad", bad, collection)
