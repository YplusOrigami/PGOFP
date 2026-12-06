import gymnasium as gym
import numpy as np
import pytest

from rlharness.algorithms.best_of_kappa.learner import Reference
from rlharness.experiments.kappa_mujoco_data import snapshot, restore, collect_fixed_dataset, load_dataset


@pytest.mark.mujoco
def test_full_simulator_snapshot_replays_actual_next_transition():
    env = gym.make("InvertedDoublePendulum-v5")
    env.reset(seed=17)
    try:
        for _ in range(3):
            env.step(np.array([0.1], np.float32))
        state, rng = snapshot(env)
        first = env.unwrapped.step(np.array([-0.2], np.float32))
        restore(env, state, rng)
        second = env.unwrapped.step(np.array([-0.2], np.float32))
        assert np.allclose(first[0], second[0], atol=1e-10, rtol=1e-10)
        assert first[1:4] == second[1:4]
    finally:
        env.close()


@pytest.mark.mujoco
def test_fixed_collection_has_disjoint_trajectories_and_train_only_norm(tmp_path):
    path = tmp_path / "data.npz"
    report = collect_fixed_dataset(
        "InvertedPendulum-v5", Reference(1), path, seed=12, minimum_steps=12, episode_cap=3
    )
    data, state, norm = load_dataset(path)
    assert report["steps"] >= 12
    ids = [set(data["trajectory_id"][index]) for index in state["splits"].values()]
    assert all(ids[i].isdisjoint(ids[j]) for i in range(3) for j in range(i))
    assert np.allclose(norm.mean.numpy(), data["obs"][state["splits"]["train"]].mean(0), atol=1e-5)
    assert data["physics"].shape[0] == len(data["obs"])
