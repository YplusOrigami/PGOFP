"""Critic-only clipping ablation, checkpoint restoration and exact continuation."""

import json
import shutil

import numpy as np
import pytest
import torch

from rlharness.algorithms.best_of_kappa.ppo_reference import PPOReference
from rlharness.experiments.kappa_mujoco_data import STATE_SIGNATURE, file_hash
from rlharness.experiments.kappa_mujoco_fqe import fit_fqe, load_fqe
from rlharness.experiments.kappa_residual_q import PPOResidualTwinQ
from rlharness.networks.gaussian_policy import TanhGaussianPolicy
from rlharness.utils.normalization import NormSnapshot


@pytest.fixture
def fqe_inputs(tmp_path):
    root = tmp_path / "run"
    root.mkdir()
    torch.manual_seed(81)
    policy = TanhGaussianPolicy(4, 1, (8,))
    norm = NormSnapshot(torch.zeros(4), torch.ones(4), 10.0, 0)
    reference = PPOReference({
        "policy": policy.state_dict(), "policy_config": {"hidden_dims": [8]},
        "obs_dim": 4, "action_dim": 1, "env_id": "synthetic",
        "artifact_hash": "frozen", "norm": norm.__dict__,
    })
    torch.save(reference.state_dict(), root / "reference.pt")
    rng = np.random.default_rng(15)
    obs = (20 * rng.normal(size=(48, 4))).astype(np.float32)
    actions = reference.sample(torch.from_numpy(obs), 1, torch.Generator().manual_seed(3))[:, 0]
    np.savez(root / "data.npz", obs=obs, next_obs=obs * 0.9, action=actions.numpy(),
             reward=np.ones(48, np.float32), terminated=np.zeros(48, np.float32),
             physics_signature=STATE_SIGNATURE)
    torch.save({"norm": norm.__dict__, "dataset_sha256": file_hash(root / "data.npz"),
                "splits": {"train": np.arange(32), "validation": np.arange(32, 40),
                           "test": np.arange(40, 48)}}, root / "data.pt")
    (root / "protocol.json").write_text(json.dumps({
        "reference_hash": "frozen", "seed": 17, "fqe_lr": 1e-4, "fqe_steps": 4,
        "fqe_hidden": [8, 8], "fqe_batch": 8, "fqe_samples": 2,
        "gamma": 0.99, "target_tau": 0.005, "scientific_acceptance": False,
    }))
    return root, reference, norm


def test_critic_unclipping_preserves_ppo_and_recovers_distinct_states(fqe_inputs):
    _, reference, norm = fqe_inputs
    unclipped = NormSnapshot(norm.mean, norm.std, float("inf"), norm.version)
    a = PPOResidualTwinQ(4, 1, [8], reference, norm, layer_norm=True)
    b = PPOResidualTwinQ(4, 1, [8], reference, unclipped, layer_norm=True)
    obs = torch.tensor([[20.0, 0, 0, 0], [30.0, 0, 0, 0]])
    assert torch.equal(a.norm.normalize(obs)[0], a.norm.normalize(obs)[1])
    assert not torch.equal(b.norm.normalize(obs)[0], b.norm.normalize(obs)[1])
    action = reference.sample(obs, 8, torch.Generator().manual_seed(3))
    assert torch.equal(a.action_features(obs, action), b.action_features(obs, action))
    assert torch.equal(action, reference.sample(obs, 8, torch.Generator().manual_seed(3)))
    assert reference.norm.clip == norm.clip == 10


def test_unclipped_fqe_restore_and_exact_resume(fqe_inputs, tmp_path):
    root, _, _ = fqe_inputs
    uninterrupted = tmp_path / "uninterrupted"
    shutil.copytree(root, uninterrupted)
    options = {"action_features": "ppo_residual", "layer_norm": True, "observation_clip": "none"}
    fit_fqe(uninterrupted, 4, **options)
    fit_fqe(root, 2, **options)
    critic, norm, state = load_fqe(root / "fqe/best.pt", root)
    assert norm.clip == critic.norm.clip == float("inf")
    assert critic.reference.norm.clip == 10
    assert state["observation_clip"] == "none"
    x = torch.tensor([[25.0, 0, 0, 0]])
    action = critic.reference.sample(x, 2, torch.Generator().manual_seed(3))
    q = critic.min_q(x, action)
    reloaded, _, _ = load_fqe(root / "fqe/best.pt", root)
    assert torch.equal(q, reloaded.min_q(x, action))
    with pytest.raises(ValueError, match="observation clipping changed"):
        fit_fqe(root, 4, action_features="ppo_residual", layer_norm=True)
    fit_fqe(root, 4, **options)
    resumed = torch.load(root / "fqe/last.pt", weights_only=False)
    full = torch.load(uninterrupted / "fqe/last.pt", weights_only=False)
    for group in ("critic", "target"):
        assert all(torch.equal(value, full[group][key]) for key, value in resumed[group].items())
    assert torch.equal(resumed["source_rng"], full["source_rng"])
    assert torch.equal(resumed["batch_rng"], full["batch_rng"])
