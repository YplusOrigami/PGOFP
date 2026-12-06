"""Matched min/mean FQE experiment; historical trainer and artifacts remain unchanged."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..algorithms.best_of_kappa.learner import fqe_target
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual_run import save_json
from .kappa_mujoco_data import file_hash, load_dataset
from .kappa_mujoco_fqe import load_fqe, load_reference
from .kappa_residual_q import PPOResidualTwinQ, critic_condition

KIND = "rlharness.experimental.ensemble_fqe.v1"


def aggregate(q1, q2, rule):
    if rule == "min":
        return torch.minimum(q1, q2)
    if rule == "mean":
        return (q1 + q2) / 2
    raise ValueError("aggregation must be min or mean")


def ensemble_target(batch, actions, target, norm, gamma, rule):
    if rule == "min":
        # Preserve the historical computation exactly for the matched control.
        return fqe_target(batch, actions, target, critic_condition(target, norm, batch["next_obs"]), gamma)
    if rule != "mean":
        raise ValueError("aggregation must be min or mean")
    with torch.no_grad():
        q1, q2 = target(critic_condition(target, norm, batch["next_obs"]), actions)
        value = aggregate(q1, q2, rule).mean(1)
        return batch["reward"] + gamma * (1 - batch["terminated"]) * value


class EnsembleScorer(nn.Module):
    """Expose one consistently aggregated score to existing scalar-scorer consumers.

    The duplicated forward outputs adapt the legacy probe's minimum-of-two API.
    Raw head disagreement must be measured on ``base``, not these score outputs.
    """

    raw_observations = True

    def __init__(self, base, rule):
        super().__init__()
        if rule not in ("min", "mean"):
            raise ValueError("aggregation must be min or mean")
        self.base = base
        self.rule = rule

    def forward(self, obs, actions):
        score = self.min_q(obs, actions)
        return score, score

    def min_q(self, obs, actions):
        return aggregate(*self.base(obs, actions), self.rule)


def load_ensemble(path, data_root):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("kind") != KIND or state.get("aggregation") not in ("min", "mean"):
        raise ValueError("explicit experimental ensemble checkpoint required")
    base, norm, _ = load_fqe(path, data_root)
    return freeze(EnsembleScorer(base, state["aggregation"])).eval(), norm, state


def fit_ensemble(data_root, folder, rule, *, steps=50000, learning_rate=1e-4):
    """Same data, samples, loss, optimizer, checks and seeds as historical FQE.

    Only the reduction shared by the Bellman continuation and deployment scorer
    differs. Separate filenames prevent implicit loading with the legacy min rule.
    """
    if rule not in ("min", "mean"):
        raise ValueError("aggregation must be min or mean")
    data_root, folder = Path(data_root), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p = json.loads((data_root / "protocol.json").read_text())
    reference = load_reference(data_root, p)
    arrays, data, norm = load_dataset(data_root / "data.npz")
    torch.manual_seed(p["seed"] + 3000)
    critic = PPOResidualTwinQ(arrays["obs"].shape[-1], arrays["action"].shape[-1],
                              p["fqe_hidden"], reference, norm, layer_norm=True)
    target = freeze(copy.deepcopy(critic))
    opt = torch.optim.Adam(critic.parameters(), lr=learning_rate)
    g = torch.Generator().manual_seed(p["seed"] + 4000)
    source = torch.Generator().manual_seed(p["seed"] + 5000)
    tensors = {k: torch.as_tensor(arrays[k]) for k in ["obs", "action", "next_obs", "reward", "terminated"]}
    train = torch.as_tensor(data["splits"]["train"])
    validation = torch.as_tensor(np.random.default_rng(p["seed"] + 6000).choice(
        data["splits"]["validation"], min(2048, len(data["splits"]["validation"])), replace=False,
    ))
    inputs = {"dataset_sha256": data["dataset_sha256"],
              "reference_snapshot_sha256": file_hash(data_root / "reference.pt")}
    start = 0
    best = float("inf")
    history = []
    last_path = folder / "last_ensemble.pt"
    if last_path.exists():
        previous = torch.load(last_path, map_location="cpu", weights_only=False)
        if previous.get("kind") != KIND or previous["aggregation"] != rule:
            raise ValueError("ensemble resume aggregation changed")
        if previous["learning_rate"] != learning_rate or any(previous[k] != v for k, v in inputs.items()):
            raise ValueError("ensemble resume inputs or learning rate changed")
        critic.load_state_dict(previous["critic"])
        target.load_state_dict(previous["target"])
        opt.load_state_dict(previous["optimizer"])
        g.set_state(previous["batch_rng"])
        source.set_state(previous["source_rng"])
        start, best, history = previous["step"], previous["best_loss"], previous["history"]
    steps = max(steps, start)
    check = 5000 if p["scientific_acceptance"] else 100
    started = time.perf_counter()
    for step in range(start + 1, steps + 1):
        ids = train[torch.randint(len(train), (p["fqe_batch"],), generator=g)]
        b = {k: v[ids] for k, v in tensors.items()}
        actions = reference.sample(b["next_obs"], p["fqe_samples"], source)
        y = ensemble_target(b, actions, target, norm, p["gamma"], rule)
        q1, q2 = critic(critic_condition(critic, norm, b["obs"]), b["action"])
        loss = (q1 - y).square().mean() + (q2 - y).square().mean()
        assert_finite("ensemble FQE loss", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        ema_update(target, critic, p["target_tau"])
        if step % check == 0 or step == steps:
            with torch.no_grad():
                vb = {k: v[validation] for k, v in tensors.items()}
                vg = torch.Generator().manual_seed(p["seed"] + 7000)
                va = reference.sample(vb["next_obs"], p["fqe_samples"], vg)
                vy = ensemble_target(vb, va, critic, norm, p["gamma"], rule)
                v1, v2 = critic(critic_condition(critic, norm, vb["obs"]), vb["action"])
                error = float(((v1 - vy).square().mean() + (v2 - vy).square().mean()) / 2)
            row = {"step": step, "train_loss": float(loss.detach()),
                   "validation_bellman_mse": error, "q_mean": float(((v1 + v2) / 2).mean()),
                   "critic_disagreement": float((v1 - v2).abs().mean())}
            history.append(row)
            metadata = {
                "kind": KIND, "aggregation": rule, "critic": critic.state_dict(),
                "obs_dim": arrays["obs"].shape[-1], "action_dim": arrays["action"].shape[-1],
                "hidden": p["fqe_hidden"], "norm": norm.__dict__, **inputs,
                "step": step, "gamma": p["gamma"], "validation_bellman_mse": error,
                "selection": "offline online-critic Bellman residual under registered aggregation",
                "learning_rate": learning_rate, "action_features": "ppo_residual",
                "layer_norm": True, "observation_clip": "dataset",
            }
            if error < best:
                best = error
                torch.save(metadata, folder / "best_ensemble.pt")
            torch.save({**metadata, "target": target.state_dict(), "optimizer": opt.state_dict(),
                        "batch_rng": g.get_state(), "source_rng": source.get_state(),
                        "best_loss": best, "history": history}, last_path)
            save_json(folder / "progress.json", {"history": history, "start_step": start,
                      "elapsed_seconds": time.perf_counter() - started, "training_environment_steps": 0})
            print(f"{rule} FQE {step}/{steps}: Bellman={error:.4f}", flush=True)
    best_state = torch.load(folder / "best_ensemble.pt", map_location="cpu", weights_only=False)
    summary = {"steps": steps, "best_step": best_state["step"], "best_validation_bellman_mse": best,
               "aggregation": rule, "history": history, "training_environment_steps": 0}
    save_json(folder / "summary.json", summary)
    return summary
