"""Fixed-reference FQE and simulator-assisted validation; no actor-training rollouts."""

from __future__ import annotations

import copy
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from scipy.stats import t as student_t

from ..algorithms.best_of_kappa.learner import Reference, fqe_target
from ..networks.critics import TwinQ
from ..utils.normalization import NormSnapshot
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual_run import save_json
from .kappa_mujoco_data import file_hash, load_dataset, monte_carlo_probe, probe_indices
from .kappa_residual_q import PPOResidualTwinQ, critic_condition


def load_reference(root, protocol):
    root = Path(root)
    state = torch.load(root / "reference.pt", map_location="cpu", weights_only=False)
    if state.get("artifact_hash") != protocol["reference_hash"]:
        raise ValueError("reference artifact changed")
    manifest = root / "reference_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["snapshot_sha256"] != file_hash(
        root / "reference.pt"
    ):
        raise ValueError("reference snapshot modified")
    return Reference.load(state, state["obs_dim"], state["action_dim"], {}, "cpu")


def load_fqe(path, root):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["dataset_sha256"] != file_hash(Path(root) / "data.npz"):
        raise ValueError("FQE dataset changed")
    if state["reference_snapshot_sha256"] != file_hash(Path(root) / "reference.pt"):
        raise ValueError("FQE reference changed")
    if state.get("action_features", "raw") == "ppo_residual":
        protocol = json.loads((Path(root) / "protocol.json").read_text())
        critic = PPOResidualTwinQ(
            state["obs_dim"],
            state["action_dim"],
            state["hidden"],
            load_reference(root, protocol),
            NormSnapshot(**state["norm"]),
            layer_norm=state.get("layer_norm", False),
        )
    else:
        critic = TwinQ(
            state["obs_dim"], state["action_dim"], state["hidden"], layer_norm=state.get("layer_norm", False)
        )
    critic.load_state_dict(state["critic"])
    freeze(critic)
    critic.eval()
    return critic, NormSnapshot(**state["norm"]), state


def fit_fqe(
    root, total_steps=None, *, trial="fqe", learning_rate=None, action_features="raw", layer_norm=False,
    observation_clip="dataset",
):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    if learning_rate is not None:
        p["fqe_lr"] = learning_rate
    reference = load_reference(root, p)
    arrays, data, norm = load_dataset(root / "data.npz")
    if observation_clip not in ("dataset", "none"):
        raise ValueError("invalid FQE observation clipping mode")
    # Critic-only intervention: never alter PPO's own frozen normalization or D-train statistics.
    if observation_clip == "none":
        norm = replace(norm, clip=float("inf"))
    total_steps = total_steps or p["fqe_steps"]
    folder = root / trial
    folder.mkdir(exist_ok=True)
    torch.manual_seed(p["seed"] + 3000)
    obs_dim = arrays["obs"].shape[-1]
    action_dim = arrays["action"].shape[-1]
    if action_features not in ["raw", "ppo_residual"]:
        raise ValueError("invalid FQE action features")
    critic = (
        PPOResidualTwinQ(obs_dim, action_dim, p["fqe_hidden"], reference, norm, layer_norm=layer_norm)
        if action_features == "ppo_residual"
        else TwinQ(obs_dim, action_dim, p["fqe_hidden"], layer_norm=layer_norm)
    )
    target = freeze(copy.deepcopy(critic))
    opt = torch.optim.Adam(critic.parameters(), lr=p["fqe_lr"])
    g = torch.Generator().manual_seed(p["seed"] + 4000)
    source = torch.Generator().manual_seed(p["seed"] + 5000)
    tensors = {k: torch.as_tensor(arrays[k]) for k in ["obs", "action", "next_obs", "reward", "terminated"]}
    train = torch.as_tensor(data["splits"]["train"])
    validation = torch.as_tensor(
        np.random.default_rng(p["seed"] + 6000).choice(
            data["splits"]["validation"], min(2048, len(data["splits"]["validation"])), replace=False
        )
    )
    start_step = 0
    best = float("inf")
    history = []
    if (folder / "last.pt").exists():
        previous = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        if previous.get("learning_rate", p["fqe_lr"]) != p["fqe_lr"]:
            raise ValueError("FQE resume learning rate changed")
        if previous.get("action_features", "raw") != action_features:
            raise ValueError("FQE resume action coordinates changed")
        if previous.get("layer_norm", False) != layer_norm:
            raise ValueError("FQE resume normalization changed")
        if previous.get("observation_clip", "dataset") != observation_clip:
            raise ValueError("FQE resume observation clipping changed")
        if previous["dataset_sha256"] != data["dataset_sha256"] or previous[
            "reference_snapshot_sha256"
        ] != file_hash(root / "reference.pt"):
            raise ValueError("FQE resume inputs changed")
        critic.load_state_dict(previous["critic"])
        target.load_state_dict(previous["target"])
        opt.load_state_dict(previous["optimizer"])
        g.set_state(previous["batch_rng"])
        source.set_state(previous["source_rng"])
        start_step = previous["step"]
        best = previous["best_loss"]
        history = previous["history"]
    total_steps = max(total_steps, start_step)
    check = 100 if not p["scientific_acceptance"] else 5000
    started = time.perf_counter()
    for step in range(start_step + 1, total_steps + 1):
        ids = train[torch.randint(len(train), (p["fqe_batch"],), generator=g)]
        b = {k: v[ids] for k, v in tensors.items()}
        actions = reference.sample(b["next_obs"], p["fqe_samples"], source)
        y = fqe_target(b, actions, target, critic_condition(target, norm, b["next_obs"]), p["gamma"])
        q1, q2 = critic(critic_condition(critic, norm, b["obs"]), b["action"])
        loss = (q1 - y).square().mean() + (q2 - y).square().mean()
        assert_finite("phase2 FQE loss", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        ema_update(target, critic, p["target_tau"])
        if step % check == 0 or step == total_steps:
            # Same online critic on both sides: evaluate Bellman residual, not target-network lag.
            with torch.no_grad():
                vb = {k: v[validation] for k, v in tensors.items()}
                vg = torch.Generator().manual_seed(p["seed"] + 7000)
                va = reference.sample(vb["next_obs"], p["fqe_samples"], vg)
                vy = fqe_target(vb, va, critic, critic_condition(critic, norm, vb["next_obs"]), p["gamma"])
                v1, v2 = critic(critic_condition(critic, norm, vb["obs"]), vb["action"])
                error = float(((v1 - vy).square().mean() + (v2 - vy).square().mean()) / 2)
            row = {
                "step": step,
                "train_loss": float(loss.detach()),
                "validation_bellman_mse": error,
                "q_mean": float(((v1 + v2) / 2).mean()),
                "critic_disagreement": float((v1 - v2).abs().mean()),
            }
            history.append(row)
            metadata = {
                "critic": critic.state_dict(),
                "obs_dim": obs_dim,
                "action_dim": action_dim,
                "hidden": p["fqe_hidden"],
                "norm": norm.__dict__,
                "dataset_sha256": data["dataset_sha256"],
                "reference_snapshot_sha256": file_hash(root / "reference.pt"),
                "step": step,
                "gamma": p["gamma"],
                "validation_bellman_mse": error,
                "selection": "offline online-critic Bellman residual",
                "learning_rate": p["fqe_lr"],
                "action_features": action_features,
                "layer_norm": layer_norm,
                "observation_clip": observation_clip,
            }
            if error < best:
                best = error
                torch.save(metadata, folder / "best.pt")
            torch.save(
                {
                    **metadata,
                    "target": target.state_dict(),
                    "optimizer": opt.state_dict(),
                    "batch_rng": g.get_state(),
                    "source_rng": source.get_state(),
                    "best_loss": best,
                    "history": history,
                },
                folder / "last.pt",
            )
            save_json(
                folder / "progress.json",
                {
                    "history": history,
                    "elapsed_seconds": time.perf_counter() - started,
                    "start_step": start_step,
                    "training_environment_steps": 0,
                },
            )
            print(f"FQE {step}/{total_steps}: Bellman={error:.4f}, Q={row['q_mean']:.2f}", flush=True)
    best_state = torch.load(folder / "best.pt", weights_only=False)
    report = {
        "steps": total_steps,
        "best_step": best_state["step"],
        "best_validation_bellman_mse": best,
        "history": history,
        "training_environment_steps": 0,
        "seconds_this_session": time.perf_counter() - started,
        "observation_clip": observation_clip,
    }
    save_json(folder / "summary.json", report)
    return report


def get_probe(root):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    if (root / "mc_probe.npz").exists():
        with np.load(root / "mc_probe.npz", allow_pickle=False) as f:
            probe = {k: f[k].copy() for k in f.files}
        metadata = json.loads((root / "mc_probe.json").read_text())
        if metadata["reference_snapshot_sha256"] != file_hash(root / "reference.pt") or metadata[
            "dataset_sha256"
        ] != file_hash(root / "data.npz"):
            raise ValueError("MC validation inputs changed")
        return probe, metadata
    arrays, data, _ = load_dataset(root / "data.npz")
    reference = load_reference(root, p)
    indices = probe_indices(arrays, data["splits"]["validation"], p["probe_states"], p["seed"] + 8000)
    probe = monte_carlo_probe(
        p["env_id"],
        arrays,
        indices,
        reference,
        actions=p["probe_actions"],
        repeats=p["probe_repeats"],
        horizon=p["probe_horizon"],
        seed=p["seed"] + 9000,
        gamma=p["gamma"],
    )
    numeric = {k: probe[k] for k in ["obs", "actions", "returns", "indices"]}
    np.savez_compressed(root / "mc_probe.npz", **numeric)
    metadata = {k: v for k, v in probe.items() if k not in numeric}
    metadata.update(
        {
            "reference_snapshot_sha256": file_hash(root / "reference.pt"),
            "dataset_sha256": file_hash(root / "data.npz"),
            "split": "validation_only",
            "privileged_simulator_diagnostic": True,
        }
    )
    save_json(root / "mc_probe.json", metadata)
    return numeric, metadata


@torch.no_grad()
def score_fqe_probe(critic, norm, probe):
    obs = torch.as_tensor(probe["obs"], dtype=torch.float32)
    actions = torch.as_tensor(probe["actions"], dtype=torch.float32)
    q1, q2 = critic(critic_condition(critic, norm, obs), actions)
    scores = torch.minimum(q1, q2).numpy()
    mc = probe["returns"]
    n = mc.shape[-1]
    critical = float(student_t.ppf(0.975, n - 1))
    rows = []
    eligible = correct = total = 0
    for i in range(len(mc)):
        local_eligible = local_correct = 0
        for a in range(mc.shape[1]):
            for b in range(a):
                total += 1
                diff = mc[i, a] - mc[i, b]
                mean = float(diff.mean())
                se = float(diff.std(ddof=1) / np.sqrt(n))
                if abs(mean) > critical * se:
                    eligible += 1
                    local_eligible += 1
                    good = bool(np.sign(scores[i, a] - scores[i, b]) == np.sign(mean))
                    correct += good
                    local_correct += good
        means = mc[i].mean(-1)
        rho = (
            float(spearmanr(scores[i], means).statistic)
            if np.ptp(scores[i]) > 1e-8 and np.ptp(means) > 1e-8
            else None
        )
        rows.append(
            {
                "index": int(probe["indices"][i]),
                "reliable_pairs": local_eligible,
                "correct_pairs": local_correct,
                "spearman": rho,
                "selected_action_mc_regret": float(means.max() - means[scores[i].argmax()]),
                "score_span": float(np.ptp(scores[i])),
                "mc_value_span": float(np.ptp(means)),
                "critic_disagreement": float((q1[i] - q2[i]).abs().mean()),
            }
        )
    return {
        "states": len(rows),
        "rows": rows,
        "reliable_pairs": eligible,
        "all_pairs": total,
        "reliable_pair_coverage": eligible / total if total else 0.0,
        "reliable_pair_accuracy": correct / eligible if eligible else None,
        "value_rmse": float(np.sqrt(np.mean((scores - mc.mean(-1)) ** 2))),
        "predicted_q_mean": float(scores.mean()),
        "mc_q_mean": float(mc.mean()),
        "mc_method": "paired common-random-number rollouts; two-sided 95% Student-t intervals; near-ties excluded with coverage reported",
    }


def qualify_fqe(root, *, trial="fqe"):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    folder = root / trial
    critic, norm, state = load_fqe(folder / "best.pt", root)
    probe, metadata = get_probe(root)
    result = score_fqe_probe(critic, norm, probe)
    passed = (
        result["reliable_pair_accuracy"] is not None
        and result["reliable_pair_accuracy"] >= p["rank_accuracy_gate"]
        and result["reliable_pair_coverage"] >= p["reliable_pair_coverage_gate"]
    )
    result.update(
        {
            "passed": bool(passed),
            "scientific_acceptance": p["scientific_acceptance"],
            "critic_checkpoint_sha256": file_hash(folder / "best.pt"),
            "best_step": state["step"],
            "mc_environment_steps": metadata["steps"],
            "ranking_gate": p["rank_accuracy_gate"],
            "coverage_gate": p["reliable_pair_coverage_gate"],
        }
    )
    save_json(folder / f"gate_{json.loads((folder / 'summary.json').read_text())['steps']}.json", result)
    save_json(folder / "qualification.json", result)
    if passed and p["scientific_acceptance"]:
        torch.save({**state, "qualification": result}, folder / "qualified.pt")
    else:
        (folder / "qualified.pt").unlink(missing_ok=True)
    print(
        "FQE qualification:",
        passed,
        "ranking",
        result["reliable_pair_accuracy"],
        "coverage",
        result["reliable_pair_coverage"],
        flush=True,
    )
    return result
