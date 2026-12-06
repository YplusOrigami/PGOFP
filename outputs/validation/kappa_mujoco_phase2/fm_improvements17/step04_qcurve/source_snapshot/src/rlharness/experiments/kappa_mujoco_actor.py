"""Conditional FM and scalar-action Sobolev students for fixed MuJoCo datasets."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..algorithms.best_of_kappa import ConditionalFlow, best_of_kappa
from ..algorithms.best_of_kappa.coupling import ScalarGaussianQuantileBank
from ..utils.normalization import NormSnapshot
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual_run import save_json
from .kappa_ensemble_fqe import load_ensemble
from .kappa_mujoco_data import evaluate_policy, file_hash, load_dataset
from .kappa_mujoco_fqe import load_fqe, load_reference
from .kappa_reference_coordinates import sample_generator_raw, to_reference_coordinates
from .kappa_residual_q import critic_condition
from .kappa_student_loss import (
    grouped_transport_jacobian_loss,
    teacher_transport_jacobian,
    transport_density_weights,
)


def choose_scorer(root):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    if p.get("scorer_backend") == "ensemble":
        path = Path(p["scorer_checkpoint"])
        if file_hash(path) != p["scorer_checkpoint_sha256"]:
            raise ValueError("registered ensemble scorer changed")
        _, _, state = load_ensemble(path, p["scorer_data_root"])
        if (state["aggregation"] != p["scorer_aggregation"]
                or state["dataset_sha256"] != file_hash(root / "data.npz")
                or state["reference_snapshot_sha256"] != file_hash(root / "reference.pt")):
            raise ValueError("ensemble scorer aggregation or training inputs changed")
        qualification = state.get("qualification", {})
        if p["scientific_acceptance"] and (
            not qualification.get("passed")
            or qualification["reliable_pair_accuracy"] < p["rank_accuracy_gate"]
            or qualification["reliable_pair_coverage"] < p["reliable_pair_coverage_gate"]
        ):
            raise ValueError("ensemble FQE ranking qualification must pass")
        return path
    if p.get("scorer_backend", "legacy") != "legacy":
        raise ValueError("unknown actor scorer backend")
    if not p["scientific_acceptance"]:
        return root / "fqe/best.pt"
    candidates = []
    for path in root.glob("fqe*/qualification.json"):
        report = json.loads(path.read_text())
        if report["passed"] and (path.parent / "qualified.pt").exists():
            state = torch.load(path.parent / "qualified.pt", weights_only=False)
            candidates.append((state["validation_bellman_mse"], path.parent / "qualified.pt"))
    if not candidates:
        raise ValueError("FQE ranking qualification must pass before scientific actor training")
    path = min(candidates, key=lambda x: x[0])[1]
    selected = root / "selected_fqe.json"
    if selected.exists():
        saved = json.loads(selected.read_text())
        path = Path(saved["path"])
        if file_hash(path) != saved["sha256"]:
            raise ValueError("selected scorer changed")
    else:
        save_json(
            selected,
            {
                "path": str(path),
                "sha256": file_hash(path),
                "criterion": "minimum offline residual among ranking-qualified scorers",
            },
        )
    return path


def load_actor_scorer(root):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    path = choose_scorer(root)
    if p.get("scorer_backend") == "ensemble":
        return load_ensemble(path, p["scorer_data_root"])
    return load_fqe(path, root)


def load_generator(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    actor = ConditionalFlow(
        state["obs_dim"], 1, hidden=state["hidden"], method=state["method"], **state["recipe"]
    )
    actor.load_state_dict(state["actor"])
    actor.eval()
    return actor, NormSnapshot(**state["norm"]), state


def empirical_ks(a, b):
    a = np.sort(np.asarray(a).reshape(-1))
    b = np.sort(np.asarray(b).reshape(-1))
    grid = np.concatenate([a, b])
    return float(
        np.max(
            np.abs(
                np.searchsorted(a, grid, side="right") / len(a)
                - np.searchsorted(b, grid, side="right") / len(b)
            )
        )
    )


@torch.no_grad()
def distribution_validation(actor, root, *, samples=512, states=8, split="validation"):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    arrays, data, norm = load_dataset(root / "data.npz")
    reference = load_reference(root, p)
    critic, _, _ = load_actor_scorer(root)
    rng = np.random.default_rng(p["seed"] + 12000)
    indices = rng.choice(data["splits"][split], min(states, len(data["splits"][split])), replace=False)
    rows = []
    for i, index in enumerate(indices):
        raw = torch.as_tensor(arrays["obs"][index : index + 1]).expand(samples, -1)
        g = torch.Generator().manual_seed(p["seed"] + 13000 + i)
        pool = reference.sample(raw, 8, g)
        scores = critic.min_q(critic_condition(critic, norm, raw), pool)
        labels, _ = best_of_kappa(pool, scores, p["evaluation_kappas"], g)
        noise = torch.randn(samples, 1, generator=torch.Generator().manual_seed(p["seed"] + 14000 + i))
        for j, k in enumerate(p["evaluation_kappas"]):
            generated = sample_generator_raw(
                actor, norm, raw, k, noise=noise,
                reference=reference if p.get("actor_coordinates") == "ppo_residual" else None,
            )
            target = labels[:, j]
            ga = generated[:, 0].numpy()
            ta = target[:, 0].numpy()
            gq = critic.min_q(critic_condition(critic, norm, raw), generated).numpy()
            tq = critic.min_q(critic_condition(critic, norm, raw), target).numpy()
            score_error = empirical_ks(gq, tq)
            action_error = empirical_ks(ga, ta)
            rows.append(
                {
                    "index": int(index),
                    "kappa": k,
                    "score_ks": score_error,
                    "action_ks": action_error,
                    "action_w1": float(np.abs(np.sort(ga) - np.sort(ta)).mean()),
                    "worst_error": max(score_error, action_error),
                }
            )
    return {
        "rows": rows,
        "worst_error": max(r["worst_error"] for r in rows),
        "passed": all(r["worst_error"] < 0.05 for r in rows),
        "samples_per_case": samples,
        "split": split,
        "analytic_truth_used": False,
        "target": "independent exact integer Best-of-kappa from frozen PPO and scorer",
    }


@torch.no_grad()
def prepare_label_bank(root):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    scorer = choose_scorer(root)
    path = root / "label_bank.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=False)
        if (state["scorer_sha256"] != file_hash(scorer)
                or state.get("actor_coordinates", "action") != p.get("actor_coordinates", "action")
                or state["dataset_sha256"] != file_hash(root / "data.npz")
                or state["reference_sha256"] != file_hash(root / "reference.pt")):
            raise ValueError("cached label inputs or coordinates changed")
        return state
    arrays, data, norm = load_dataset(root / "data.npz")
    reference = load_reference(root, p)
    critic, _, _ = load_actor_scorer(root)
    rng = np.random.default_rng(p["seed"] + 15000)
    indices = rng.choice(
        data["splits"]["train"], min(p["fm_state_bank"], len(data["splits"]["train"])), replace=False
    )
    obs = torch.as_tensor(arrays["obs"][indices])
    g = torch.Generator().manual_seed(p["seed"] + 16000)
    targets = []
    for i, raw in enumerate(obs):
        chunks = []
        for offset in range(0, p["label_bank"], 2048):
            batch = raw[None].expand(min(2048, p["label_bank"] - offset), -1)
            pool = reference.sample(batch, 8, g)
            score = critic.min_q(critic_condition(critic, norm, batch), pool)
            selected, _ = best_of_kappa(pool, score, p["train_kappas"], g)
            if p.get("actor_coordinates") == "ppo_residual":
                selected = to_reference_coordinates(reference, batch, selected)
            chunks.append(selected[..., 0])
        targets.append(torch.cat(chunks).T)
        if (i + 1) % 64 == 0:
            print("FM label states", i + 1, "/", len(obs), flush=True)
    bank = ScalarGaussianQuantileBank(torch.cat(targets))
    result = {
        "targets": bank.targets,
        "obs_raw": obs,
        "indices": indices,
        "scorer_sha256": file_hash(scorer),
        "dataset_sha256": data["dataset_sha256"],
        "reference_sha256": file_hash(root / "reference.pt"),
        "train_kappas": p["train_kappas"],
        "norm": norm.__dict__,
        "actor_coordinates": p.get("actor_coordinates", "action"),
    }
    torch.save(result, path)
    return result


def train_fm(root, *, method="flow_matching"):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    bank_state = prepare_label_bank(root)
    folder = root / ("fm" if method == "flow_matching" else "jvp")
    folder.mkdir(exist_ok=True)
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    torch.manual_seed(p["seed"] + 17000)
    norm = NormSnapshot(**bank_state["norm"])
    recipe = {
        "kappa_max": 8.0,
        "ode_steps": 8 if not p["scientific_acceptance"] else 32,
        "fm_time_sampling": "endpoint_mixture",
    }
    actor = ConditionalFlow(
        bank_state["obs_raw"].shape[-1], 1, hidden=p["actor_hidden"], method=method, **recipe
    )
    ema = freeze(copy.deepcopy(actor))
    opt = torch.optim.Adam(actor.parameters(), lr=0.0003)
    bank = ScalarGaussianQuantileBank(bank_state["targets"])
    obs = norm.normalize(bank_state["obs_raw"])
    levels = torch.tensor(p["train_kappas"], dtype=torch.float32)
    g = torch.Generator().manual_seed(p["seed"] + 18000)
    best = float("inf")
    history = []
    start_step = 0
    if (folder / "last.pt").exists():
        previous = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        if (previous["label_bank_sha256"] != file_hash(root / "label_bank.pt")
                or previous["method"] != method
                or previous.get("actor_coordinates", "action") != p.get("actor_coordinates", "action")):
            raise ValueError("FM resume labels, objective or coordinates changed")
        actor.load_state_dict(previous["actor"])
        ema.load_state_dict(previous["ema"])
        opt.load_state_dict(previous["optimizer"])
        g.set_state(previous["rng"])
        start_step, best, history = previous["step"], previous["best_score"], previous["history"]
    started = time.perf_counter()
    per_state = 4 if not p["scientific_acceptance"] else 16
    state_batch = 4 if not p["scientific_acceptance"] else 32
    for step in range(start_step + 1, p["fm_steps"] + 1):
        si = torch.randint(len(obs), (state_batch,), generator=g).repeat_interleave(len(levels) * per_state)
        ki = torch.arange(len(levels)).repeat_interleave(per_state).repeat(state_batch)
        noise = torch.randn(len(si), 1, generator=g)
        target = bank.couple(noise, si * len(levels) + ki)
        if p.get("actor_coordinates") == "ppo_residual":
            target = torch.where((levels[ki] == 1)[:, None], noise.tanh(), target)
        loss, _ = actor.loss(obs[si], levels[ki], target, g, noise=noise)
        assert_finite("MuJoCo FM", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        ema_update(ema, actor, 0.001)
        if step % (100 if not p["scientific_acceptance"] else 5000) == 0 or step == p["fm_steps"]:
            row = {"step": step, "loss": float(loss.detach())}
            for label, model in [("raw", actor), ("ema", ema)]:
                v = distribution_validation(
                    model,
                    root,
                    samples=128 if not p["scientific_acceptance"] else 1024,
                    states=2 if not p["scientific_acceptance"] else 8,
                )
                row[label] = v["worst_error"]
                if v["worst_error"] < best:
                    best = v["worst_error"]
                    torch.save(
                        {
                            "actor": model.state_dict(),
                            "recipe": recipe,
                            "method": method,
                            "hidden": p["actor_hidden"],
                            "obs_dim": obs.shape[-1],
                            "norm": norm.__dict__,
                            "validation": v,
                            "step": step,
                            "variant": label,
                            "scorer_sha256": bank_state["scorer_sha256"],
                            "smoke_only": not p["scientific_acceptance"],
                            "actor_coordinates": p.get("actor_coordinates", "action"),
                        },
                        folder / "best.pt",
                    )
            history.append(row)
            torch.save({"actor": actor.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                        "rng": g.get_state(), "step": step, "best_score": best, "history": history,
                        "method": method, "actor_coordinates": p.get("actor_coordinates", "action"),
                        "label_bank_sha256": file_hash(root / "label_bank.pt")}, folder / "last.pt")
            save_json(folder / "progress.json", {"history": history})
            print(method, step, "validation", row["raw"], row["ema"], flush=True)
    result = {
        "steps": p["fm_steps"],
        "best_validation_worst": best,
        "history": history,
        "seconds": time.perf_counter() - started,
        "training_environment_steps": 0,
        "scientific_qualified": False,
        "smoke_only": not p["scientific_acceptance"],
    }
    save_json(folder / "summary.json", result)
    return result


def prepare_transport_cache(root):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    if p["scientific_acceptance"]:
        qualification = root / "fm/qualification.json"
        if (not qualification.exists() or not json.loads(qualification.read_text())["passed"]
                or json.loads(qualification.read_text()).get("teacher_sha256") != file_hash(root / "fm/best.pt")):
            raise ValueError("FM teacher must qualify before scientific student cache")
    teacher, norm, state = load_generator(root / "fm/best.pt")
    if state.get("actor_coordinates", "action") != p.get("actor_coordinates", "action"):
        raise ValueError("transport teacher coordinates changed")
    freeze(teacher)
    bank_state = prepare_label_bank(root)
    obs = norm.normalize(bank_state["obs_raw"])
    cache_path = root / "transport_cache.pt"
    if cache_path.exists():
        cache = torch.load(cache_path, weights_only=False)
        if (cache["teacher_sha256"] != file_hash(root / "fm/best.pt")
                or cache.get("actor_coordinates", "action") != p.get("actor_coordinates", "action")
                or cache.get("label_bank_sha256", file_hash(root / "label_bank.pt")) != file_hash(root / "label_bank.pt")):
            raise ValueError("student cache teacher changed")
        noises = cache["noises"]
        targets = cache["targets"]
        jac = cache["jacobian"]
    else:
        noises = torch.randn(
            p["student_noise_cache"], 1, generator=torch.Generator().manual_seed(p["seed"] + 19000)
        )
        targets = []
        jac = []
        for i, state in enumerate(obs):
            ys = []
            js = []
            for k in p["train_kappas"]:
                parts = [
                    teacher_transport_jacobian(
                        teacher, state[None].expand(len(noises[j : j + 128]), -1), k, noises[j : j + 128]
                    )
                    for j in range(0, len(noises), 128)
                ]
                ys.append(torch.cat([x[0] for x in parts]))
                js.append(torch.cat([x[1] for x in parts]))
            targets.append(torch.stack(ys))
            jac.append(torch.stack(js))
            if (i + 1) % 64 == 0:
                print("Student transport states", i + 1, "/", len(obs), flush=True)
        targets = torch.stack(targets)
        jac = torch.stack(jac)
        assert_finite("teacher derivative cache", jac)
        torch.save(
            {
                "targets": targets,
                "jacobian": jac,
                "noises": noises,
                "teacher_sha256": file_hash(root / "fm/best.pt"),
                "actor_coordinates": p.get("actor_coordinates", "action"),
                "label_bank_sha256": file_hash(root / "label_bank.pt"),
            },
            cache_path,
        )
    return {"targets": targets, "jacobian": jac, "noises": noises}


def train_student(
    root, *, sobolev=True, out_name=None, initial_checkpoint=None, steps=None, learning_rate=None
):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    folder = root / (out_name or ("student_sobolev" if sobolev else "student_endpoint"))
    if steps is not None:
        p["student_steps"] = steps
    if p["scientific_acceptance"]:
        q = root / "fm/qualification.json"
        if (
            not q.exists()
            or not json.loads(q.read_text())["passed"]
            or json.loads(q.read_text()).get("teacher_sha256") != file_hash(root / "fm/best.pt")
        ):
            raise ValueError("FM teacher must qualify before scientific student training")
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    teacher, norm, tstate = load_generator(root / "fm/best.pt")
    if tstate.get("actor_coordinates", "action") != p.get("actor_coordinates", "action"):
        raise ValueError("student teacher coordinates changed")
    freeze(teacher)
    bank_state = prepare_label_bank(root)
    obs = norm.normalize(bank_state["obs_raw"])
    levels = torch.tensor(p["train_kappas"], dtype=torch.float32)
    cache = prepare_transport_cache(root)
    noises, targets, jac = cache["noises"], cache["targets"], cache["jacobian"]
    weights = transport_density_weights(targets, window=max(1, min(32, len(noises) // 4)))
    torch.manual_seed(p["seed"] + 20000)
    recipe = {"kappa_max": 8.0, "kappa_features": "log_scale"}
    actor = ConditionalFlow(obs.shape[-1], 1, hidden=p["actor_hidden"], method="meanflow", **recipe)
    if initial_checkpoint:
        actor.load_state_dict(torch.load(initial_checkpoint, weights_only=False)["actor"])
    ema = freeze(copy.deepcopy(actor))
    opt = torch.optim.Adam(actor.parameters(), lr=learning_rate or 0.0003)
    g = torch.Generator().manual_seed(p["seed"] + 21000)
    best = float("inf")
    history = []
    warmup = 0 if initial_checkpoint else (50 if not p["scientific_acceptance"] else 5000)
    start_step = 0
    if (folder / "last.pt").exists():
        previous = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        if (previous["teacher_sha256"] != file_hash(root / "fm/best.pt")
                or previous["cache_sha256"] != file_hash(root / "transport_cache.pt")
                or previous["learning_rate"] != (learning_rate or 0.0003)
                or previous["sobolev"] != sobolev or previous["warmup"] != warmup):
            raise ValueError("student resume teacher, cache or training recipe changed")
        actor.load_state_dict(previous["actor"])
        ema.load_state_dict(previous["ema"])
        opt.load_state_dict(previous["optimizer"])
        g.set_state(previous["rng"])
        start_step, best, history = previous["step"], previous["best_score"], previous["history"]
    state_batch = 4 if not p["scientific_acceptance"] else 32
    per_state = 4 if not p["scientific_acceptance"] else 16
    for step in range(start_step + 1, warmup + p["student_steps"] + 1):
        si = torch.randint(len(obs), (state_batch,), generator=g).repeat_interleave(len(levels) * per_state)
        ki = torch.arange(len(levels)).repeat_interleave(per_state).repeat(state_batch)
        if step <= warmup:
            ki = torch.zeros_like(ki)
        ix = torch.randint(len(noises), (len(si),), generator=g)
        x = obs[si].detach().requires_grad_(True)
        k = levels[ki].detach().requires_grad_(True)
        z = noises[ix].detach().requires_grad_(True)
        prediction = actor.net.one_step(z, actor.condition(x, k))
        w = weights[si, ki, ix]
        endpoint = (w * (prediction - targets[si, ki, ix]).square()).mean()
        derivative = endpoint.new_zeros(())
        if sobolev and step > warmup:
            gz, gs, gk = torch.autograd.grad(prediction.sum(), (z, x, k), create_graph=True)
            j = torch.cat([gz, gs, gk[:, None] * k[:, None]], -1)
            derivative = grouped_transport_jacobian_loss(j, jac[si, ki, ix], w, obs.shape[-1])
        coefficient = 0.05 * min(1.0, max(0, step - warmup) / 2000) if p["scientific_acceptance"] else 0.05
        loss = endpoint + coefficient * derivative
        assert_finite("MuJoCo student", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        ema_update(ema, actor, 0.001)
        if (
            step % (100 if not p["scientific_acceptance"] else 5000) == 0
            or step == warmup + p["student_steps"]
        ):
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "derivative_loss": float(derivative.detach()),
            }
            candidates = [("raw", actor), ("ema", ema)] if p["scientific_acceptance"] else [("raw", actor)]
            for label, model in candidates:
                v = distribution_validation(
                    model,
                    root,
                    samples=128 if not p["scientific_acceptance"] else 1024,
                    states=2 if not p["scientific_acceptance"] else 8,
                )
                row[label] = v["worst_error"]
                if v["worst_error"] >= best:
                    continue
                best = v["worst_error"]
                torch.save(
                    {
                        "actor": model.state_dict(),
                        "recipe": recipe,
                        "method": "meanflow",
                        "hidden": p["actor_hidden"],
                        "obs_dim": obs.shape[-1],
                        "norm": norm.__dict__,
                        "validation": v,
                        "teacher_sha256": file_hash(root / "fm/best.pt"),
                        "step": step,
                        "variant": label,
                        "sobolev": sobolev,
                        "smoke_only": not p["scientific_acceptance"],
                        "actor_coordinates": p.get("actor_coordinates", "action"),
                    },
                    folder / "best.pt",
                )
            history.append(row)
            torch.save({"actor": actor.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                        "rng": g.get_state(), "step": step, "best_score": best, "history": history,
                        "teacher_sha256": file_hash(root / "fm/best.pt"),
                        "cache_sha256": file_hash(root / "transport_cache.pt"),
                        "learning_rate": learning_rate or 0.0003, "sobolev": sobolev,
                        "warmup": warmup}, folder / "last.pt")
            save_json(folder / "progress.json", {"history": history})
            print("student", sobolev, step, "validation", row["raw"], flush=True)
    result = {
        "steps": p["student_steps"],
        "warmup_steps": warmup,
        "best_validation_worst": best,
        "history": history,
        "training_environment_steps": 0,
        "smoke_only": not p["scientific_acceptance"],
        "scientific_qualified": False,
    }
    save_json(folder / "summary.json", result)
    return result


def evaluate_generator(root, path, *, kappa=4, episodes=20, seed_base=1800000, cap=None):
    root = Path(root)
    p = json.loads((root / "protocol.json").read_text())
    actor, norm, state = load_generator(path)
    if state.get("actor_coordinates", "action") != p.get("actor_coordinates", "action"):
        raise ValueError("generator checkpoint coordinates differ from protocol")
    reference = load_reference(root, p) if p.get("actor_coordinates") == "ppo_residual" else None
    return evaluate_policy(
        p["env_id"],
        lambda obs, g: sample_generator_raw(actor, norm, obs, kappa, g, reference=reference),
        episodes=episodes,
        seed_base=seed_base,
        gamma=p["gamma"],
        cap=cap,
    )
