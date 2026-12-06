"""Contextual analytic training and per-state, held-out-state/strength evaluation."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import time

import torch

from ..algorithms.best_of_kappa import ConditionalFlow, best_of_kappa
from ..algorithms.best_of_kappa.coupling import scalar_conditional_ot, ScalarGaussianQuantileBank
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual import (
    TRAIN_STATES,
    VALID_STATES,
    TEST_STATES,
    TRAIN_KAPPAS,
    TEST_KAPPAS,
    reference_sample,
    score_torch,
    metrics,
)


def evaluate_context(actor, states, kappas, samples, seed, ignore_state=False, variant="half_uniform"):
    rows = []
    for i, s in enumerate(states):
        for k in kappas:
            g = torch.Generator().manual_seed(seed + i * 1000)
            generated = []
            for start in range(0, samples, 512):
                n = min(512, samples - start)
                obs = torch.full((n, 1), 0.0 if ignore_state else float(s))
                generated.append(actor.sample(obs, k, g))
            m = metrics(2 * torch.cat(generated).numpy(), s, k, variant)
            error = max(m["score_ks"], m["action_ks"], m["mode_mass_error"])
            rows.append(
                {
                    "state": s,
                    "kappa": k,
                    "seen_state": s in TRAIN_STATES,
                    "seen_kappa": k in TRAIN_KAPPAS,
                    "worst_error": error,
                    "passed": error < 0.05,
                    **m,
                }
            )
    worst = max(rows, key=lambda x: x["worst_error"])
    groups = {}
    for ss in [True, False]:
        for kk in [True, False]:
            subset = [r for r in rows if r["seen_state"] == ss and r["seen_kappa"] == kk]
            if subset:
                groups[f"{'seen' if ss else 'unseen'}_state__{'seen' if kk else 'unseen'}_kappa"] = {
                    "cases": len(subset),
                    "passed": sum(r["passed"] for r in subset),
                    "worst_error": max(r["worst_error"] for r in subset),
                }
    return {
        "rows": rows,
        "cases": len(rows),
        "passed_cases": sum(r["passed"] for r in rows),
        "worst_error": worst["worst_error"],
        "worst_state": worst["state"],
        "worst_kappa": worst["kappa"],
        "fit_passed": all(r["passed"] for r in rows),
        "groups": groups,
        "samples_per_case": samples,
        "seed": seed,
        "ignore_state": ignore_state,
        "variant": variant,
    }


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2))


def train_teacher(
    out,
    *,
    steps=20000,
    seed=11,
    hidden=128,
    check_every=5000,
    samples=4096,
    labels_per_state=256,
    lr=0.001,
    initial_checkpoint=None,
    pairing="minibatch_ot",
    bank_per_case=65536,
):
    if min(steps, hidden, check_every, samples, labels_per_state) < 1 or lr <= 0:
        raise ValueError("training sizes and learning rate must be positive")
    if pairing not in ("minibatch_ot", "quantile_bank") or bank_per_case < 2:
        raise ValueError("invalid scalar pairing / bank size")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    recipe = {"fm_time_sampling": "endpoint_mixture", "ode_steps": 32}
    actor = ConditionalFlow(1, 1, hidden=(hidden,) * 3, method="flow_matching", **recipe)
    if initial_checkpoint:
        warm = torch.load(initial_checkpoint, map_location="cpu", weights_only=False)
        if warm["method"] != "flow_matching":
            raise ValueError("warm start requires FM")
        actor.load_state_dict(warm["actor"])
    ema = freeze(copy.deepcopy(actor))
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    labels_rng = torch.Generator().manual_seed(seed + 3000)
    noise_rng = torch.Generator().manual_seed(seed)
    states_rng = torch.Generator().manual_seed(seed + 7000)
    state_order = torch.randperm(len(TRAIN_STATES), generator=states_rng)
    levels = torch.tensor(TRAIN_KAPPAS).repeat(labels_per_state)
    bank = None
    if pairing == "quantile_bank":
        chunks = []
        for s in TRAIN_STATES:
            labels = []
            for offset in range(0, bank_per_case, 4096):
                raw = torch.full((min(4096, bank_per_case - offset), 1), s)
                pool = reference_sample(raw, 16, labels_rng)
                target, _ = best_of_kappa(pool, score_torch(2 * pool, raw), TRAIN_KAPPAS, labels_rng)
                labels.append(target[..., 0])
            chunks.append(torch.cat(labels).T)
        bank = ScalarGaussianQuantileBank(torch.cat(chunks))
        torch.save(
            {
                "targets": bank.targets,
                "states": TRAIN_STATES,
                "kappas": TRAIN_KAPPAS,
                "seed": seed + 3000,
                "source": "reference_policy_and_exact_integer_prefix_labels",
            },
            out / "bank.pt",
        )
        print("context quantile bank", tuple(bank.targets.shape), flush=True)
    best = float("inf")
    history = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        index = (step - 1) % len(TRAIN_STATES)
        if index == 0:
            state_order = torch.randperm(len(TRAIN_STATES), generator=states_rng)
        state = TRAIN_STATES[int(state_order[index])]
        raw = torch.full((labels_per_state, 1), float(state))
        obs = raw.repeat_interleave(len(TRAIN_KAPPAS), dim=0)
        noise = torch.randn((len(obs), 1), generator=noise_rng)
        if bank is None:
            pool = reference_sample(raw, 16, labels_rng)
            target, _ = best_of_kappa(pool, score_torch(2 * pool, raw), TRAIN_KAPPAS, labels_rng)
            target = scalar_conditional_ot(noise, target.reshape(-1, 1), obs, levels)
        else:
            groups = int(state_order[index]) * len(TRAIN_KAPPAS) + torch.arange(len(TRAIN_KAPPAS)).repeat(
                labels_per_state
            )
            target = bank.couple(noise, groups)
        loss, diagnostics = actor.loss(obs, levels, target, noise_rng, noise=noise)
        assert_finite("contextual FM loss", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10, error_if_nonfinite=True)
        for group in opt.param_groups:
            group["lr"] = lr * (0.1 + 0.9 * (1 - (step - 1) / steps))
        opt.step()
        ema_update(ema, actor, 0.001)
        if step % check_every == 0 or step == steps:
            row = {"step": step, "loss": float(loss.detach()), **diagnostics}
            for variant, model in [("raw", actor), ("ema", ema)]:
                v = evaluate_context(model, VALID_STATES, TEST_KAPPAS, samples, seed + 100000)
                row[variant] = v["worst_error"]
                if v["worst_error"] < best:
                    best = v["worst_error"]
                    torch.save(
                        {
                            "actor": model.state_dict(),
                            "hidden": [hidden] * 3,
                            "recipe": recipe,
                            "method": "flow_matching",
                            "benchmark": "contextual_half_uniform_v2",
                            "step": step,
                            "variant": variant,
                            "validation": v,
                            "train_states": TRAIN_STATES,
                            "train_kappas": TRAIN_KAPPAS,
                            "seed": seed,
                            "pairing": pairing,
                        },
                        out / "best.pt",
                    )
            history.append(row)
            print(f"context teacher {step}/{steps}: validation={row['raw']:.4f}/{row['ema']:.4f}", flush=True)
            save_json(out / "progress.json", {"history": history, "elapsed": time.perf_counter() - start})
    selected = torch.load(out / "best.pt", weights_only=False)
    actor.load_state_dict(selected["actor"])
    tests = evaluate_context(actor, TRAIN_STATES + TEST_STATES, TEST_KAPPAS, samples, seed + 200000)
    negative = evaluate_context(actor, TEST_STATES, TEST_KAPPAS, samples, seed + 200000, ignore_state=True)
    result = {
        "benchmark": "contextual_half_uniform_v2",
        "method": "flow_matching",
        "seed": seed,
        "steps": steps,
        "labels_per_state": labels_per_state,
        "learning_rate": lr,
        "pairing": pairing,
        "bank_per_case": bank_per_case if bank is not None else None,
        "reference_candidates": (
            len(TRAIN_STATES) * bank_per_case * 16 if bank is not None else steps * labels_per_state * 16
        ),
        "training_pairs": steps * labels_per_state * len(TRAIN_KAPPAS),
        "initial_checkpoint": str(initial_checkpoint) if initial_checkpoint else None,
        "best_step": selected["step"],
        "best_variant": selected["variant"],
        "validation": selected["validation"],
        "test": tests,
        "ignore_state_control": negative,
        "fit_passed": selected["validation"]["fit_passed"] and tests["fit_passed"],
        "history": history,
        "seconds": time.perf_counter() - start,
    }
    save_json(out / "summary.json", result)
    print(
        "context teacher test",
        tests["worst_error"],
        "passed",
        tests["passed_cases"],
        "/",
        tests["cases"],
        flush=True,
    )
    return result


def qualify_context_teacher(folder, *, samples=4096):
    folder = Path(folder)
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)
    if state["benchmark"] != "contextual_half_uniform_v2":
        raise ValueError("requires the continuous-support contextual benchmark")
    actor = ConditionalFlow(1, 1, hidden=state["hidden"], method="flow_matching", **state["recipe"])
    actor.load_state_dict(state["actor"])
    grid = []
    for steps in [32, 64, 128]:
        actor.ode_steps = steps
        v = evaluate_context(actor, VALID_STATES, TEST_KAPPAS, samples, state["seed"] + 100000)
        grid.append({"ode_steps": steps, "validation": v})
        print("context solver", steps, v["worst_error"], flush=True)
    minimum = min(x["validation"]["worst_error"] for x in grid)
    chosen = min(
        (x for x in grid if x["validation"]["worst_error"] <= minimum + 0.001), key=lambda x: x["ode_steps"]
    )
    actor.ode_steps = chosen["ode_steps"]
    test = evaluate_context(actor, TRAIN_STATES + TEST_STATES, TEST_KAPPAS, samples, state["seed"] + 200000)
    q = {
        "benchmark": state["benchmark"],
        "samples_per_case": samples,
        "validation_grid": grid,
        "selected_ode_steps": chosen["ode_steps"],
        "validation": chosen["validation"],
        "test": test,
        "fit_passed": chosen["validation"]["fit_passed"] and test["fit_passed"],
        "threshold": 0.05,
        "source_sha256": hashlib.sha256((folder / "best.pt").read_bytes()).hexdigest(),
    }
    save_json(folder / "qualification.json", q)
    if q["fit_passed"]:
        torch.save(
            {**state, "recipe": {**state["recipe"], "ode_steps": chosen["ode_steps"]}, "qualification": q},
            folder / "qualified_teacher.pt",
        )
    else:
        (folder / "qualified_teacher.pt").unlink(missing_ok=True)
    print("context qualification", q["fit_passed"], test["worst_error"], test["passed_cases"], flush=True)
    return q


def train_context_student(
    teacher_path,
    out,
    *,
    seed=17,
    steps=20000,
    cache_per_case=2048,
    per_case=16,
    samples=16384,
    check_every=5000,
    lr=0.001,
    initial_checkpoint=None,
    require_final_audit=False,
    kappa_features="log",
    transport_loss="mse",
):
    total_start = time.perf_counter()
    teacher_state = torch.load(teacher_path, map_location="cpu", weights_only=False)
    q = teacher_state.get("qualification", {})
    if teacher_state.get("benchmark") != "contextual_half_uniform_v2" or not q.get("fit_passed"):
        raise ValueError("contextual FM teacher must pass its own per-state qualification")
    if (
        q.get("samples_per_case", 0) < 4096
        or q.get("threshold", 1) > 0.05
        or not q.get("validation", {}).get("fit_passed")
        or not q.get("test", {}).get("fit_passed")
    ):
        raise ValueError("insufficient contextual teacher qualification")
    if require_final_audit:
        audit = q.get("final_audit", {})
        if (
            not audit.get("fit_passed")
            or audit.get("samples_per_case", 0) < 16384
            or audit.get("checkpoint_sha256") != q.get("source_sha256")
        ):
            raise ValueError("contextual teacher must pass independent final audit")
    if min(steps, cache_per_case, per_case, samples, check_every) < 1 or lr <= 0:
        raise ValueError("training sizes and learning rate must be positive")
    if transport_loss not in ("mse", "density_scaled", "density_sobolev"):
        raise ValueError("invalid transport loss")
    teacher = ConditionalFlow(
        1, 1, hidden=teacher_state["hidden"], method="flow_matching", **teacher_state["recipe"]
    )
    teacher.load_state_dict(teacher_state["actor"])
    freeze(teacher)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    recipe = {"kappa_features": kappa_features}
    student = ConditionalFlow(1, 1, hidden=teacher_state["hidden"], method="meanflow", **recipe)
    if initial_checkpoint:
        from .kappa_student_loss import load_transport_warm_start

        load_transport_warm_start(student, torch.load(initial_checkpoint, weights_only=False))
    ema = freeze(copy.deepcopy(student))
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    cache_rng = torch.Generator().manual_seed(seed + 9000)
    noises = torch.randn(cache_per_case, 1, generator=cache_rng)
    cache = []
    jacobian_cache = []
    for s in TRAIN_STATES:
        by_k = []
        by_jacobian = []
        for k in TRAIN_KAPPAS:
            if transport_loss == "density_sobolev":
                from .kappa_student_loss import teacher_transport_jacobian

                parts = [
                    teacher_transport_jacobian(
                        teacher, torch.full((len(noises[i : i + 128]), 1), s), k, noises[i : i + 128]
                    )
                    for i in range(0, cache_per_case, 128)
                ]
                by_k.append(torch.cat([p[0] for p in parts]))
                by_jacobian.append(torch.cat([p[1] for p in parts]))
            else:
                a = torch.cat(
                    [
                        teacher.sample(
                            torch.full((len(noises[i : i + 512]), 1), s), k, noise=noises[i : i + 512]
                        )
                        for i in range(0, cache_per_case, 512)
                    ]
                )
                by_k.append(torch.atanh(a.clamp(-0.999, 0.999)))
        cache.append(torch.stack(by_k))
        if by_jacobian:
            jacobian_cache.append(torch.stack(by_jacobian))
    cache = torch.stack(cache).detach()
    assert_finite("contextual teacher cache", cache)
    weights = None
    if transport_loss in ("density_scaled", "density_sobolev"):
        from .kappa_student_loss import transport_density_weights

        weights = transport_density_weights(cache)
    derivatives = torch.stack(jacobian_cache) if jacobian_cache else None
    if derivatives is not None:
        assert_finite("teacher transport Jacobian", derivatives)
    si = torch.arange(len(TRAIN_STATES)).repeat_interleave(len(TRAIN_KAPPAS) * per_case)
    ki = torch.arange(len(TRAIN_KAPPAS)).repeat_interleave(per_case).repeat(len(TRAIN_STATES))
    obs = torch.tensor(TRAIN_STATES)[si, None]
    strengths = torch.tensor(TRAIN_KAPPAS)[ki]
    rng = torch.Generator().manual_seed(seed + 11000)
    best = float("inf")
    history = []
    start = time.perf_counter()
    if initial_checkpoint:
        validation = evaluate_context(student, VALID_STATES, TEST_KAPPAS, 4096, seed + 100000)
        best = validation["worst_error"]
        torch.save(
            {
                "actor": student.state_dict(),
                "hidden": teacher_state["hidden"],
                "method": "meanflow",
                "recipe": recipe,
                "transport_loss": transport_loss,
                "objective": "teacher_transport",
                "benchmark": "contextual_half_uniform_v2",
                "step": 0,
                "variant": "initial",
                "validation": validation,
                "seed": seed,
            },
            out / "best.pt",
        )
    for step in range(1, steps + 1):
        ix = torch.randint(cache_per_case, (len(si),), generator=rng)
        target = cache[si, ki, ix]
        noise = noises[ix]
        if derivatives is not None:
            model_obs = obs.detach().requires_grad_()
            model_k = strengths.detach().requires_grad_()
            model_noise = noise.detach().requires_grad_()
            prediction = student.net.one_step(model_noise, student.condition(model_obs, model_k))
            gz, gs, gk = torch.autograd.grad(
                prediction.sum(), (model_noise, model_obs, model_k), create_graph=True
            )
            predicted_jacobian = torch.cat([gz, gs, gk[:, None] * model_k[:, None]], dim=-1)
            target_jacobian = derivatives[si, ki, ix]
            derivative_loss = (
                weights[si, ki, ix]
                * ((predicted_jacobian - target_jacobian) / (0.25 + target_jacobian.abs())).square()
            ).mean()
        else:
            prediction = student.net.one_step(noise, student.condition(obs, strengths))
            derivative_loss = prediction.new_zeros(())
        squared = (prediction - target).square()
        endpoint_loss = squared.mean() if weights is None else (weights[si, ki, ix] * squared).mean()
        loss = endpoint_loss + 0.05 * derivative_loss
        assert_finite("context student loss", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 10, error_if_nonfinite=True)
        for group in opt.param_groups:
            group["lr"] = lr * (0.1 + 0.9 * (1 - (step - 1) / steps))
        opt.step()
        ema_update(ema, student, 0.001)
        if step % check_every == 0 or step == steps:
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "endpoint_loss": float(endpoint_loss.detach()),
                "derivative_loss": float(derivative_loss.detach()),
            }
            for variant, model in [("raw", student), ("ema", ema)]:
                v = evaluate_context(model, VALID_STATES, TEST_KAPPAS, 4096, seed + 100000)
                row[variant] = v["worst_error"]
                if v["worst_error"] < best:
                    best = v["worst_error"]
                    torch.save(
                        {
                            "actor": model.state_dict(),
                            "hidden": teacher_state["hidden"],
                            "method": "meanflow",
                            "recipe": recipe,
                            "transport_loss": transport_loss,
                            "objective": "teacher_transport",
                            "benchmark": "contextual_half_uniform_v2",
                            "step": step,
                            "variant": variant,
                            "validation": v,
                            "seed": seed,
                        },
                        out / "best.pt",
                    )
            history.append(row)
            save_json(out / "progress.json", {"history": history, "elapsed": time.perf_counter() - start})
            print(
                f"context student s{seed} {step}/{steps}: val={row['raw']:.4f}/{row['ema']:.4f}", flush=True
            )
    chosen = torch.load(out / "best.pt", weights_only=False)
    student.load_state_dict(chosen["actor"])
    tests = evaluate_context(student, TRAIN_STATES + TEST_STATES, TEST_KAPPAS, samples, seed + 200000)
    negative = evaluate_context(student, TEST_STATES, TEST_KAPPAS, samples, seed + 200000, ignore_state=True)
    report = {
        "benchmark": "contextual_half_uniform_v2",
        "objective": "teacher_transport",
        "recipe": recipe,
        "transport_loss": transport_loss,
        "seed": seed,
        "teacher": str(teacher_path),
        "teacher_sha256": hashlib.sha256(Path(teacher_path).read_bytes()).hexdigest(),
        "initial_checkpoint": str(initial_checkpoint) if initial_checkpoint else None,
        "learning_rate": lr,
        "steps": steps,
        "cache_per_case": cache_per_case,
        "pairs_per_step": len(si),
        "training_pairs": steps * len(si),
        "best_step": chosen["step"],
        "best_variant": chosen["variant"],
        "validation": chosen["validation"],
        "test": tests,
        "ignore_state_control": negative,
        "fit_passed": chosen["validation"]["fit_passed"] and tests["fit_passed"],
        "nfe": 1,
        "history": history,
        "seconds": time.perf_counter() - start,
        "total_seconds": time.perf_counter() - total_start,
    }
    save_json(out / "summary.json", report)
    print(
        "context student result",
        seed,
        report["fit_passed"],
        tests["passed_cases"],
        "/",
        tests["cases"],
        tests["worst_error"],
        flush=True,
    )
    return report
