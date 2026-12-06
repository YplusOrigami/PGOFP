"""Controlled analytic trials: paired teacher streams, matched example budgets, validation-only selection."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import torch

from ..algorithms.best_of_kappa import ConditionalFlow, best_of_kappa
from ..algorithms.best_of_kappa.diagnostics import analytic_metrics, bimodal_score
from ..utils.torch_utils import assert_finite, ema_update, freeze

TRAIN_LEVELS = [1.0, 2.0, 4.0, 8.0, 16.0]
EVAL_LEVELS = [1.0, 2.0, 4.0, 8.0, 16.0, 3.5, 6.0, 12.0]


def evaluate(actor, levels, samples, seed):
    metrics = {}
    for k in levels:
        # Common random numbers expose response to kappa without different noise samples.
        g = torch.Generator().manual_seed(seed)
        a = torch.cat([actor.sample(torch.zeros(min(512, samples-i), 1), k, g)
                       for i in range(0, samples, 512)])
        metrics[str(float(k))] = analytic_metrics(2 * a.numpy(), k)
    worst = max(max(m["score_ks"], m["action_ks"], m["mode_mass_error"]) for m in metrics.values())
    return {"metrics": metrics, "worst_error": worst, "fit_passed": worst < 0.05}


def trial(out, *, recipe, seed=11, steps=10000, levels=None, eval_levels=None,
          pairs=320, samples=4096, lr=0.001, check_every=2000, hidden=128, method="meanflow", coupling="independent"):
    """Every recipe sees identical target pools; checkpoints selected exclusively on validation noise."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    levels = TRAIN_LEVELS if levels is None else list(levels)
    eval_levels = EVAL_LEVELS if eval_levels is None else list(eval_levels)
    if pairs % len(levels) or samples < 4096 or steps < 1:
        raise ValueError("pairs must be divisible by strengths; evaluation requires >=4096 samples")
    if coupling not in ("independent","scalar_ot"):
        raise ValueError("coupling must be independent|scalar_ot")
    torch.manual_seed(seed)
    actor = ConditionalFlow(1, 1, hidden=(hidden,)*3, method=method, **recipe)
    ema = freeze(copy.deepcopy(actor))
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    noise_rng = torch.Generator().manual_seed(seed)
    labels_rng = torch.Generator().manual_seed(seed + 3000)
    b = pairs // len(levels)
    strengths = torch.tensor(levels).repeat(b)
    obs = torch.zeros(pairs, 1)
    best = float("inf")
    history = []
    start = time.perf_counter()
    for step in range(1, steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr * (0.1 + 0.9 * (1 - (step - 1) / steps))
        pool = 2 * torch.rand(b, 16, 1, generator=labels_rng) - 1
        labels, _ = best_of_kappa(pool, bimodal_score(2 * pool).squeeze(-1), levels, labels_rng)
        targets=labels.reshape(-1,1)
        noise=None
        if coupling=="scalar_ot":
            from ..algorithms.best_of_kappa.coupling import scalar_conditional_ot
            noise=torch.randn(targets.shape,generator=noise_rng)
            targets=scalar_conditional_ot(noise,targets,obs,strengths)
        loss, diagnostics = actor.loss(obs, strengths, targets, noise_rng, noise=noise)
        assert_finite("analytic recipe loss", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(actor.parameters(), 10)
        assert_finite("analytic recipe gradient", grad)
        opt.step()
        ema_update(ema, actor, 0.001)  # decay 0.999, identical shadow trajectory for all trials
        if step % check_every == 0 or step == steps:
            entry = {"step": step, "loss": float(loss.detach()), **diagnostics}
            for variant, candidate in (("raw", actor), ("ema", ema)):
                validation = evaluate(candidate, eval_levels, samples, seed + 100000)
                entry[variant] = validation["worst_error"]
                if validation["worst_error"] < best:
                    best = validation["worst_error"]
                    torch.save({"actor": candidate.state_dict(), "recipe": recipe, "method": method,
                                "coupling":coupling, "hidden": [hidden]*3, "train_strengths": levels, "seed": seed,
                                "step": step, "variant": variant, "validation": validation}, out / "best.pt")
            history.append(entry)
            print(f"{out.name}: step={step}, validation={entry['raw']:.4f}/{entry['ema']:.4f}", flush=True)
    selected = torch.load(out / "best.pt", weights_only=False)
    actor.load_state_dict(selected["actor"])
    # Holdout never participates in checkpoint / raw-vs-EMA selection.
    holdout = evaluate(actor, eval_levels, samples, seed + 200000)
    report = {"recipe": recipe, "coupling":coupling, "method": method, "seed": seed, "steps": steps, "lr": lr,
              "train_strengths": levels, "eval_strengths": eval_levels, "pairs_per_step": pairs,
              "training_pairs": pairs * steps, "samples_per_level": samples, "label_seed": seed+3000,
              "validation_seed": seed+100000, "test_seed": seed+200000,
              "best_step": selected["step"], "best_variant": selected["variant"],
              "validation": selected["validation"], "test": holdout, "history": history,
              "seconds": time.perf_counter()-start}
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    return report
