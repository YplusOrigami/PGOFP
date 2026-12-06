#!/usr/bin/env python3
"""Train and measure both generators on the design's analytic bimodal target."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from rlharness.algorithms.best_of_kappa import ConditionalFlow, best_of_kappa
from rlharness.algorithms.best_of_kappa.diagnostics import analytic_metrics, bimodal_score
from rlharness.utils.torch_utils import assert_finite, ema_update, freeze


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=["flow_matching", "meanflow"], default=["flow_matching", "meanflow"])
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--diagonal-ratio", type=float, default=0.5)
    parser.add_argument("--time-sampling", choices=["uniform", "logit_normal"], default="uniform")
    parser.add_argument("--time-condition", choices=["r_t", "t_dt"], default="r_t")
    parser.add_argument("--loss-power", type=float, default=0.0)
    parser.add_argument("--loss-epsilon", type=float, default=0.01)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--legacy-shared-rng", action="store_true", help="reproduce early trials that shared label and flow-noise RNG")
    parser.add_argument("--resume-actor", type=Path)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/validation/best_of_kappa"))
    parser.add_argument("--require-fit", action="store_true", help="exit nonzero if any model misses the 0.05 diagnostic line")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.hidden, args.samples) < 1:
        parser.error("steps, batch-size, hidden and samples must be positive")
    if not 0 <= args.ema_decay < 1:
        parser.error("ema-decay must be within [0,1)")
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    recipe = dict(diagonal_ratio=args.diagonal_ratio, time_sampling=args.time_sampling,
                  time_condition=args.time_condition, loss_power=args.loss_power, loss_epsilon=args.loss_epsilon)
    train_levels, unseen = [1, 2, 4, 8, 16], [3.5, 6, 12]
    evaluation_levels = train_levels + unseen
    report = {"train_strengths": train_levels, "unseen_strengths": unseen, "samples_per_level": args.samples,
              "diagnostic_threshold": 0.05, "steps": args.steps, "seed": args.seed, "lr": args.lr, "diagonal_ratio": args.diagonal_ratio,
              "recipe": recipe, "ema_decay": args.ema_decay,
              "resume_actor": str(args.resume_actor) if args.resume_actor else None,
              "shared_training_labels_across_methods": not args.legacy_shared_rng, "models": {}, "sampler": {}}
    g = torch.Generator().manual_seed(args.seed + 1000)
    pool = 2 * torch.rand(args.samples, 128, 1, generator=g) - 1
    labels, _ = best_of_kappa(pool, bimodal_score(2 * pool).squeeze(-1), evaluation_levels, g)
    for j, k in enumerate(evaluation_levels):
        report["sampler"][str(k)] = analytic_metrics(2 * labels[:, j].numpy(), k)
    # Critic-error pressure test: selection can improve a biased proxy while true scores fall.
    stress_labels, _ = best_of_kappa(pool, (bimodal_score(2 * pool) +
                                        2 * torch.exp(-((2 * pool) / 0.2).square())).squeeze(-1), evaluation_levels, g)
    report["critic_stress"] = {}
    for j, k in enumerate(evaluation_levels):
        a = 2 * stress_labels[:, j]
        truth = bimodal_score(a)
        proxy = truth + 2 * torch.exp(-(a / 0.2).square())
        report["critic_stress"][str(k)] = {"true_score_mean": float(truth.mean()),
                                           "proxy_score_mean": float(proxy.mean())}
    report["sampler_fit_passed"] = all(max(m["score_ks"], m["action_ks"], m["mode_mass_error"]) < 0.05 for m in report["sampler"].values())
    for method in args.methods:
        torch.manual_seed(args.seed)
        actor = ConditionalFlow(1, 1, hidden=(args.hidden,) * 3, method=method, **recipe)
        if args.resume_actor:
            saved = torch.load(args.resume_actor, weights_only=False)
            if saved["method"] != method:
                raise ValueError("resume actor method mismatch")
            if saved.get("recipe", {}).get("time_condition", "r_t") != args.time_condition:
                raise ValueError("resume actor time embedding mismatch")
            actor.load_state_dict(saved["actor"])
        ema_actor = freeze(copy.deepcopy(actor))
        optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
        gen = torch.Generator().manual_seed(args.seed)
        label_gen = gen if args.legacy_shared_rng else torch.Generator().manual_seed(args.seed + 3000)
        started = time.perf_counter()
        losses = []
        for step in range(args.steps):
            for group in optimizer.param_groups:
                group["lr"] = args.lr * (0.1 + 0.9 * (1 - step / args.steps))
            pool = 2 * torch.rand(args.batch_size, 16, 1, generator=label_gen) - 1
            targets, _ = best_of_kappa(pool, bimodal_score(2 * pool).squeeze(-1), train_levels, label_gen)
            obs = torch.zeros(args.batch_size * len(train_levels), 1)
            k = torch.tensor(train_levels).repeat(args.batch_size)
            loss, _ = actor.loss(obs, k, targets.reshape(-1, 1), gen)
            assert_finite("analytic conditional flow loss", loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
            optimizer.step()
            ema_update(ema_actor, actor, 1 - args.ema_decay)
            losses.append(float(loss.detach()))
            if (step + 1) % 1000 == 0:
                print(f"{method}: {step+1}/{args.steps}, loss={np.mean(losses[-100:]):.5f}", flush=True)
        if args.ema_decay:
            actor.load_state_dict(ema_actor.state_dict())
        eval_g = torch.Generator().manual_seed(args.seed + 2000)
        metrics = {}
        for k in evaluation_levels:
            t0 = time.perf_counter()
            generated = torch.cat([actor.sample(torch.zeros(min(512, args.samples-i), 1), k, eval_g)
                                   for i in range(0, args.samples, 512)])
            metrics[str(k)] = {**analytic_metrics(2 * generated.numpy(), k),
                               "generation_ms_per_sample_batched": (time.perf_counter() - t0) * 1000 / args.samples,
                               "trained_strength": k in train_levels}
        # Independent, batch=1 latency; teacher/critic calls are zero at deployment.
        latency = []
        for _ in range(110):
            t0 = time.perf_counter()
            actor.sample(torch.zeros(1, 1), 2, eval_g)
            latency.append((time.perf_counter() - t0) * 1000)
        fit = all(max(m["score_ks"], m["action_ks"], m["mode_mass_error"]) < 0.05 for m in metrics.values())
        report["models"][method] = {"metrics": metrics, "fit_passed": fit, "nfe": actor.nfe,
                                    "critic_calls_at_inference": 0, "training_seconds": time.perf_counter() - started,
                                    "latency_p50_ms": float(np.median(latency[10:])),
                                    "latency_p95_ms": float(np.quantile(latency[10:], 0.95)),
                                    "final_loss": float(np.mean(losses[-100:]))}
        torch.save({"actor": actor.state_dict(), "method": method, "hidden": [args.hidden] * 3,
                    "recipe": recipe, "ema_decay": args.ema_decay, "kappa_max": 16, "train_strengths": train_levels, "seed": args.seed}, args.output_dir / f"{method}.pt")
        report["fit_passed"] = report["sampler_fit_passed"] and all(m["fit_passed"] for m in report["models"].values())
        (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2))
        print(f"{method}: fit_passed={fit}; " + ", ".join(f"k={k} KS={v['score_ks']:.3f}/{v['action_ks']:.3f}" for k,v in metrics.items()), flush=True)
    print(f"report: {args.output_dir / 'summary.json'}")
    return 1 if args.require_fit and not report["fit_passed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
