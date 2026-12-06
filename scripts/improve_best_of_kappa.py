#!/usr/bin/env python3
"""Eight-recipe screening followed by single-strength localization and independent seed replication."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from rlharness.experiments.kappa_recipes import EVAL_LEVELS, trial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/validation/kappa_improvement"))
    parser.add_argument("--screen-steps", type=int, default=10000)
    parser.add_argument("--confirm-steps", type=int, default=20000)
    parser.add_argument("--phase", choices=["screen", "diagnose", "confirm", "baseline", "endpoint", "teacher", "all"], default="all")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    screen_path = args.output_dir / "screen.json"
    if args.phase in ("screen", "all"):
        rows = []
        for power, sampler, diagonal in itertools.product([0.0, 1.0], ["uniform", "logit_normal"], [0.5, 0.75]):
            recipe = dict(loss_power=power, time_sampling=sampler, diagonal_ratio=diagonal)
            name = f"p{power:g}_{sampler}_diag{diagonal:g}"
            report = trial(args.output_dir / "screen" / name, recipe=recipe, steps=args.screen_steps)
            rows.append({"name": name, "recipe": recipe, "validation_error": report["validation"]["worst_error"],
                         "report": str(args.output_dir / "screen" / name / "summary.json")})
            screen_path.write_text(json.dumps({"ranking": sorted(rows, key=lambda x:x["validation_error"]), "selection_uses": "validation only"}, indent=2))
    screen = json.loads(screen_path.read_text())
    if len(screen["ranking"]) != 8:
        raise ValueError("complete all eight screening trials before follow-up phases")
    best = screen["ranking"][0]["recipe"]
    if args.phase in ("diagnose", "all"):
        rows = []
        for levels in ([2.0], [16.0], [1.0,2.0,4.0,8.0,16.0]):
            label = "shared" if len(levels)>1 else f"single{levels[0]:g}"
            report = trial(args.output_dir / "diagnose" / label, recipe=best, steps=args.confirm_steps,
                           levels=levels, eval_levels=EVAL_LEVELS if len(levels)>1 else levels)
            rows.append({"name":label, "validation_error":report["validation"]["worst_error"], "test":report["test"]})
        # Separate time-interval embedding ablation; same winning sampling/loss recipe.
        report = trial(args.output_dir / "diagnose" / "time_interval", recipe={**best, "time_condition":"t_dt"}, steps=args.confirm_steps)
        rows.append({"name":"time_interval", "validation_error":report["validation"]["worst_error"], "test":report["test"]})
        (args.output_dir / "diagnose.json").write_text(json.dumps(rows, indent=2))
    if args.phase in ("confirm", "all"):
        rows = []
        # Two settings selected only from screen validation; independent initialization seeds.
        for setting in screen["ranking"][:2]:
            for seed in [17,29,43]:
                report = trial(args.output_dir / "confirm" / f"{setting['name']}_s{seed}", recipe=setting["recipe"],
                               seed=seed, steps=args.confirm_steps)
                rows.append({"name":setting["name"], "seed":seed, "test":report["test"],
                             "validation_error":report["validation"]["worst_error"]})
                (args.output_dir / "confirm.json").write_text(json.dumps(rows, indent=2))
    if args.phase in ("baseline", "all"):
        rows=[]
        for seed in [17,29,43]:
            report=trial(args.output_dir / "baseline" / f"s{seed}",
                         recipe={"loss_power":0.0,"time_sampling":"uniform","diagonal_ratio":0.5},
                         seed=seed,steps=args.confirm_steps)
            rows.append({"seed":seed,"test":report["test"],"validation_error":report["validation"]["worst_error"]})
            (args.output_dir / "baseline.json").write_text(json.dumps(rows,indent=2))
    if args.phase in ("endpoint", "all"):
        report=trial(args.output_dir / "endpoint_raw_time", recipe={**best,"time_condition":"t_dt","raw_time":True},
                     steps=args.screen_steps)
        (args.output_dir / "endpoint.json").write_text(json.dumps(report,indent=2))
    if args.phase in ("teacher", "all"):
        report=trial(args.output_dir / "fm_teacher_gate",recipe={},method="flow_matching",steps=args.confirm_steps,check_every=5000)
        gate={"ready_for_distillation": report["validation"]["fit_passed"] and report["test"]["fit_passed"],
              "validation_error": report["validation"]["worst_error"],"test_error":report["test"]["worst_error"],
              "threshold":.05}
        (args.output_dir / "teacher_gate.json").write_text(json.dumps(gate,indent=2))
    print(f"reports: {args.output_dir}")


if __name__ == "__main__":
    main()
