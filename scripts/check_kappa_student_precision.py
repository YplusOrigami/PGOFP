#!/usr/bin/env python3
"""One post-hoc, higher-sample check of each frozen model's worst audit cell."""

import argparse
import json
from pathlib import Path

import torch
from improve_kappa_students import digest, load_actor
from rlharness.experiments.kappa_contextual_run import evaluate_context, save_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("outputs/validation/kappa_student_conditioning"))
    args = p.parse_args()
    root = args.output_dir
    torch.set_num_threads(1)
    out = root / "precision_check.json"
    if out.exists():
        p.error("Precision check already recorded; retained without redrawing samples")
    result = json.loads((root / "results.json").read_text())
    models = [("teacher", Path(result["protocol"]["teacher"]), result["teacher_final_audit"])]
    for student in result["students"]:
        models.append(
            (
                f"s{student['seed']}",
                root / "students" / f"s{student['seed']}" / "best.pt",
                student["final_audit"],
            )
        )
    rows = []
    for name, checkpoint, audit in models:
        if not audit or digest(checkpoint) != audit["checkpoint_sha256"]:
            p.error("Complete and freeze model audits first")
        report = evaluate_context(
            load_actor(checkpoint), [audit["worst_state"]], [audit["worst_kappa"]], 65536, 8910011
        )
        rows.append(
            {
                "model": name,
                "original_worst_error": audit["worst_error"],
                "checkpoint_sha256": digest(checkpoint),
                "check": report,
            }
        )
        print(name, report["worst_error"], report["fit_passed"], flush=True)
    save_json(
        out,
        {
            "posthoc": True,
            "scope": "Only each selected worst cell; not a second full holdout grid",
            "samples_per_case": 65536,
            "seed": 8910011,
            "model_selection_changed": False,
            "rows": rows,
            "all_passed": all(r["check"]["fit_passed"] for r in rows),
        },
    )


if __name__ == "__main__":
    main()
