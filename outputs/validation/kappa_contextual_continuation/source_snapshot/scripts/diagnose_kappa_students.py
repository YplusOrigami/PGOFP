#!/usr/bin/env python3
"""Post-run fidelity diagnostics on training/validation conditions only."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from rlharness.experiments.kappa_contextual import metrics
from inspect_kappa_contextual_results import load_actor


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output-dir", type=Path, default=Path("outputs/validation/kappa_contextual_continuation")
    )
    args = p.parse_args()
    root = args.output_dir
    torch.set_num_threads(1)
    result = json.loads((root / "results.json").read_text())
    teacher = load_actor(Path(result["selected_teacher"]) / "audited_teacher.pt")
    students = {seed: load_actor(root / "students" / f"s{seed}" / "best.pt") for seed in [17, 29, 43]}
    # Fixed Gaussian quantiles make the diagnostic independent of MC seed luck.
    z = torch.special.ndtri((torch.arange(4096, dtype=torch.float32) + 0.5) / 4096)[:, None]
    rows = []
    with torch.inference_mode():
        for s in [-0.25, 0, 0.125, 0.25]:
            for k in [8, 12, 16]:
                obs = torch.full_like(z, s)
                target = teacher.sample(obs, k, noise=z)
                teacher_latent = torch.atanh(target.clamp(-0.999, 0.999))
                delta = torch.diff(target[:, 0])
                row = {
                    "state": s,
                    "kappa": k,
                    "teacher": metrics(2 * target.numpy(), s, k),
                    "teacher_order_violation_fraction": float((delta < -1e-6).float().mean()),
                    "teacher_min_adjacent_change": float(delta.min()),
                    "students": {},
                }
                for seed, student in students.items():
                    pred = student.sample(obs, k, noise=z)
                    latent = torch.atanh(pred.clamp(-0.999, 0.999))
                    a = np.sort(pred[:, 0].numpy())
                    b = np.sort(target[:, 0].numpy())
                    x = np.concatenate([a, b])
                    ks = float(
                        np.max(
                            np.abs(
                                np.searchsorted(a, x, side="right") / len(a)
                                - np.searchsorted(b, x, side="right") / len(b)
                            )
                        )
                    )
                    row["students"][seed] = {
                        "endpoint_latent_rmse": float((latent - teacher_latent).square().mean().sqrt()),
                        "student_teacher_action_ks": ks,
                        **metrics(2 * pred.numpy(), s, k),
                    }
                rows.append(row)
    (root / "student_diagnostics.json").write_text(
        json.dumps(
            {
                "source_points": "4096 fixed Gaussian midpoint quantiles",
                "purpose": "post-run diagnosis; does not alter selected models or final audits",
                "rows": rows,
            },
            indent=2,
        )
    )
    print("Teacher max order-violation fraction:", max(r["teacher_order_violation_fraction"] for r in rows))
    for k in [8, 12, 16]:
        print(
            "kappa",
            k,
            {
                seed: round(
                    max(r["students"][seed]["endpoint_latent_rmse"] for r in rows if r["kappa"] == k), 5
                )
                for seed in students
            },
        )


if __name__ == "__main__":
    main()
