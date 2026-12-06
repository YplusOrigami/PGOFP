#!/usr/bin/env python3
"""Local first-stage contextual Best-of-kappa benchmark."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from rlharness.experiments.kappa_contextual_run import (
    train_teacher,
    qualify_context_teacher,
    train_context_student,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("outputs/validation/kappa_contextual_v2"))
    p.add_argument("--stage", choices=["teacher", "qualify", "student", "all"], default="all")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--initial-checkpoint", type=Path)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--student-seeds", nargs="+", type=int, default=[17, 29, 43])
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--pairing", choices=["minibatch_ot", "quantile_bank"], default="minibatch_ot")
    p.add_argument("--bank-per-case", type=int, default=65536)
    p.add_argument("--teacher-dir", type=Path, help="Teacher folder; default: OUTPUT/teacher")
    p.add_argument("--labels-per-state", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--check-every", type=int, default=5000)
    p.add_argument("--require-fit", action="store_true")
    p.add_argument("--require-teacher-audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if min(args.steps, args.hidden, args.labels_per_state, args.check_every) < 1 or args.lr <= 0:
        p.error("training sizes and learning rate must be positive")
    teacher_dir = args.teacher_dir or args.output_dir / "teacher"
    passed = True
    if args.stage in ("teacher", "all"):
        r = train_teacher(
            teacher_dir,
            steps=args.steps,
            seed=args.seed,
            hidden=args.hidden,
            initial_checkpoint=args.initial_checkpoint,
            lr=args.lr,
            labels_per_state=args.labels_per_state,
            check_every=args.check_every,
            pairing=args.pairing,
            bank_per_case=args.bank_per_case,
        )
        passed = r["fit_passed"]
    if args.stage in ("qualify", "all"):
        q = qualify_context_teacher(teacher_dir)
        passed = q["fit_passed"]
    if args.stage in ("student", "all"):
        for seed in args.student_seeds:
            path = teacher_dir / (
                "audited_teacher.pt" if args.require_teacher_audit else "qualified_teacher.pt"
            )
            if not path.is_file():
                print("Student skipped: contextual teacher has not passed qualification.")
                passed = False
                break
            r = train_context_student(
                path,
                args.output_dir / "students" / f"s{seed}",
                seed=seed,
                steps=args.steps,
                lr=args.lr,
                check_every=args.check_every,
                require_final_audit=args.require_teacher_audit,
            )
            passed = passed and r["fit_passed"]
    return 1 if args.require_fit and not passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
