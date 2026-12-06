#!/usr/bin/env python3
"""Two predeclared student rounds, then one untouched-state audit per seed."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from rlharness.algorithms.best_of_kappa import ConditionalFlow
from rlharness.experiments.kappa_contextual import TEST_KAPPAS
from rlharness.experiments.kappa_contextual_run import train_context_student, evaluate_context, save_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("teacher", type=Path)
    p.add_argument(
        "--output-dir", type=Path, default=Path("outputs/validation/kappa_contextual_continuation")
    )
    p.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    protocol = json.loads((args.output_dir / "protocol.json").read_text())
    if args.seed not in protocol["student_seeds"]:
        p.error("seed is not part of frozen protocol")
    first = args.output_dir / "students_initial" / f"s{args.seed}"
    final = args.output_dir / "students" / f"s{args.seed}"
    # Refuse overwriting an existing audit; it is never used to tune another round.
    if (final / "final_audit.json").exists():
        p.error("Student final audit already exists")
    teacher_hash = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
    for folder in [first, final]:
        if (folder / "summary.json").exists():
            old = json.loads((folder / "summary.json").read_text())
            if old.get("teacher_sha256") != teacher_hash:
                p.error("Existing student was trained with another teacher")
    if not (first / "summary.json").exists():
        train_context_student(
            args.teacher, first, seed=args.seed, steps=protocol["student_steps"], require_final_audit=True
        )
    if not (final / "summary.json").exists():
        train_context_student(
            args.teacher,
            final,
            seed=args.seed,
            steps=protocol["student_refinement_steps"],
            initial_checkpoint=first / "best.pt",
            lr=0.0003,
            require_final_audit=True,
        )
    state = torch.load(final / "best.pt", map_location="cpu", weights_only=False)
    actor = ConditionalFlow(1, 1, hidden=state["hidden"], method="meanflow", **state.get("recipe", {}))
    actor.load_state_dict(state["actor"])
    audit = evaluate_context(
        actor,
        protocol["final_audit_states"],
        TEST_KAPPAS,
        protocol["final_audit_samples_per_case"],
        2910000 + args.seed,
    )
    audit["checkpoint_sha256"] = hashlib.sha256((final / "best.pt").read_bytes()).hexdigest()
    audit["teacher_checkpoint_sha256"] = hashlib.sha256(args.teacher.read_bytes()).hexdigest()
    audit["training_seed"] = args.seed
    save_json(final / "final_audit.json", audit)
    print(
        "Student final audit",
        args.seed,
        audit["passed_cases"],
        "/",
        audit["cases"],
        audit["worst_error"],
        flush=True,
    )


if __name__ == "__main__":
    main()
