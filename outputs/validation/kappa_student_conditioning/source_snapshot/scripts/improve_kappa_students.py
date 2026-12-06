#!/usr/bin/env python3
"""Student feature/loss comparison, three-seed confirmation, then one final audit."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from rlharness.algorithms.best_of_kappa import ConditionalFlow
from rlharness.experiments.kappa_contextual_run import train_context_student, evaluate_context, save_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_actor(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    actor = ConditionalFlow(1, 1, hidden=state["hidden"], method=state["method"], **state.get("recipe", {}))
    actor.load_state_dict(state["actor"])
    actor.eval()
    return actor


def selection(root, protocol):
    path = root / "selection.json"
    if not path.exists():
        rows = []
        for arm, recipe in protocol["pilot_arms"].items():
            folder = root / "pilot" / arm
            r = json.loads((folder / "summary.json").read_text())
            rows.append(
                {
                    "arm": arm,
                    "recipe": recipe,
                    "validation_worst": r["validation"]["worst_error"],
                    "checkpoint_sha256": digest(folder / "best.pt"),
                }
            )
        chosen = min(rows, key=lambda x: x["validation_worst"])
        save_json(path, {"chosen": chosen, "comparison": rows, "criterion": "validation_worst_only"})
    result = json.loads(path.read_text())
    if digest(root / "pilot" / result["chosen"]["arm"] / "best.pt") != result["chosen"]["checkpoint_sha256"]:
        raise ValueError("Selected pilot checkpoint changed")
    return result


def summarize(root, protocol):
    selected = selection(root, protocol)
    students = []
    for seed in protocol["confirmation_seeds"]:
        folder = root / "students" / f"s{seed}"
        if not (folder / "summary.json").exists():
            continue
        r = json.loads((folder / "summary.json").read_text())
        audit_path = folder / "final_audit.json"
        r["final_audit"] = json.loads(audit_path.read_text()) if audit_path.exists() else None
        for name, report in [("per_state_test", r["test"]), ("final_audit", r["final_audit"])]:
            if report:
                with (folder / f"{name}.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(report["rows"][0]))
                    w.writeheader()
                    w.writerows(report["rows"])
        students.append(r)
    teacher_audit = root / "teacher_final_audit.json"
    audit = json.loads(teacher_audit.read_text()) if teacher_audit.exists() else None
    if audit:
        with (root / "teacher_final_audit.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(audit["rows"][0]))
            writer.writeheader()
            writer.writerows(audit["rows"])
    teacher = torch.load(protocol["teacher"], map_location="cpu", weights_only=False)
    teacher_passed = bool(teacher["qualification"]["fit_passed"] and audit and audit["fit_passed"])
    student_passed = bool(
        len(students) == len(protocol["confirmation_seeds"])
        and all(r["fit_passed"] and r["final_audit"] and r["final_audit"]["fit_passed"] for r in students)
    )
    sources = [
        "src/rlharness/algorithms/best_of_kappa/policy.py",
        "src/rlharness/algorithms/best_of_kappa/config.py",
        "src/rlharness/algorithms/best_of_kappa/learner.py",
        "src/rlharness/experiments/kappa_student_loss.py",
        "src/rlharness/experiments/kappa_contextual_run.py",
        "src/rlharness/experiments/kappa_contextual.py",
        "scripts/improve_kappa_students.py",
        "tests/unit/test_kappa_student_conditioning.py",
        "tests/integration/test_best_of_kappa_workflow.py",
        "configs/algorithm/best_of_kappa.yaml",
        "scripts/inspect_kappa_contextual_results.py",
        "scripts/check_kappa_student_precision.py",
        "src/rlharness/networks/mean_flow.py",
        "src/rlharness/networks/mlp.py",
        "src/rlharness/networks/embeddings.py",
        "pyproject.toml",
    ]
    runs = [
        json.loads(p.read_text())
        for pattern in ["pilot/*/summary.json", "round1/*/summary.json", "students/*/summary.json"]
        for p in root.glob(pattern)
    ]
    result = {
        "protocol": protocol,
        "selection": selected,
        "teacher_final_audit": audit,
        "students": students,
        "teacher_passed": teacher_passed,
        "all_students_passed": student_passed,
        "phase_passed": teacher_passed and student_passed,
        "source_sha256": {p: digest(p) for p in sources},
        "warm_start_sha256": {
            r["initial_checkpoint"]: digest(r["initial_checkpoint"])
            for r in runs
            if r.get("initial_checkpoint")
        },
        "training_cost": {
            "gradient_steps": sum(r["steps"] for r in runs),
            "pair_presentations": sum(r["training_pairs"] for r in runs),
            "teacher_cache_builds": len(runs),
            "training_cache_teacher_endpoint_evaluations": sum(45 * r["cache_per_case"] for r in runs),
            "training_cache_differentiated_endpoints": sum(
                45 * r["cache_per_case"] for r in runs if r.get("transport_loss") == "density_sobolev"
            ),
            "scope": "Screening and confirmation only; excludes prior warm-start training, evaluation, plots and precision checks.",
        },
        "execution": {
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
    }
    if (root / "precision_check.json").exists():
        result["precision_check"] = json.loads((root / "precision_check.json").read_text())
    save_json(root / "results.json", result)
    print("Chosen arm:", selected["chosen"]["arm"], "validation:", selected["chosen"]["validation_worst"])
    print("Teacher passed:", teacher_passed, "Students passed:", student_passed)
    for r in students:
        if r["final_audit"]:
            print(
                r["seed"],
                r["final_audit"]["passed_cases"],
                "/",
                r["final_audit"]["cases"],
                r["final_audit"]["worst_error"],
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("outputs/validation/kappa_student_conditioning"))
    p.add_argument("--stage", choices=["screen", "select", "confirm", "audit", "summarize"], required=True)
    p.add_argument("--arm")
    p.add_argument("--seed", type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.output_dir
    protocol = json.loads((root / "protocol.json").read_text())
    teacher = Path(protocol["teacher"])
    if digest(teacher) != protocol["teacher_sha256"]:
        p.error("Frozen teacher changed")
    final_started = (root / "teacher_final_audit.json").exists() or any(
        root.glob("students/*/final_audit.json")
    )
    if final_started and args.stage in ["screen", "confirm"]:
        p.error("Final audit started; development is closed")
    old = Path("outputs/validation/kappa_contextual_continuation/students")
    if args.stage == "screen":
        if args.arm not in protocol["pilot_arms"]:
            p.error("Choose a protocol arm")
        if (root / "selection.json").exists():
            p.error("Selection frozen; no more screening")
        out = root / "pilot" / args.arm
        if (out / "summary.json").exists():
            p.error("Pilot complete; retained without overwriting")
        train_context_student(
            teacher,
            out,
            seed=17,
            steps=protocol["pilot_steps"],
            lr=protocol["pilot_lr"],
            initial_checkpoint=old / "s17" / "best.pt",
            require_final_audit=True,
            **protocol["pilot_arms"][args.arm],
        )
    elif args.stage == "select":
        selection(root, protocol)
    elif args.stage == "confirm":
        if args.seed not in protocol["confirmation_seeds"]:
            p.error("Choose a protocol confirmation seed")
        chosen = selection(root, protocol)["chosen"]
        recipe = chosen["recipe"]
        first = root / "round1" / f"s{args.seed}"
        final = root / "students" / f"s{args.seed}"
        if args.seed == 17:
            first = root / "pilot" / chosen["arm"]
        if not (first / "summary.json").exists():
            train_context_student(
                teacher,
                first,
                seed=args.seed,
                steps=protocol["confirmation_round_steps"][0],
                lr=protocol["confirmation_lr"][0],
                initial_checkpoint=old / f"s{args.seed}" / "best.pt",
                require_final_audit=True,
                **recipe,
            )
        if not (final / "summary.json").exists():
            train_context_student(
                teacher,
                final,
                seed=args.seed,
                steps=protocol["confirmation_round_steps"][1],
                lr=protocol["confirmation_lr"][1],
                initial_checkpoint=first / "best.pt",
                require_final_audit=True,
                **recipe,
            )
    elif args.stage == "audit":
        selection(root, protocol)
        models = [("teacher", teacher, root / "teacher_final_audit.json", protocol["teacher_final_seed"])]
        for seed in protocol["confirmation_seeds"]:
            folder = root / "students" / f"s{seed}"
            if not (folder / "summary.json").exists():
                p.error("Finish all confirmations before final audit")
            models.append(
                (
                    f"s{seed}",
                    folder / "best.pt",
                    folder / "final_audit.json",
                    protocol["student_final_seed_base"] + seed,
                )
            )
        for label, checkpoint, out, seed in models:
            if out.exists():
                existing = json.loads(out.read_text())
                if existing["checkpoint_sha256"] != digest(checkpoint):
                    p.error("Existing audit belongs to another model")
                continue
            report = evaluate_context(
                load_actor(checkpoint),
                protocol["final_audit_states"],
                protocol["test_kappas"],
                protocol["final_audit_samples_per_case"],
                seed,
            )
            report.update(
                {
                    "checkpoint_sha256": digest(checkpoint),
                    "teacher_sha256": protocol["teacher_sha256"],
                    "protocol_sha256": digest(root / "protocol.json"),
                    "model": label,
                }
            )
            save_json(out, report)
            print(
                "Final audit",
                label,
                report["passed_cases"],
                "/",
                report["cases"],
                report["worst_error"],
                flush=True,
            )
        summarize(root, protocol)
    elif args.stage == "summarize":
        summarize(root, protocol)


if __name__ == "__main__":
    main()
