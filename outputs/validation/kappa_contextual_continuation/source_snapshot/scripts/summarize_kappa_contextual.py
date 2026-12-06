#!/usr/bin/env python3
"""Record contextual phase results, optionally running its locked final audit."""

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
from rlharness.experiments.kappa_contextual import TEST_KAPPAS
from rlharness.experiments.kappa_contextual_run import evaluate_context


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, default=Path("outputs/validation/kappa_contextual_v2"))
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    root = args.output_dir
    protocol = json.loads((root / "protocol.json").read_text())
    teachers = []
    for folder in sorted(root.glob("teacher*")):
        if not (folder / "qualification.json").exists():
            continue
        q = json.loads((folder / "qualification.json").read_text())
        run = json.loads((folder / "summary.json").read_text())
        teachers.append(
            {
                "folder": str(folder),
                "qualification": q,
                "initial_checkpoint": run["initial_checkpoint"],
                "steps": run["steps"],
                "labels_per_state": run["labels_per_state"],
                "training_pairs": run["training_pairs"],
                "seconds": run["seconds"],
                "ignore_state_control": run["ignore_state_control"],
            }
        )
        with (folder / "per_state_test.csv").open("w", newline="") as f:
            rows = q["test"]["rows"]
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if not teachers:
        p.error("No completed teacher qualification")
    # The development-test results never select this checkpoint.
    selected = min(teachers, key=lambda x: x["qualification"]["validation"]["worst_error"])
    audit_path = root / "final_audit.json"
    if args.audit:
        if audit_path.exists():
            p.error("Final audit already exists; retained without overwriting")
        folder = Path(selected["folder"])
        checkpoint = folder / "best.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        recipe = {**state["recipe"], "ode_steps": selected["qualification"]["selected_ode_steps"]}
        actor = ConditionalFlow(1, 1, hidden=state["hidden"], method="flow_matching", **recipe)
        actor.load_state_dict(state["actor"])
        audit = evaluate_context(
            actor,
            protocol["final_audit_states"],
            TEST_KAPPAS,
            protocol["final_audit_samples_per_case"],
            protocol["final_audit_seed"],
        )
        audit["selected_teacher"] = selected["folder"]
        audit["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        audit["ode_steps"] = actor.ode_steps
        audit["network_calls_per_action"] = 2 * actor.ode_steps
        audit_path.write_text(json.dumps(audit, indent=2))
    audit = json.loads(audit_path.read_text()) if audit_path.exists() else None
    if audit:
        with (root / "final_audit.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(audit["rows"][0]))
            w.writeheader()
            w.writerows(audit["rows"])
        qualified = Path(selected["folder"]) / "qualified_teacher.pt"
        if audit["fit_passed"] and selected["qualification"]["fit_passed"] and qualified.exists():
            state = torch.load(qualified, map_location="cpu", weights_only=False)
            if state["qualification"]["source_sha256"] != audit["checkpoint_sha256"]:
                p.error("Audit does not match qualified teacher checkpoint")
            state["qualification"]["final_audit"] = audit
            audited_path = qualified.parent / "audited_teacher.pt"
            if audited_path.exists():
                old = torch.load(audited_path, map_location="cpu", weights_only=False)
                if old["qualification"]["source_sha256"] != audit["checkpoint_sha256"]:
                    p.error("Existing audited teacher differs; preserve it and use a new output directory")
            else:
                torch.save(state, audited_path)
    students = []
    for path in sorted(root.glob("students/*/summary.json")):
        student = json.loads(path.read_text())
        audit_file = path.parent / "final_audit.json"
        student["final_audit"] = json.loads(audit_file.read_text()) if audit_file.exists() else None
        for name, report in [("per_state_test", student["test"]), ("final_audit", student["final_audit"])]:
            if report:
                with (path.parent / f"{name}.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(report["rows"][0]))
                    w.writeheader()
                    w.writerows(report["rows"])
        students.append(student)
    teacher_passed = bool(selected["qualification"]["fit_passed"] and audit and audit["fit_passed"])
    students_finished = {s["seed"] for s in students} == set(
        protocol.get("student_seeds", [17, 29, 43])
    ) and all(s["final_audit"] for s in students)
    students_passed = bool(
        students_finished and all(s["fit_passed"] and s["final_audit"]["fit_passed"] for s in students)
    )
    full_pass = teacher_passed and students_passed
    sources = [
        "src/rlharness/experiments/kappa_contextual.py",
        "src/rlharness/experiments/kappa_contextual_run.py",
        "scripts/validate_kappa_contextual.py",
        "scripts/summarize_kappa_contextual.py",
        "tests/unit/test_kappa_contextual.py",
        "src/rlharness/algorithms/best_of_kappa/coupling.py",
        "tests/unit/test_kappa_quantile_bank.py",
        "scripts/diagnose_kappa_pairing.py",
        "scripts/run_kappa_contextual_students.py",
        "scripts/inspect_kappa_contextual_results.py",
        "scripts/diagnose_kappa_students.py",
    ]
    result = {
        "execution": {
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "protocol": protocol,
        "teacher_runs": teachers,
        "selected_teacher": selected["folder"],
        "final_audit": audit,
        "students": students,
        "phase_passed": bool(full_pass),
        "teacher_passed": teacher_passed,
        "all_students_passed": students_passed,
        "student_status": (
            ("completed" if students_passed else "completed_with_failures")
            if students_finished
            else "partial"
            if students
            else "pending"
            if selected["qualification"]["fit_passed"]
            else "skipped: no qualified teacher"
        ),
        "source_sha256": {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources},
    }
    (root / "results.json").write_text(json.dumps(result, indent=2))
    print("Selected teacher:", selected["folder"])
    if audit:
        print("Final audit:", audit["passed_cases"], "/", audit["cases"], "worst:", audit["worst_error"])
    print("Phase passed:", full_pass, result["student_status"])


if __name__ == "__main__":
    main()
