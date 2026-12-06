#!/usr/bin/env python3
"""Extra teacher coverage audit on the eight student selection states, without retuning."""

import json
import shutil

import torch
from improve_kappa_fm import DATA, ROOT, now

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import distribution_validation
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_rank_distillation import qualified_teacher


def main():
    torch.set_num_threads(1)
    teacher_path = ROOT / "rank_transport14/qualified_teacher.pt"
    qualification_path = ROOT / "rank_transport14/qualification.json"
    folder = ROOT / "rank_students15/teacher_selection_coverage"
    folder.mkdir(exist_ok=True)
    sources = ["scripts/diagnose_kappa_rank_teacher_selection.py", "src/rlharness/experiments/kappa_rank_transport.py",
               "src/rlharness/experiments/kappa_rank_distillation.py", "src/rlharness/experiments/kappa_mujoco_actor.py"]
    inputs = [teacher_path, qualification_path, DATA / "data.npz", DATA / "data.pt", DATA / "protocol.json"]
    p = {"time": now(), "motivation": "student training loss decreases but selection KS stays high; audit the qualified teacher on exactly the 8 selection states rather than the different 16 qualification states",
         "states": 8, "samples": 8192, "original_qualification_unchanged": True,
         "no_model_or_training_budget_change": True, "new_environment_steps": 0, "diagnostic_only": True,
         "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in sources}}
    path = folder / "preregistered.json"
    if path.exists():
        old = json.loads(path.read_text())
        p["time"] = old["time"]
        assert p == old
    else:
        save_json(path, p)
        for source in sources:
            target = folder / "source_snapshot" / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    if (folder / "results.json").exists():
        print((folder / "results.json").read_text())
        return
    actor = qualified_teacher(DATA, teacher_path, qualification_path)[0]
    distribution = distribution_validation(actor, DATA, states=p["states"], samples=p["samples"])
    save_json(folder / "results.json", {"distribution": distribution, "new_environment_steps": 0,
              "diagnostic_only": True, "original_qualification_unchanged": True})
    print(json.dumps({"worst_ks": distribution["worst_error"], "rows": sorted(distribution["rows"], key=lambda r:r["worst_error"], reverse=True)[:4]}), flush=True)


if __name__ == "__main__":
    main()
