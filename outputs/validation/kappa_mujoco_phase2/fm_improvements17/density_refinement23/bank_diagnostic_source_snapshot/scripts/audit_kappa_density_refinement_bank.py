#!/usr/bin/env python3
"""Supplement the original-state audit with the preregistered 4096-bank state sample."""

import shutil

import torch
from audit_kappa_mixture_student import fit
from improve_kappa_fm import DATA, ROOT, now
from report_kappa_rank_students import read
from run_kappa_density_refinement import CACHE, FOLDERS, GROUP, PARENT, QUALIFICATION, TEACHER

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_density_refinement import load_refinement
from rlharness.experiments.kappa_mixture_student import load_mixture_student
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_rank_distillation import qualified_teacher


def main():
    torch.set_num_threads(1)
    folders = {"baseline22": PARENT, **FOLDERS, "source_cdf": ROOT / "rank_source_cdf25"}
    inputs = [CACHE, TEACHER, QUALIFICATION]
    inputs += [folder / "best.pt" for folder in folders.values()]
    sources = ["scripts/audit_kappa_density_refinement_bank.py", "scripts/audit_kappa_mixture_student.py"]
    protocol = {"time": now(), "diagnostic_only": True, "coverage_bank_states": 4096,
                "selection": "32 bank rows sampled without replacement, seed55017; 4 train kappas; cached256 and new2048 source noises seed56017+position",
                "no_model_selection": True, "inputs": {str(f): file_hash(f) for f in inputs},
                "sources": {f: file_hash(f) for f in sources}, "new_environment_steps": 0}
    path = GROUP / "bank_diagnostic_preregistered.json"
    if path.exists():
        old = read(path)
        protocol["time"] = old["time"]
        assert protocol == old
    else:
        save_json(path, protocol)
        for source in sources:
            dest = GROUP / "bank_diagnostic_source_snapshot" / source
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    if (GROUP / "bank_diagnostic.json").exists():
        print("additional bank audit already complete", flush=True)
        return
    teacher, norm, _ = qualified_teacher(DATA, TEACHER, QUALIFICATION)
    cache = torch.load(CACHE, map_location="cpu", weights_only=False)
    assert len(cache["indices"]) == 4096
    models = {name: (load_mixture_student if name == "baseline22" else load_refinement)(folder / "best.pt")[0]
              for name, folder in folders.items()}
    fitting = {}
    for name, actor in models.items():
        item = fit(actor, norm, teacher, cache)
        item["rows"] = [r for r in item["rows"] if r["split"].startswith("train")]
        item["summaries"] = [r for r in item["summaries"] if r["split"].startswith("train")]
        fitting[name] = item
    save_json(GROUP / "bank_diagnostic.json", {"time": now(), "protocol": protocol, "fitting": fitting,
              "diagnostic_only": True, "no_model_selection": True, "new_environment_steps": 0, "final_test_used": False})
    print("additional fixed32-state 4096-bank audit complete", flush=True)


if __name__ == "__main__":
    main()
