#!/usr/bin/env python3
"""Reproducible recheck of the original ad-hoc training-label diagnostic."""

import json
import shutil

import torch
from check_kappa_grid_teacher import GridTeacher
from improve_kappa_fm import DATA, ROOT, SOURCES, now

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import empirical_ks, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.utils.normalization import NormSnapshot


def main():
    torch.set_num_threads(1)
    old = ROOT / "label_consistency_diagnostic.json"
    positions = sorted({row["position"] for row in json.loads(old.read_text())["rows"]})
    folder = ROOT / "label_semantics_recheck"
    folder.mkdir(exist_ok=True)
    path = folder / "preregistered.json"
    if path.exists() and (folder / "results.json").exists():
        stored = json.loads(path.read_text())
        for p, sha in stored["inputs"].items():
            assert file_hash(p) == sha
        for p, sha in stored["sources"].items():
            assert file_hash(folder / "source_snapshot" / p) == sha
        print((folder / "results.json").read_text())
        return
    sources = SOURCES + ["scripts/recheck_kappa_label_semantics.py", "scripts/check_kappa_grid_teacher.py"]
    recipe = {"motivation": "the original ad-hoc diagnostic did not archive its RNG recipe; repeat on the same 32 training positions with an explicit independent seed",
              "positions": positions, "noise_seed": 48017, "samples": 8192, "grid_points": 4097,
              "new_environment_steps": 0, "diagnostic_only": True,
              "inputs": {str(p): file_hash(p) for p in [old, DATA / "label_bank.pt", DATA / "reference.pt", DATA / "protocol.json"]},
              "sources": {p: file_hash(p) for p in sources}}
    path = folder / "preregistered.json"
    if path.exists():
        previous = json.loads(path.read_text())
        previous.pop("time")
        assert previous == recipe
    else:
        save_json(path, {**recipe, "time": now()})
        for source in sources:
            target = folder / "source_snapshot" / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    if (folder / "results.json").exists():
        print((folder / "results.json").read_text())
        return
    bank = torch.load(DATA / "label_bank.pt", map_location="cpu", weights_only=False)
    norm = NormSnapshot(**bank["norm"])
    teacher = GridTeacher(load_actor_scorer(DATA)[0].base.network)
    rows = []
    for position in positions:
        obs = norm.normalize(bank["obs_raw"][position:position + 1]).expand(recipe["samples"], -1)
        noise = torch.randn(recipe["samples"], 1, generator=torch.Generator().manual_seed(recipe["noise_seed"] + position))
        for j, k in enumerate(bank["train_kappas"]):
            predicted = teacher.sample(obs, k, noise=noise)[:, 0].numpy()
            target = bank["targets"][position * 4 + j].numpy()
            rows.append({"position": position, "kappa": k, "ks": empirical_ks(predicted, target)})
    result = {"rows": rows, "worst_ks": max(row["ks"] for row in rows), "new_environment_steps": 0,
              "diagnostic_only": True, "teacher_qualified": False}
    save_json(folder / "results.json", result)
    print(json.dumps({"conditions": len(rows), "worst_ks": result["worst_ks"]}), flush=True)


if __name__ == "__main__":
    main()
