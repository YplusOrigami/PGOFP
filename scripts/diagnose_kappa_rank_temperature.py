#!/usr/bin/env python3
"""Isolate the soft-rank bias while keeping the continuous numerical decoder fixed."""

import json
import shutil

import torch
from diagnose_kappa_rank_features import RankFeatureDecoder
from improve_kappa_fm import DATA, ROOT, SOURCES, now

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import distribution_validation, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import file_hash


def main():
    torch.set_num_threads(1)
    folder = ROOT / "rank_temperature_diagnostic"
    folder.mkdir(exist_ok=True)
    path = folder / "preregistered.json"
    if path.exists() and (folder / "results.json").exists():
        previous = json.loads(path.read_text())
        for source, sha in previous["inputs"].items():
            assert file_hash(source) == sha
        for source, sha in previous["sources"].items():
            assert file_hash(folder / "source_snapshot" / source) == sha
        print((folder / "results.json").read_text())
        return
    sources = SOURCES + ["scripts/diagnose_kappa_rank_features.py", "scripts/diagnose_kappa_rank_temperature.py"]
    inputs = [DATA / f for f in ["protocol.json", "data.npz", "data.pt", "reference.pt"]]
    inputs.append(ROOT / "rank_feature_information_diagnostic/results.json")
    p = {"time": now(), "change": "relative rank temperature .003 -> .0003", "points": [129, 513],
         "motivation": "numerical decoding is near the gate and increasing query resolution barely changes error; isolate smoothing bias",
         "rank_key_points": 2049, "relative_temperature": .0003, "samples": 8192, "states": 16,
         "diagnostic_only": True, "not_neural_FM_or_student_qualification": True, "new_environment_steps": 0,
         "inputs": {str(f): file_hash(f) for f in inputs}, "sources": {f: file_hash(f) for f in sources}}
    path = folder / "preregistered.json"
    if path.exists():
        previous = json.loads(path.read_text())
        p["time"] = previous["time"]
        assert p == previous
    else:
        save_json(path, p)
        for source in sources:
            destination = folder / "source_snapshot" / source
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    if (folder / "results.json").exists():
        print((folder / "results.json").read_text())
        return
    network = load_actor_scorer(DATA)[0].base.network
    rows = []
    for points in p["points"]:
        model = RankFeatureDecoder(points, network)
        model.encoder.spec["rank_temperature"] = p["relative_temperature"]
        distribution = distribution_validation(model, DATA, samples=8192, states=16)
        rows.append({"points": points, "distribution": distribution})
        print("temperature .0003", points, distribution["worst_error"], flush=True)
    save_json(folder / "results.json", {"rows": rows, "diagnostic_only": True, "new_environment_steps": 0,
              "not_neural_FM_or_student_qualification": True})


if __name__ == "__main__":
    main()
