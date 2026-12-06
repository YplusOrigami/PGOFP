#!/usr/bin/env python3
"""Whole-policy CPU cost, including frozen PPO/Q feature encoding; no rollouts."""

import json
import sys
from pathlib import Path
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch
from improve_kappa_fm import DATA, ROOT

from rlharness.algorithms.best_of_kappa import best_of_kappa
from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_fm_improvements import load_feature_flow
from rlharness.experiments.kappa_mujoco_actor import load_actor_scorer, load_generator
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw


def main():
    torch.set_num_threads(1)
    protocol = json.loads((DATA / "protocol.json").read_text())
    reference = load_reference(DATA, protocol)
    scorer = load_actor_scorer(DATA)[0]
    original, original_norm, _ = load_generator(DATA / "fm/best.pt")
    capacity, capacity_norm, _ = load_feature_flow(ROOT / "step09_capacity/best.pt")
    bank = torch.load(DATA / "label_bank.pt", map_location="cpu", weights_only=False)
    raw = bank["obs_raw"][[0, 123, 456]]

    def direct(obs, generator):
        candidates = reference.sample(obs, 4, generator)
        return best_of_kappa(candidates, scorer.min_q(obs, candidates), [4], generator)[0][:, 0]

    actors = {
        "native_ppo": lambda obs, g: reference.sample(obs, 1, g)[:, 0],
        "direct_best4_mean": direct,
        "initial_fm_unqualified": lambda obs, g: sample_generator_raw(original, original_norm, obs, 4, g, reference=reference),
        "capacity_fm_unqualified": lambda obs, g: sample_generator_raw(capacity, capacity_norm, obs, 4, g, reference=reference),
    }
    rows = []
    with torch.no_grad():
        for name, actor in actors.items():
            g = torch.Generator().manual_seed(49017)
            for i in range(15):
                actor(raw[i % 3:i % 3 + 1], g)
            timing = []
            for i in range(150):
                obs = raw[i % 3:i % 3 + 1]
                start = perf_counter_ns()
                output = actor(obs, g)
                timing.append((perf_counter_ns() - start) / 1e6)
                assert output.shape == (1, 1) and torch.isfinite(output).all()
            rows.append({"policy": name, "median_ms": float(np.median(timing)),
                         "p95_ms": float(np.quantile(timing, .95)), "timings_ms": timing})
            print(name, rows[-1]["median_ms"], rows[-1]["p95_ms"], flush=True)
    result = {"motivation": "measure the real cost of Q-curve conditioning rather than reporting velocity-network NFEs alone",
              "diagnostic_only": True, "device": "cpu", "torch_threads": 1, "kappa": 4, "batch_size": 1,
              "warmup_calls": 15, "timed_calls_per_policy": 150, "train_state_indices": bank["indices"][[0, 123, 456]].tolist(),
              "includes": ["PPO", "Q features when used", "64 velocity evaluations for FM", "residual decoding"],
              "excludes": ["environment steps", "offline label generation"], "rows": rows,
              "checkpoints": {str(p): file_hash(p) for p in [DATA / "fm/best.pt", ROOT / "step09_capacity/best.pt"]},
              "new_environment_steps": 0, "source_sha256": file_hash(Path(__file__)),
              "limitation": "concurrent CPU development workload; diagnostic only, not a deployment benchmark"}
    save_json(ROOT / "whole_policy_latency_diagnostic.json", result)


if __name__ == "__main__":
    main()
