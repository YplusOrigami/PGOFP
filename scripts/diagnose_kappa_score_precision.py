#!/usr/bin/env python3
"""Same pools and weights: isolate float32 versus float64 scorer arithmetic."""

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch

from rlharness.algorithms.best_of_kappa import best_of_kappa
from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import empirical_ks, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import file_hash, load_dataset
from rlharness.experiments.kappa_mujoco_fqe import load_reference


def main():
    torch.set_num_threads(1)
    root = Path("outputs/validation/kappa_mujoco_phase2/mean_distillation17")
    protocol = json.loads((root / "protocol.json").read_text())
    scorer = load_actor_scorer(root)[0]
    precise = copy.deepcopy(scorer.base.network).double()
    arrays, data, norm = load_dataset(root / "data.npz")
    reference = load_reference(root, protocol)
    indices = np.random.default_rng(12017).choice(data["splits"]["validation"], 16, replace=False)
    rows = []
    with torch.no_grad():
        for i, index in enumerate(indices):
            obs = torch.as_tensor(arrays["obs"][index:index + 1]).expand(8192, -1)
            g = torch.Generator().manual_seed(13017 + i)
            pool = reference.sample(obs, 8, g)
            score32 = scorer.min_q(obs, pool)
            a, b = precise(norm.normalize(obs).double(), scorer.base.action_features(obs, pool).double())
            score64 = (a + b) / 2
            rng_state = g.get_state()
            labels32, _ = best_of_kappa(pool, score32, [1, 2, 4, 8], g)
            g.set_state(rng_state)
            labels64, _ = best_of_kappa(pool, score64, [1, 2, 4, 8], g)
            for j, k in enumerate([1, 2, 4, 8]):
                action_ks = empirical_ks(labels32[:, j, 0].numpy(), labels64[:, j, 0].numpy())
                q32 = scorer.min_q(obs, labels32[:, j]).numpy()
                q64 = scorer.min_q(obs, labels64[:, j]).numpy()
                rows.append({"index": int(index), "kappa": k, "action_ks": action_ks,
                             "original_score_ks": empirical_ks(q32, q64),
                             "same_pool_selection_disagreement": float((labels32[:, j] != labels64[:, j]).float().mean())})
    result = {"motivation": "check whether smooth double-precision Q features represent a materially different teacher from original float32 scoring",
              "diagnostic_only": True, "rows": rows, "new_environment_steps": 0,
              "source_sha256": file_hash(Path(__file__))}
    out = root.parent / "fm_improvements17/scorer_precision_diagnostic.json"
    save_json(out, result)
    print(json.dumps(sorted(rows, key=lambda row: max(row['action_ks'], row['original_score_ks']), reverse=True)[:5]), flush=True)


if __name__ == "__main__":
    main()
