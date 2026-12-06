#!/usr/bin/env python3
"""Training-only 2×2 diagnostic: separate state and strength variation."""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch
from improve_kappa_fm import DATA, ROOT, SOURCES, now, spec_for

from rlharness.algorithms.best_of_kappa import best_of_kappa
from rlharness.algorithms.best_of_kappa.coupling import ScalarGaussianQuantileBank
from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_fm_improvements import FeatureFlow
from rlharness.experiments.kappa_mujoco_actor import empirical_ks, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw
from rlharness.utils.normalization import NormSnapshot


def run(states, levels, bank_state, scorer, reference):
    name = f"states{states}_kappas{len(levels)}"
    folder = ROOT / "condition_axes_diagnostic" / name
    folder.mkdir(parents=True, exist_ok=True)
    spec = {**spec_for("step06_rank_resolution"), "name": name, "endpoint_weight": 0, "steps": 5000}
    files = SOURCES + [str(Path(__file__).relative_to(Path.cwd()))]
    recipe = {"change": f"{states}个训练状态×κ{levels}",
              "motivation": "单条件可学后分拆状态与κ变化；固定5k更新与batch2048，诊断条件复杂度及每条件曝光的共同影响",
              "diagnostic_only": True, "states": states, "kappas": levels, "spec": spec,
              "inputs": {str(DATA / f): file_hash(DATA / f) for f in ["label_bank.pt", "protocol.json", "reference.pt"]},
              "sources": {f: file_hash(f) for f in files}}
    path = folder / "preregistered.json"
    if path.exists():
        previous = json.loads(path.read_text())
        previous.pop("time")
        if previous != recipe:
            raise ValueError("condition-axis recipe changed")
    else:
        save_json(path, {**recipe, "time": now()})
        for source in files:
            dest = folder / "source_snapshot" / source
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
    if (folder / "results.json").exists():
        return json.loads((folder / "results.json").read_text())
    model = FeatureFlow(spec, scorer.base.network)
    norm = NormSnapshot(**bank_state["norm"])
    raw = bank_state["obs_raw"][:states]
    with torch.no_grad():
        features = torch.cat([model.features(norm.normalize(chunk)) for chunk in raw.split(8)])
    bank = ScalarGaussianQuantileBank(bank_state["targets"])
    levels_tensor = torch.tensor(levels, dtype=torch.float32)
    original_k = torch.tensor([bank_state["train_kappas"].index(k) for k in levels])
    optimizer = torch.optim.Adam(model.flow.parameters(), lr=.0003)
    g = torch.Generator().manual_seed(18017)
    noise_per_condition = 64 // len(levels)
    for step in range(1, 5001):
        si = torch.randint(states, (32,), generator=g).repeat_interleave(64)
        ki = torch.arange(len(levels)).repeat_interleave(noise_per_condition).repeat(32)
        noise = torch.randn(2048, 1, generator=g)
        targets = bank.couple(noise, si * 4 + original_k[ki])
        targets = torch.where((levels_tensor[ki] == 1)[:, None], noise.tanh(), targets)
        loss = model.flow.loss(features[si], levels_tensor[ki], targets, g, noise=noise)[0]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.flow.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        if step % 1000 == 0:
            print(name, step, float(loss.detach()), flush=True)
    rows = []
    positions = [0] if states == 1 else [0, 8, 16, 24]
    evaluation_k = [8] if len(levels) == 1 else [1, 2, 3, 4, 6, 8]
    with torch.no_grad():
        for position in positions:
            batch = raw[position:position + 1].expand(8192, -1)
            pool_g = torch.Generator().manual_seed(46017 + position)
            pool = reference.sample(batch, 8, pool_g)
            labels = best_of_kappa(pool, scorer.min_q(batch, pool), evaluation_k, pool_g)[0]
            noise = torch.randn(8192, 1, generator=torch.Generator().manual_seed(47017 + position))
            for j, k in enumerate(evaluation_k):
                generated = sample_generator_raw(model, norm, batch, k, noise=noise, reference=reference)
                label = labels[:, j]
                rows.append({"train_index": int(bank_state["indices"][position]), "kappa": k,
                             "trained_kappa": k in levels,
                             "action_ks": empirical_ks(generated[:, 0].numpy(), label[:, 0].numpy()),
                             "score_ks": empirical_ks(scorer.min_q(batch, generated).numpy(), scorer.min_q(batch, label).numpy())})
    result = {"change": recipe["change"], "motivation": recipe["motivation"], "states": states,
              "kappas": levels, "rows": rows, "new_environment_steps": 0, "diagnostic_only": True,
              "worst_seen_kappa_ks": max(max(row["action_ks"], row["score_ks"]) for row in rows if row["trained_kappa"]),
              "worst_all_kappa_ks": max(max(row["action_ks"], row["score_ks"]) for row in rows),
              "teacher_qualified": False, "steps": 5000, "final_test_used": False}
    torch.save({"kind": "feature_flow.v1", "actor": model.state_dict(), "spec": spec, "norm": norm.__dict__,
                "diagnostic_only": True, "actor_coordinates": "ppo_residual"}, folder / "last.pt")
    save_json(folder / "results.json", result)
    print(name, "worst seen/all", result["worst_seen_kappa_ks"], result["worst_all_kappa_ks"], flush=True)
    return result


def main():
    torch.set_num_threads(1)
    bank = torch.load(DATA / "label_bank.pt", map_location="cpu", weights_only=False)
    scorer = load_actor_scorer(DATA)[0]
    protocol = json.loads((DATA / "protocol.json").read_text())
    reference = load_reference(DATA, protocol)
    results = [run(n, kappas, bank, scorer, reference)
               for n, kappas in [(1, [8]), (1, [1, 2, 4, 8]), (32, [8]), (32, [1, 2, 4, 8])]]
    save_json(ROOT / "condition_axes_diagnostic/results.json", {"experiments": results, "diagnostic_only": True,
              "new_environment_steps": 0, "limitation": "fixed total updates changes exposure per condition; not an independent capacity causal proof"})


if __name__ == "__main__":
    main()
