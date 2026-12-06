#!/usr/bin/env python3
"""Training-only overfit diagnostic; never qualifies the multi-condition teacher."""

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch

from rlharness.algorithms.best_of_kappa import best_of_kappa
from rlharness.algorithms.best_of_kappa.coupling import ScalarGaussianQuantileBank
from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_fm_improvements import FeatureFlow
from rlharness.experiments.kappa_mujoco_actor import empirical_ks, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_mujoco_fqe import load_reference
from rlharness.experiments.kappa_reference_coordinates import sample_generator_raw
from rlharness.utils.normalization import NormSnapshot


def main():
    torch.set_num_threads(1)
    data = Path("outputs/validation/kappa_mujoco_phase2/mean_distillation17")
    folder = data.parent / "fm_improvements17/single_condition_diagnostic"
    folder.mkdir(exist_ok=True)
    bank_path = data / "label_bank.pt"
    protocol = json.loads((data / "protocol.json").read_text())
    state = torch.load(bank_path, map_location="cpu", weights_only=False)
    spec = {"obs_dim": 9, "hidden": [128, 128, 128], "feature_mode": "state",
            "kappa_features": "log_scale", "anchor": True, "initialization_seed": 17017}
    p = {"motivation": "remove conditional variation to isolate FM learnability from conditional-network capacity",
         "training_only": True, "bank_position": 0, "train_index": int(state["indices"][0]), "kappa": 8,
         "steps": 5000, "batch": 2048, "lr": .0003, "noise_seed": 18017, "spec": spec,
         "label_bank_sha256": file_hash(bank_path), "source_sha256": file_hash(Path(__file__)),
         "original_distribution_gate_unchanged": True}
    path = folder / "preregistered.json"
    if path.exists() and json.loads(path.read_text()) != p:
        raise ValueError("single-condition diagnostic recipe changed")
    save_json(path, p)
    shutil.copy2(__file__, folder / "source_snapshot.py")
    if (folder / "results.json").exists():
        print((folder / "results.json").read_text())
        return
    actor = FeatureFlow(spec)
    norm = NormSnapshot(**state["norm"])
    raw = state["obs_raw"][:1]
    obs = norm.normalize(raw).expand(2048, -1)
    bank = ScalarGaussianQuantileBank(state["targets"][3:4])
    groups = torch.zeros(2048, dtype=torch.long)
    g = torch.Generator().manual_seed(p["noise_seed"])
    optimizer = torch.optim.Adam(actor.flow.parameters(), lr=p["lr"])
    fixed_noise = torch.randn(8192, 1, generator=torch.Generator().manual_seed(44017))
    held = norm.normalize(raw).expand(len(fixed_noise), -1)
    history = []
    for step in range(1, p["steps"] + 1):
        noise = torch.randn(2048, 1, generator=g)
        target = bank.couple(noise, groups)
        loss = actor.flow.loss(obs, 8, target, g, noise=noise)[0]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.flow.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        if step % 1000 == 0:
            with torch.no_grad():
                output = actor.sample(held, 8, noise=fixed_noise)
            row = {"step": step, "fm_loss": float(loss.detach()),
                   "training_bank_ks": empirical_ks(output[:, 0].numpy(), bank.targets[0].numpy())}
            history.append(row)
            print(json.dumps(row), flush=True)
    reference = load_reference(data, protocol)
    scorer = load_actor_scorer(data)[0]
    with torch.no_grad():
        batch = raw.expand(len(fixed_noise), -1)
        pool_g = torch.Generator().manual_seed(45017)
        pool = reference.sample(batch, 8, pool_g)
        label = best_of_kappa(pool, scorer.min_q(batch, pool), [8], pool_g)[0][:, 0]
        generated = sample_generator_raw(actor, norm, batch, 8, noise=fixed_noise, reference=reference)
        action_ks = empirical_ks(generated[:, 0].numpy(), label[:, 0].numpy())
        score_ks = empirical_ks(scorer.min_q(batch, generated).numpy(), scorer.min_q(batch, label).numpy())
    result = {"diagnostic_only": True, "history": history, "independent_same_training_state_action_ks": action_ks,
              "independent_same_training_state_score_ks": score_ks, "new_environment_steps": 0,
              "multi_condition_teacher_qualified": False, "final_test_used": False}
    torch.save({"actor": actor.state_dict(), "spec": spec, "norm": norm.__dict__}, folder / "last.pt")
    save_json(folder / "results.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
