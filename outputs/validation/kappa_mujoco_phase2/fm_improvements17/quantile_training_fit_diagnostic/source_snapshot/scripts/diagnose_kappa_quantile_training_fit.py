#!/usr/bin/env python3
"""Reconstruct the monotone control's latent CDF on every training condition."""

import json
import math
import shutil

import torch
from improve_kappa_fm import DATA, ROOT, now

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_data import file_hash
from rlharness.experiments.kappa_quantile_flow import load_quantile_flow


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    checkpoint = ROOT / "alternative_quantile12/best.pt"
    folder = ROOT / "quantile_training_fit_diagnostic"
    folder.mkdir(exist_ok=True)
    sources = ["scripts/diagnose_kappa_quantile_training_fit.py", "src/rlharness/experiments/kappa_quantile_flow.py",
               "src/rlharness/experiments/kappa_fm_improvements.py"]
    p = {"time": now(), "motivation": "check all 512x4 training conditions to distinguish training underfit from unseen-state generalization",
         "method": "invert the monotone knot table; compare Gaussian source CDF against empirical label CDF on both sides of ties, including clipping atoms",
         "limitation": "reconstructed real-arithmetic spline; floating-point sampling can differ by roundoff; no extra source sampling",
         "diagnostic_only": True, "new_environment_steps": 0,
         "inputs": {str(f): file_hash(f) for f in [checkpoint, DATA / "label_bank.pt"]},
         "sources": {f: file_hash(f) for f in sources}}
    path = folder / "preregistered.json"
    if path.exists():
        old = json.loads(path.read_text())
        p["time"] = old["time"]
        assert p == old
    else:
        save_json(path, p)
        for source in sources:
            destination = folder / "source_snapshot" / source
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    if (folder / "results.json").exists():
        print((folder / "results.json").read_text())
        return
    model, norm, _ = load_quantile_flow(checkpoint)
    bank = torch.load(DATA / "label_bank.pt", map_location="cpu", weights_only=False)
    features = torch.cat([model.features(norm.normalize(chunk)) for chunk in bank["obs_raw"].split(8)])
    levels = torch.tensor(bank["train_kappas"], dtype=torch.float32)
    si = torch.arange(len(features)).repeat_interleave(len(levels))
    ki = torch.arange(len(levels)).repeat(len(features))
    condition = model.flow.condition(features[si], levels[ki])
    source = model.net.source_knots.double()
    target_knots = source + model.net.residual_knots(condition)
    observations = torch.atanh(bank["targets"].clamp(-.999, .999)).double()
    limit = float(torch.atanh(torch.tensor(.999)))
    errors = []
    for offset in range(0, len(condition), 16):
        y = observations[offset:offset + 16].contiguous()
        knots = target_knots[offset:offset + 16].contiguous()
        lower = (torch.searchsorted(knots, y) - 1).clamp(0, len(source) - 2)
        left = torch.gather(knots, 1, lower)
        right = torch.gather(knots, 1, lower + 1)
        recovered = source[lower] + (y - left) / (right - left) * (source[lower + 1] - source[lower])
        cdf = .5 * (1 + torch.erf(recovered / math.sqrt(2)))
        f_left = torch.where(y <= -limit, torch.zeros_like(cdf), cdf)
        f_right = torch.where(y >= limit, torch.ones_like(cdf), cdf)
        empirical_left = torch.searchsorted(y, y, right=False) / y.shape[-1]
        empirical_right = torch.searchsorted(y, y, right=True) / y.shape[-1]
        error = torch.maximum((f_left - empirical_left).abs(), (f_right - empirical_right).abs()).amax(-1)
        errors.extend(error.tolist())
    error = torch.tensor(errors).reshape(len(features), len(levels))
    rows = [{"kappa": float(k), "median": float(error[:, i].median()), "p95": float(error[:, i].quantile(.95)),
             "worst": float(error[:, i].max())} for i, k in enumerate(levels)]
    save_json(folder / "results.json", {"rows": rows, "all_condition_ks": error.tolist(),
              "diagnostic_only": True, "new_environment_steps": 0, "teacher_qualified": False})
    print(json.dumps(rows), flush=True)


if __name__ == "__main__":
    main()
