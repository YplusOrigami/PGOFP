#!/usr/bin/env python3
"""Numerically decode the frozen rank features to separate feature error from fitting."""

import json
import math
import shutil

import torch
from improve_kappa_fm import DATA, ROOT, SOURCES, now, spec_for

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_fm_improvements import FeatureFlow
from rlharness.experiments.kappa_mujoco_actor import distribution_validation, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import file_hash


class RankFeatureDecoder:
    def __init__(self, points, network):
        spec = {**spec_for("step06_rank_resolution"), "curve_points": points, "hidden": [8]}
        self.encoder = FeatureFlow(spec, network)
        self.query = torch.linspace(-3.8, 3.8, points, dtype=torch.double)
        self.grid = torch.linspace(-4.5, 4.5, 4097, dtype=torch.double)
        boundaries = (self.grid[:-1] + self.grid[1:]) / 2
        self.edges = torch.cat([boundaries.new_zeros(1), .5 * (1 + torch.erf(boundaries / math.sqrt(2))), boundaries.new_ones(1)])
        self.mass = self.edges.diff()
        self.cache = {}

    @torch.no_grad()
    def sample(self, obs, kappa, generator=None, *, noise=None):
        if not torch.equal(obs, obs[:1].expand_as(obs)):
            raise ValueError("information diagnostic evaluates one fixed state per batch")
        key = tuple(obs[0].tolist())
        if key not in self.cache:
            rank = (self.encoder.features(obs[:1])[0].double() + 1) / 2
            lower = (torch.searchsorted(self.query, self.grid) - 1).clamp(0, len(self.query) - 2)
            fraction = ((self.grid - self.query[lower]) / (self.query[lower + 1] - self.query[lower])).clamp(0, 1)
            self.cache[key] = torch.lerp(rank[lower], rank[lower + 1], fraction).clamp_min(1e-12)
        weights = self.mass * self.cache[key].pow(kappa - 1)
        weights = weights / weights.sum()
        cumulative = torch.cat([weights.new_zeros(1), weights.cumsum(0)])
        cumulative[-1] = 1
        if noise is None:
            noise = torch.randn(len(obs), 1, generator=generator)
        u = .5 * (1 + torch.erf(noise[:, 0].double() / math.sqrt(2)))
        index = (torch.searchsorted(cumulative, u, right=True) - 1).clamp(0, len(weights) - 1)
        fraction = (u - cumulative[index]) / weights[index]
        reference_u = self.edges[index] + fraction * self.mass[index]
        eps = math.sqrt(2) * torch.erfinv(2 * reference_u.clamp(1e-12, 1 - 1e-12) - 1)
        return eps[:, None].float().tanh()


def main():
    torch.set_num_threads(1)
    folder = ROOT / "rank_feature_information_diagnostic"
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
    sources = SOURCES + ["scripts/diagnose_kappa_rank_features.py"]
    p = {"motivation": "decode rank features by fixed quadrature with no trained neural generator; distinguish representation resolution/smoothing from network optimization",
         "time": now(), "query_points": [129, 513], "rank_key_points": 2049, "relative_temperature": .003,
         "decoder": "linear rank interpolation to 4097 action nodes, Gaussian-mass weighted rank^(kappa-1), continuous inverse in reference-CDF coordinates",
         "diagnostic_only": True, "not_an_FM_or_student_qualification": True, "new_environment_steps": 0,
         "inputs": {str(DATA / f): file_hash(DATA / f) for f in ["protocol.json", "data.npz", "data.pt", "reference.pt"]},
         "sources": {f: file_hash(f) for f in sources}}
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
    network = load_actor_scorer(DATA)[0].base.network
    rows = []
    for points in p["query_points"]:
        actor = RankFeatureDecoder(points, network)
        distribution = distribution_validation(actor, DATA, samples=8192, states=16)
        row = {"points": points, "distribution": distribution}
        rows.append(row)
        save_json(folder / "progress.json", {"rows": rows})
        print("rank feature decoder", points, distribution["worst_error"], flush=True)
    save_json(folder / "results.json", {"rows": rows, "new_environment_steps": 0,
              "diagnostic_only": True, "not_an_FM_or_student_qualification": True})


if __name__ == "__main__":
    main()
