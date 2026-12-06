#!/usr/bin/env python3
"""Numerical scalar-teacher ceiling; a diagnostic, never a replacement FM qualification."""

import json
from pathlib import Path

import torch
from improve_kappa_fm import DATA, ROOT

from rlharness.experiments.kappa_contextual_run import save_json
from rlharness.experiments.kappa_mujoco_actor import distribution_validation, load_actor_scorer
from rlharness.experiments.kappa_mujoco_data import file_hash


class GridTeacher:
    def __init__(self, network, points=4097):
        self.network = network
        self.grid = torch.linspace(-4.5, 4.5, points)
        boundaries = (self.grid[:-1].double() + self.grid[1:].double()) / 2
        cdf = .5 * (1 + torch.erf(boundaries / (2 ** .5)))
        self.mass = torch.diff(torch.cat([cdf.new_zeros(1), cdf, cdf.new_ones(1)]))
        self.cache = {}

    @torch.no_grad()
    def sample(self, obs, kappa, generator=None, *, noise=None):
        if not torch.equal(obs, obs[:1].expand_as(obs)):
            raise ValueError("diagnostic evaluates one condition per batch")
        key = tuple(obs[0].tolist())
        if key not in self.cache:
            q1, q2 = self.network(obs[:1], self.grid[None, :, None])
            score = ((q1 + q2) / 2)[0]
            _, group = torch.unique(score, sorted=True, return_inverse=True)
            grouped_mass = self.mass.new_zeros(int(group.max()) + 1).scatter_add_(0, group, self.mass)
            self.cache[key] = group, grouped_mass
        group, mass = self.cache[key]
        upper = mass.cumsum(0)
        lower = upper - mass
        # Exact integer Best-of-kappa probability per score atom, including random ties.
        factor = (upper.pow(kappa) - lower.clamp_min(0).pow(kappa)) / mass
        weights = self.mass * factor[group]
        cumulative = (weights / weights.sum()).cumsum(0)
        cumulative[-1] = 1
        if noise is None:
            noise = torch.randn(len(obs), 1, generator=generator)
        u = .5 * (1 + torch.erf(noise[:, 0].double() / (2 ** .5)))
        index = torch.searchsorted(cumulative, u).clamp_max(len(self.grid) - 1)
        return self.grid[index, None].tanh()


def main():
    torch.set_num_threads(1)
    ROOT.mkdir(exist_ok=True)
    critic, _, _ = load_actor_scorer(DATA)
    oracle = GridTeacher(critic.base.network)
    distribution = distribution_validation(oracle, DATA, samples=8192, states=16)
    result = {"diagnostic_only": True,
              "motivation": "separate conditional-network fitting failure from inability to represent the scalar target",
              "method": "4097 fixed residual bins, known Gaussian reference bin masses, exact score-atom probabilities with ties",
              "distribution": distribution, "new_environment_steps": 0,
              "not_an_fm_or_student_acceptance": True, "source_sha256": file_hash(Path(__file__))}
    save_json(ROOT / "grid_teacher_diagnostic.json", result)
    print(json.dumps({"worst_ks": distribution["worst_error"], "passed_numerical_ceiling": distribution["passed"]}))


if __name__ == "__main__":
    main()
