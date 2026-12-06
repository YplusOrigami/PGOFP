"""Controlled conditional-FM improvements without changing historical experiments."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from torch import nn

from ..algorithms.best_of_kappa import ConditionalFlow
from ..algorithms.best_of_kappa.coupling import ScalarGaussianQuantileBank
from ..networks.critics import TwinQ
from ..utils.normalization import NormSnapshot
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_affine_fm import AffineFMNet
from .kappa_contextual_run import save_json
from .kappa_film_net import FiLMTimeNet
from .kappa_mujoco_actor import distribution_validation, load_actor_scorer
from .kappa_mujoco_data import file_hash
from .kappa_student_loss import transport_density_weights


class AnchoredNet(nn.Module):
    """Known κ=1 identity, with a differentiable strength gate at the boundary."""

    def __init__(self, inner, feature_dim, kappa_max=8):
        super().__init__()
        self.inner, self.feature_dim, self.kappa_max = inner, feature_dim, kappa_max

    def forward(self, z, r, t, condition):
        log_kappa = condition[:, self.feature_dim:self.feature_dim + 1] * math.log(self.kappa_max)
        return -torch.expm1(-log_kappa) * self.inner(z, r, t, condition)

    def one_step(self, noise, condition):
        zeros = noise.new_zeros(len(noise), 1)
        return noise - self(noise, zeros, zeros + 1, condition)


class FeatureFlow(nn.Module):
    """State-only or frozen-Q-feature conditioning; external state dimension stays nine.

    The feature bank is cached during training. Inference deduplication is only
    used under no_grad, so transport state Jacobians retain their true chain rule.
    """

    def __init__(self, spec, score_network=None):
        super().__init__()
        self.spec = dict(spec)
        self.obs_dim, self.action_dim = spec["obs_dim"], 1
        self.feature_mode = spec.get("feature_mode", "state")
        if self.feature_mode in ("q_curve", "q_state"):
            self.score_network = freeze(TwinQ(self.obs_dim, 1, [256, 256], layer_norm=True).double())
            if score_network is not None:
                self.score_network.load_state_dict(score_network.state_dict())
            self.score_network.eval()
        elif self.feature_mode != "state":
            raise ValueError("unknown feature mode")
        feature_dim = (spec.get("curve_points", 129) if self.feature_mode == "q_curve"
                       else self.obs_dim + 512 if self.feature_mode == "q_state" else self.obs_dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.get("initialization_seed", 17017))
            self.flow = ConditionalFlow(feature_dim, 1, hidden=spec.get("hidden", [128, 128, 128]),
                                        kappa_features=spec.get("kappa_features", "log_scale"),
                                        method=spec.get("method", "flow_matching"), ode_steps=32,
                                        kappa_max=8, fm_time_sampling="endpoint_mixture")
            architecture = spec.get("condition_arch", "concat")
            if architecture == "film":
                self.flow.net = FiLMTimeNet(1, self.flow.net.cond_dim,
                                            hidden=spec.get("hidden", [128, 128, 128]),
                                            condition_hidden=spec.get("condition_hidden", 164))
            elif architecture != "concat":
                raise ValueError("unknown conditioning architecture")
        if spec.get("anchor", False):
            self.flow.net = AnchoredNet(self.flow.net, feature_dim)
        if spec.get("affine_precondition", False):
            if self.feature_mode != "q_curve" or spec.get("curve_transform") != "soft_rank" or self.method != "flow_matching":
                raise ValueError("affine FM requires Gaussian-weighted score-rank curve features")
            self.flow.net = AffineFMNet(self.flow.net, feature_dim)

    @property
    def method(self):
        return self.flow.method

    @property
    def ode_steps(self):
        return self.flow.ode_steps

    @property
    def net(self):
        return self.flow.net

    def features(self, obs):
        if self.feature_mode == "state":
            return obs
        if not torch.is_grad_enabled():
            unique, inverse = torch.unique(obs, dim=0, return_inverse=True)
            return self._features(unique)[inverse]
        return self._features(obs)

    def _features(self, obs):
        x = obs.double()
        if self.feature_mode == "q_curve":
            grid = torch.linspace(-3.8, 3.8, self.spec.get("curve_points", 129), device=x.device, dtype=x.dtype)
            actions = grid[None, :, None].expand(len(x), -1, 1)
            first, second = self.score_network(x, actions)
            score = (first + second) / 2
            if self.spec.get("curve_transform") == "soft_rank":
                key_grid = torch.linspace(-3.8, 3.8, self.spec.get("rank_points", len(grid)),
                                          device=x.device, dtype=x.dtype)
                if len(key_grid) == len(grid):
                    key_score = score
                else:
                    qa, qb = self.score_network(x, key_grid[None, :, None].expand(len(x), -1, 1))
                    key_score = (qa + qb) / 2
                boundaries = (key_grid[:-1] + key_grid[1:]) / 2
                cdf = .5 * (1 + torch.erf(boundaries / math.sqrt(2)))
                mass = torch.diff(torch.cat([cdf.new_zeros(1), cdf, cdf.new_ones(1)]))
                mean = (key_score * mass).sum(-1, keepdim=True)
                scale = ((key_score - mean).square() * mass).sum(-1, keepdim=True).sqrt()
                temperature = (self.spec.get("rank_temperature", .03) * scale).clamp_min(1e-6)
                differences = (score[:, :, None] - key_score[:, None, :]) / temperature[:, :, None]
                rank = (differences.sigmoid() * mass[None, None, :]).sum(-1)
                return (2 * rank - 1).to(obs.dtype)
            centered = score - score[:, len(grid) // 2:len(grid) // 2 + 1]
            return (centered / centered.abs().amax(-1, keepdim=True).clamp_min(1e-4)).to(obs.dtype)
        inputs = torch.cat([x, x.new_zeros(len(x), 1)], -1)
        first = self.score_network.q1.body(inputs)
        second = self.score_network.q2.body(inputs)
        return torch.cat([obs, first.to(obs.dtype), second.to(obs.dtype)], -1)

    def condition(self, obs, kappa):
        return self.flow.condition(self.features(obs), kappa)

    @torch.no_grad()
    def sample(self, obs, kappa, generator=None, *, noise=None):
        return self.flow.sample(self.features(obs), kappa, generator, noise=noise)

    def latent(self, obs, kappa, noise):
        return self.net.one_step(noise, self.condition(obs, kappa))


def load_feature_flow(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("kind") != "feature_flow.v1":
        raise ValueError("feature-flow checkpoint required")
    actor = FeatureFlow(state["spec"])
    actor.load_state_dict(state["actor"])
    actor.eval()
    return actor, NormSnapshot(**state["norm"]), state


def latent_endpoint(flow, features, kappa, noise):
    condition = flow.condition(features, kappa)
    x = noise
    zero = torch.zeros_like(noise)
    dt = 1 / flow.ode_steps
    for i in range(flow.ode_steps):
        t = torch.full_like(noise, i * dt)
        velocity = flow.net(x, zero, t, condition)
        following = flow.net(x + dt * velocity, zero, t + dt, condition)
        x = x + .5 * dt * (velocity + following)
    return x


def weighted_fm_loss(flow, features, kappa, targets, noise, weights, generator):
    """Same FM path and time RNG; teacher-density weights emphasize CDF accuracy."""
    condition = flow.condition(features.detach(), kappa).detach()
    y = torch.atanh(targets.detach().clamp(-1 + flow.atanh_eps, 1 - flow.atanh_eps))
    t = torch.rand(len(y), 1, generator=generator, device=y.device)
    if flow.fm_time_sampling == "endpoint_mixture":
        focused = torch.rand(len(y), 1, generator=generator, device=y.device) < flow.fm_endpoint_fraction
        t = torch.where(focused, t.pow(1 / flow.fm_endpoint_power), t)
    x = (1 - t) * noise.detach() + t * y
    error = flow.net(x, torch.zeros_like(t), t, condition) - (y - noise.detach())
    return (weights.detach() * error.square()).mean()


def fit_feature_fm(data_root, folder, spec):
    data_root, folder = Path(data_root), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    bank_path = data_root / "label_bank.pt"
    state = torch.load(bank_path, map_location="cpu", weights_only=False)
    norm = NormSnapshot(**state["norm"])
    score_network = None
    if spec.get("feature_mode", "state") != "state":
        score_network = load_actor_scorer(data_root)[0].base.network
    actor = FeatureFlow(spec, score_network)
    ema = freeze(copy.deepcopy(actor))
    with torch.no_grad():
        observations = norm.normalize(state["obs_raw"])
        features = torch.cat([actor.features(chunk) for chunk in observations.split(8)])
    bank = ScalarGaussianQuantileBank(state["targets"])
    levels = torch.tensor(state["train_kappas"], dtype=torch.float32)
    opt = torch.optim.Adam(actor.flow.parameters(), lr=spec.get("lr", .0003))
    g = torch.Generator().manual_seed(18017)
    endpoint_g = torch.Generator().manual_seed(28017)
    density = None
    if spec.get("endpoint_weight", 0) or spec.get("density_weighted_fm", False):
        latent = torch.atanh(bank.targets.clamp(-.999, .999))
        density = transport_density_weights(latent[..., None], window=32)[..., 0]
    best, start, history = float("inf"), 0, []
    last_path = folder / "last.pt"
    if spec.get("affine_precondition", False) and not last_path.exists():
        save_json(folder / "initial_diagnostic.json", {
            "distribution": distribution_validation(actor, data_root, samples=1024, states=8),
            "checkpoint_selection": False, "motivation": "measure the frozen-score affine base before residual learning"})
    if last_path.exists():
        previous = torch.load(last_path, map_location="cpu", weights_only=False)
        if previous["spec"] != spec or previous["label_bank_sha256"] != file_hash(bank_path):
            raise ValueError("feature-FM resume recipe or labels changed")
        actor.load_state_dict(previous["actor"])
        ema.load_state_dict(previous["ema"])
        opt.load_state_dict(previous["optimizer"])
        g.set_state(previous["rng"])
        endpoint_g.set_state(previous["endpoint_rng"])
        best, start, history = previous["best"], previous["step"], previous["history"]
    for step in range(start + 1, spec["steps"] + 1):
        si = torch.randint(len(features), (32,), generator=g).repeat_interleave(len(levels) * 16)
        ki = torch.arange(len(levels)).repeat_interleave(16).repeat(32)
        noise = torch.randn(len(si), 1, generator=g)
        groups = si * len(levels) + ki
        targets = bank.couple(noise, groups)
        targets = torch.where((levels[ki] == 1)[:, None], noise.tanh(), targets)
        if spec.get("density_weighted_fm", False):
            u = .5 * (1 + torch.erf(noise[:, 0] / math.sqrt(2)))
            position = (u * bank.targets.shape[1] - .5).long().clamp(0, bank.targets.shape[1] - 1)
            loss = weighted_fm_loss(actor.flow, features[si], levels[ki], targets, noise,
                                    density[groups, position, None], g)
        else:
            loss, _ = actor.flow.loss(features[si], levels[ki], targets, g, noise=noise)
        endpoint = loss.new_zeros(())
        if spec.get("endpoint_weight", 0) and step > 5000 and step % 8 == 0:
            ix = torch.randperm(len(si), generator=endpoint_g)[:64]
            prediction = latent_endpoint(actor.flow, features[si[ix]], levels[ki[ix]], noise[ix])
            target_latent = torch.atanh(targets[ix].clamp(-.999, .999))
            u = .5 * (1 + torch.erf(noise[ix, 0] / math.sqrt(2)))
            position = (u * bank.targets.shape[1] - .5).long().clamp(0, bank.targets.shape[1] - 1)
            w = density[groups[ix], position, None]
            endpoint = (w * (prediction - target_latent).square()).mean()
            ramp = min(1, (step - 5000) / 2000)
            loss = loss + spec["endpoint_weight"] * 8 * ramp * endpoint
        assert_finite("improved FM loss", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.flow.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        # Frozen encoders are copied exactly, never averaged repeatedly.
        ema_update(ema.flow, actor.flow, .001)
        if step % spec.get("check_every", 5000) == 0 or step == spec["steps"]:
            row = {"step": step, "loss": float(loss.detach()), "endpoint_loss": float(endpoint.detach())}
            for label, model in [("raw", actor), ("ema", ema)]:
                validation = distribution_validation(model, data_root, samples=1024, states=8)
                row[label] = validation["worst_error"]
                if validation["worst_error"] < best:
                    best = validation["worst_error"]
                    torch.save({"kind": "feature_flow.v1", "actor": model.state_dict(), "spec": spec,
                                "norm": norm.__dict__, "step": step, "variant": label,
                                "validation": validation, "actor_coordinates": "ppo_residual",
                                "label_bank_sha256": file_hash(bank_path)}, folder / "best.pt")
            history.append(row)
            torch.save({"actor": actor.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                        "rng": g.get_state(), "endpoint_rng": endpoint_g.get_state(), "spec": spec,
                        "step": step, "best": best, "history": history,
                        "label_bank_sha256": file_hash(bank_path)}, last_path)
            save_json(folder / "progress.json", {"history": history})
            print(spec["name"], step, "validation", row["raw"], row["ema"], flush=True)
    result = {"steps": spec["steps"], "best_validation_worst": best, "history": history,
              "new_environment_steps": 0}
    save_json(folder / "summary.json", result)
    return result
