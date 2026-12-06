"""Explicit conditional-density control; this is not a time-JVP MeanFlow model."""

import copy
import json
import math
from pathlib import Path

import torch
from torch import nn

from ..networks.critics import TwinQ
from ..networks.mlp import MLP
from ..utils.normalization import NormSnapshot
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual_run import save_json
from .kappa_mujoco_data import file_hash
from .kappa_rank_distillation import qualified_teacher, student_validation
from .kappa_response_student import ResponseStudent


class GaussianMixtureStudent(nn.Module):
    method = "gaussian_mixture"
    action_dim = 1

    def __init__(self, spec, network=None):
        super().__init__()
        if spec.get("obs_dim") != 9 or spec.get("feature_mode") != "q_state" or not spec.get("anchor"):
            raise ValueError("scalar-action response-feature density control required")
        self.spec, self.obs_dim = dict(spec), 9
        self.components = spec["mixture_components"]
        if not isinstance(self.components, int) or not 2 <= self.components <= 16:
            raise ValueError("mixture components must be an integer in [2,16]")
        self.score_network = freeze(TwinQ(9, 1, [256, 256], layer_norm=True).double())
        if network is not None:
            self.score_network.load_state_dict(network.state_dict())
        self.score_network.eval()
        self.register_buffer("feature_center", torch.zeros(523))
        self.register_buffer("feature_scale", torch.ones(523))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.get("initialization_seed", 17017))
            self.generator = MLP(1049, spec["mixture_hidden"], 3 * self.components, zero_init_last=True)
            with torch.no_grad():
                # Identical components can remain identical under Adam even with
                # unequal priors. Fixed small mean offsets break this symmetry.
                # Only kappa=1 has exactly the reference initial distribution.
                self.generator.out.bias[:self.components].copy_(torch.linspace(-.2, .2, self.components))

    _features = ResponseStudent._features

    def features(self, obs):
        if not torch.is_grad_enabled():
            unique, inverse = torch.unique(obs, dim=0, return_inverse=True)
            raw = self._features(unique)[inverse]
        else:
            raw = self._features(obs)
        return (raw - self.feature_center) / self.feature_scale

    def levels(self, features, kappa):
        k = torch.as_tensor(kappa, device=features.device, dtype=features.dtype).expand(len(features))
        if not torch.isfinite(k).all() or (k < 1).any() or (k > 8).any():
            raise ValueError("kappa must be within [1,8]")
        return k

    def parameters_from_features(self, features, kappa):
        k = self.levels(features, kappa)[:, None]
        alpha = k.log() / math.log(8)
        condition = torch.cat([features, alpha, k.reciprocal(), k / 8, features * (k / 8)], -1)
        mu, log_std, logits = self.generator(condition).chunk(3, -1)
        # Bounds cover the reference support without allowing collapsed variances.
        return 4 * alpha * (mu / 4).tanh(), alpha * log_std.clamp(-4, 1), logits.log_softmax(-1)

    def log_prob_from_features(self, features, kappa, targets):
        if targets.ndim != 2 or targets.shape[0] != len(features):
            raise ValueError("targets must have shape [conditions,samples]")
        means, log_std, log_weight = self.parameters_from_features(features, kappa)
        error = (targets[..., None] - means[:, None]) * (-log_std[:, None]).exp()
        log_density = -.5 * error.square() - log_std[:, None] - .5 * math.log(2 * math.pi)
        return (log_density + log_weight[:, None]).logsumexp(-1)

    @staticmethod
    def draw(means, log_std, log_weight, noise):
        """One Gaussian source provides both the component and its local quantile.

        This has the correct mixture marginal but is discontinuous at component
        boundaries; it is deliberately not used for transport-Jacobian supervision.
        """
        weights = log_weight.double().exp()
        weights = weights / weights.sum(-1, keepdim=True)
        edges = torch.cat([weights.new_zeros(len(weights), 1), weights.cumsum(-1)], -1)
        edges[:, -1] = 1
        u = (.5 * (1 + torch.erf(noise[:, 0].double() / math.sqrt(2)))).clamp(1e-12, 1 - 1e-12)
        if len(weights) == 1:
            index = (torch.searchsorted(edges[0], u, right=True) - 1).clamp(0, weights.shape[-1] - 1)
            local = (u - edges[0, index]) / weights[0, index]
            mu, sigma = means[0, index].double(), log_std[0, index].double().exp()
        elif len(weights) == len(noise):
            index = (torch.searchsorted(edges.contiguous(), u[:, None].contiguous(), right=True)[:, 0] - 1).clamp(0, weights.shape[-1] - 1)
            row = torch.arange(len(noise), device=noise.device)
            local = (u - edges[row, index]) / weights[row, index]
            mu, sigma = means[row, index].double(), log_std[row, index].double().exp()
        else:
            raise ValueError("mixture condition/source batch mismatch")
        z = math.sqrt(2) * torch.erfinv(2 * local.clamp(1e-12, 1 - 1e-12) - 1)
        return (mu + sigma * z).to(noise.dtype)[:, None]

    @torch.no_grad()
    def sample(self, obs, kappa, generator=None, *, noise=None):
        if obs.ndim != 2 or obs.shape[-1] != 9 or not len(obs) or not torch.isfinite(obs).all():
            raise ValueError("finite nine-dimensional observation batch required")
        k = self.levels(obs, kappa)
        if noise is None:
            noise = torch.randn(len(obs), 1, generator=generator, device=obs.device, dtype=obs.dtype)
        if noise.shape != (len(obs), 1) or not torch.isfinite(noise).all():
            raise ValueError("invalid mixture source noise")
        if (k == 1).all():
            return noise.tanh()
        if torch.equal(obs, obs[:1].expand_as(obs)) and (k == k[0]).all():
            parameters = self.parameters_from_features(self.features(obs[:1]), k[0])
        else:
            parameters = self.parameters_from_features(self.features(obs), k)
        latent = self.draw(*parameters, noise)
        return torch.where(k[:, None] == 1, noise, latent).tanh()


def load_mixture_student(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("kind") != "rank_gaussian_mixture.v1" or state.get("objective") != "negative_log_likelihood":
        raise ValueError("explicit conditional Gaussian-mixture checkpoint required")
    model = GaussianMixtureStudent(state["spec"])
    model.load_state_dict(state["actor"])
    return model.eval(), NormSnapshot(**state["norm"]), state


def train_mixture(data_root, teacher_path, qualification_path, cache_path, folder, spec):
    teacher, norm, _ = qualified_teacher(data_root, teacher_path, qualification_path)
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    if cache.get("kind") != "response_student_cache.v1" or cache["response_bindings"]["teacher_sha256"] != file_hash(teacher_path):
        raise ValueError("frozen response-feature cache and qualified teacher required")
    if (not torch.equal(norm.mean, cache["norm"]["mean"]) or not torch.equal(norm.std, cache["norm"]["std"])
            or norm.clip != cache["norm"]["clip"] or norm.version != cache["norm"]["version"]):
        raise ValueError("mixture normalization must match frozen teacher")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    recipe = {"spec": spec, "objective": "negative_log_likelihood", "teacher_sha256": file_hash(teacher_path),
              "qualification_sha256": file_hash(qualification_path), "cache_sha256": file_hash(cache_path),
              "code_sha256": file_hash(__file__)}
    actor = GaussianMixtureStudent(spec, teacher.encoder.score_network)
    actor.feature_center.copy_(cache["feature_center"])
    actor.feature_scale.copy_(cache["feature_scale"])
    ema = freeze(copy.deepcopy(actor))
    opt = torch.optim.Adam(actor.generator.parameters(), lr=spec["lr"])
    source = torch.Generator().manual_seed(18017)
    start, best, history = 0, float("inf"), []
    if (folder / "last.pt").exists():
        state = torch.load(folder / "last.pt", map_location="cpu", weights_only=False)
        if state["recipe"] != recipe:
            raise ValueError("mixture resume recipe or frozen inputs changed")
        actor.load_state_dict(state["actor"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        source.set_state(state["source_rng"])
        start, best, history = state["step"], state["best"], state["history"]
    if (folder / "summary.json").exists():
        if start != spec["steps"]:
            raise ValueError("completed mixture summary has no matching final checkpoint")
        return json.loads((folder / "summary.json").read_text())
    levels = torch.tensor(cache["train_kappas"], dtype=torch.float32)
    for step in range(start + 1, spec["steps"] + 1):
        states = torch.randint(len(cache["features"]), (32,), generator=source)
        si = states.repeat_interleave(len(levels) * 16)
        ki = torch.arange(len(levels)).repeat_interleave(16).repeat(32)
        ni = torch.randint(cache["noise"].shape[2], (len(si),), generator=source)
        features = cache["features"][states].repeat_interleave(len(levels), 0)
        targets = cache["targets"][si, ki, ni, 0].reshape(32 * len(levels), 16)
        # Reuse precisely the old selected labels, without density-squared L2
        # weights: ordinary likelihood is the defining objective of this family.
        loss = -actor.log_prob_from_features(features, levels.repeat(32), targets).mean()
        assert_finite("conditional mixture NLL", loss)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.generator.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        ema_update(ema.generator, actor.generator, .001)
        if step % spec["check_every"] == 0 or step == spec["steps"]:
            row = {"step": step, "negative_log_likelihood": float(loss.detach())}
            for variant, model in [("raw", actor), ("ema", ema)]:
                validation = student_validation(model, data_root)
                row[variant] = validation["worst_error"]
                if validation["worst_error"] < best:
                    best = validation["worst_error"]
                    torch.save({"kind": "rank_gaussian_mixture.v1", "objective": "negative_log_likelihood",
                                "actor": model.state_dict(), "spec": spec, "norm": cache["norm"], "recipe": recipe,
                                "step": step, "variant": variant, "validation": validation,
                                "actor_coordinates": "ppo_residual"}, folder / "best.pt")
            history.append(row)
            torch.save({"actor": actor.state_dict(), "ema": ema.state_dict(), "optimizer": opt.state_dict(),
                        "source_rng": source.get_state(), "step": step, "best": best, "history": history,
                        "recipe": recipe}, folder / "last.pt")
            save_json(folder / "progress.json", {"history": history})
            print("mixture student", step, row["raw"], row["ema"], flush=True)
    result = {"steps": spec["steps"], "objective": "negative_log_likelihood", "history": history,
              "best_validation_worst": best, "new_environment_steps": 0,
              "scientific_stage_passed": False, "final_test_used": False}
    save_json(folder / "summary.json", result)
    return result
