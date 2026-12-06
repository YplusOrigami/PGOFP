"""A distinct scalar normalizing-flow control, not a time-JVP MeanFlow model."""

import copy
import json
import math
from pathlib import Path

import torch
from torch import nn

from ..algorithms.best_of_kappa import ConditionalFlow
from ..algorithms.best_of_kappa.coupling import ScalarGaussianQuantileBank
from ..networks.mlp import MLP
from ..utils.normalization import NormSnapshot
from ..utils.torch_utils import assert_finite, ema_update, freeze
from .kappa_contextual_run import save_json
from .kappa_fm_improvements import FeatureFlow
from .kappa_mujoco_actor import distribution_validation, load_actor_scorer
from .kappa_mujoco_data import file_hash
from .kappa_student_loss import transport_density_weights


class MonotoneQuantileNet(nn.Module):
    def __init__(self, feature_dim, condition_dim, hidden=(256, 256, 193), points=129, kappa_max=8):
        super().__init__()
        if points < 3 or points % 2 != 1:
            raise ValueError("an odd number of quantile knots >=3 is required")
        self.feature_dim, self.kappa_max = feature_dim, kappa_max
        self.net = MLP(condition_dim, hidden, points, activation="silu", zero_init_last=True)
        probability = (torch.arange(points, dtype=torch.double) + .5) / points
        self.register_buffer("source_knots", (math.sqrt(2) * torch.erfinv(2 * probability - 1)).float())

    def residual_knots(self, condition):
        raw = self.net(condition).double()
        strength = condition[:, self.feature_dim:self.feature_dim + 1].double()
        delta = self.source_knots.double().diff()
        # log-kappa/log(kappa_max) vanishes exactly at the known identity boundary.
        gaps = delta * (5 * (strength * raw[:, 1:] / 5).tanh()).exp()
        cumulative = torch.cat([gaps.new_zeros(len(gaps), 1), (gaps - delta).cumsum(-1)], -1)
        residual = cumulative - cumulative[:, cumulative.shape[-1] // 2:cumulative.shape[-1] // 2 + 1]
        return residual + strength * raw[:, :1]

    def interpolate(self, noise, residual):
        if noise.ndim != 2 or noise.shape[1] != 1 or residual.shape != (len(noise), len(self.source_knots)):
            raise ValueError("quantile interpolation requires [N,1] sources and [N,K] residual knots")
        source = self.source_knots.double()
        lower = (torch.searchsorted(source, noise[:, 0].double().contiguous()) - 1).clamp(0, len(source) - 2)
        fraction = (noise[:, 0].double() - source[lower]) / (source[lower + 1] - source[lower])
        row = torch.arange(len(noise), device=noise.device)
        correction = torch.lerp(residual[row, lower], residual[row, lower + 1], fraction)
        return noise + correction[:, None].to(noise.dtype)

    def one_step(self, noise, condition):
        return self.interpolate(noise, self.residual_knots(condition))


class ConditionalQuantileFlow(nn.Module):
    """One conditional network evaluation followed by monotone interpolation."""

    def __init__(self, feature_dim, spec):
        super().__init__()
        self.obs_dim, self.action_dim = feature_dim, 1
        self.kappa_max, self.kappa_features = 8., "log_scale"
        self.method, self.ode_steps = "quantile", 0
        self.net = MonotoneQuantileNet(feature_dim, 2 * feature_dim + 3, spec["hidden"], spec.get("points", 129))

    condition = ConditionalFlow.condition

    @torch.no_grad()
    def sample(self, features, kappa, generator=None, *, noise=None):
        condition = self.condition(features, kappa)
        if noise is None:
            noise = torch.randn(len(features), 1, device=features.device, generator=generator)
        if torch.equal(condition, condition[:1].expand_as(condition)):
            residual = self.net.residual_knots(condition[:1]).expand(len(condition), -1)
        else:
            residual = self.net.residual_knots(condition)
        return self.net.interpolate(noise, residual).tanh()


class QuantileFeatureFlow(FeatureFlow):
    def __init__(self, spec, score_network=None):
        if spec.get("kappa_features", "log_scale") != "log_scale":
            raise ValueError("quantile control uses the preregistered log-scale condition")
        super().__init__(spec, score_network)
        if self.feature_mode != "q_curve":
            raise ValueError("this control requires the same frozen Q-curve features")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.get("initialization_seed", 17017))
            self.flow = ConditionalQuantileFlow(spec.get("curve_points", 129), spec)


def load_quantile_flow(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("kind") != "quantile_feature_flow.v1":
        raise ValueError("explicit quantile-flow checkpoint required; not an FM teacher")
    model = QuantileFeatureFlow(state["spec"])
    model.load_state_dict(state["actor"])
    model.eval()
    return model, NormSnapshot(**state["norm"]), state


def fit_quantile_flow(data_root, folder, spec):
    data_root, folder = Path(data_root), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "summary.json").exists():
        return json.loads((folder / "summary.json").read_text())
    bank_path = data_root / "label_bank.pt"
    state = torch.load(bank_path, map_location="cpu", weights_only=False)
    norm = NormSnapshot(**state["norm"])
    model = QuantileFeatureFlow(spec, load_actor_scorer(data_root)[0].base.network)
    ema = freeze(copy.deepcopy(model))
    with torch.no_grad():
        features = torch.cat([model.features(norm.normalize(x)) for x in state["obs_raw"].split(8)])
    bank = ScalarGaussianQuantileBank(state["targets"])
    levels = torch.tensor(state["train_kappas"], dtype=torch.float32)
    source = model.net.source_knots
    noise = source[:, None].repeat(len(bank.targets), 1)
    groups = torch.arange(len(bank.targets)).repeat_interleave(len(source))
    targets = torch.atanh(bank.couple(noise, groups).clamp(-.999, .999)).reshape(len(features), len(levels), -1)
    targets[:, 0] = source  # exact known Best-of-1 boundary, as in the FM controls
    density = transport_density_weights(torch.atanh(bank.targets.clamp(-.999, .999))[..., None], window=32)[..., 0]
    probabilities = .5 * (1 + torch.erf(source / math.sqrt(2)))
    indices = (probabilities * bank.targets.shape[-1] - .5).long().clamp(0, bank.targets.shape[-1] - 1)
    density = density[:, indices].reshape_as(targets)
    optimizer = torch.optim.Adam(model.flow.parameters(), lr=spec.get("lr", .0003))
    g = torch.Generator().manual_seed(18017)
    start, best, history = 0, float("inf"), []
    last_path = folder / "last.pt"
    if last_path.exists():
        previous = torch.load(last_path, map_location="cpu", weights_only=False)
        if previous["spec"] != spec or previous["label_bank_sha256"] != file_hash(bank_path):
            raise ValueError("quantile recipe or labels changed")
        model.load_state_dict(previous["actor"])
        ema.load_state_dict(previous["ema"])
        optimizer.load_state_dict(previous["optimizer"])
        g.set_state(previous["rng"])
        start, best, history = previous["step"], previous["best"], previous["history"]
    for step in range(start + 1, spec["steps"] + 1):
        si = torch.randint(len(features), (32,), generator=g).repeat_interleave(len(levels))
        ki = torch.arange(len(levels)).repeat(32)
        condition = model.flow.condition(features[si], levels[ki])
        prediction = source.double() + model.net.residual_knots(condition)
        loss = (density[si, ki] * (prediction - targets[si, ki]).square()).mean()
        assert_finite("quantile endpoint loss", loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.flow.parameters(), 10, error_if_nonfinite=True)
        optimizer.step()
        ema_update(ema.flow, model.flow, .001)
        if step % spec.get("check_every", 5000) == 0 or step == spec["steps"]:
            row = {"step": step, "loss": float(loss.detach())}
            for variant, actor in [("raw", model), ("ema", ema)]:
                validation = distribution_validation(actor, data_root, samples=1024, states=8)
                row[variant] = validation["worst_error"]
                if validation["worst_error"] < best:
                    best = validation["worst_error"]
                    torch.save({"kind": "quantile_feature_flow.v1", "spec": spec, "actor": actor.state_dict(),
                                "norm": norm.__dict__, "step": step, "variant": variant, "validation": validation,
                                "actor_coordinates": "ppo_residual", "label_bank_sha256": file_hash(bank_path)}, folder / "best.pt")
            history.append(row)
            torch.save({"actor": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                        "rng": g.get_state(), "step": step, "best": best, "history": history, "spec": spec,
                        "label_bank_sha256": file_hash(bank_path)}, last_path)
            save_json(folder / "progress.json", {"history": history})
            print(spec["name"], step, "validation", row["raw"], row["ema"], flush=True)
    result = {"steps": spec["steps"], "best_validation_worst": best, "history": history,
              "new_environment_steps": 0, "family": "conditional_monotone_quantile_flow", "time_jvp_meanflow": False}
    save_json(folder / "summary.json", result)
    return result
