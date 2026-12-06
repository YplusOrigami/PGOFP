"""Frozen reference snapshots, FQE for that reference, and multi-strength actor distillation."""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from ...networks.critics import TwinQ
from ...utils.normalization import NormSnapshot
from ...utils.torch_utils import assert_finite, ema_update, freeze
from .policy import ConditionalFlow
from .sampling import best_of_kappa


def make_actor(obs_dim, action_dim, params, device):
    return ConditionalFlow(obs_dim, action_dim, hidden=tuple(params["hidden"]), kappa_max=params["kappa_max"],
                           method=params["method"], ode_steps=params["ode_steps"],
                           diagonal_ratio=params["diagonal_ratio"], atanh_eps=params["atanh_eps"],
                           kappa_features=params.get("kappa_features", "log"),
                           **{k: params[k] for k in ("time_sampling", "time_mean", "time_std", "loss_power", "loss_epsilon", "time_condition", "raw_time", "fm_time_sampling", "fm_endpoint_fraction", "fm_endpoint_power") if k in params}).to(device)


class Reference:
    """Uniform initialization or the entire last actually deployed actor snapshot.

    Its normalization, selected kappa, and persistent exploration mixture are frozen.
    A rejected candidate actor never changes this object.
    """
    def __init__(self, action_dim, actor=None, norm=None, kappa=1.0, exploration=0.0, version=0):
        self.action_dim, self.actor, self.norm = action_dim, actor, norm
        self.kappa, self.exploration, self.version = float(kappa), float(exploration), int(version)
        if actor is not None:
            freeze(actor)
            actor.eval()

    @torch.no_grad()
    def sample(self, obs, count, generator):
        b = len(obs)
        raw = obs.repeat_interleave(count, dim=0)
        if self.actor is None:
            return (2 * torch.rand(b, count, self.action_dim, generator=generator, device=obs.device) - 1)
        a = self.actor.sample(self.norm.normalize(raw), self.kappa, generator).reshape(b, count, self.action_dim)
        if self.exploration:
            mask = torch.rand(b, count, 1, generator=generator, device=obs.device) < self.exploration
            noise = 2 * torch.rand(a.shape, generator=generator, device=a.device) - 1
            a = torch.where(mask, noise, a)
        return a

    def state_dict(self):
        norm = None if self.norm is None else {"mean": self.norm.mean, "std": self.norm.std,
                                               "clip": self.norm.clip, "version": self.norm.version}
        return {"actor": self.actor.state_dict() if self.actor is not None else None, "norm": norm,
                "kappa": self.kappa, "exploration": self.exploration, "version": self.version}

    @classmethod
    def load(cls, state, obs_dim, action_dim, params, device):
        if state.get('kind')=='ppo':
            from .ppo_reference import PPOReference
            if state['obs_dim']!=obs_dim or state['action_dim']!=action_dim:
                raise ValueError('PPO reference environment dimensions changed')
            return PPOReference(state,device)
        actor, norm = None, None
        if state["actor"] is not None:
            actor = make_actor(obs_dim, action_dim, params, device)
            actor.load_state_dict(state["actor"])
            norm = NormSnapshot(**state["norm"]).to(device)
        return cls(action_dim, actor, norm, state["kappa"], state["exploration"], state["version"])


def fqe_target(batch, reference_actions, target_critic, next_condition, gamma, reward_scale=1.0):
    """No max, actor improvement, entropy or terminal-reset observation in FQE."""
    with torch.no_grad():
        value = target_critic.min_q(next_condition, reference_actions).mean(dim=1)
        return reward_scale * batch["reward"] + gamma * (1 - batch["terminated"]) * value


class Learner:
    def __init__(self, obs_dim, action_dim, params, cfg, device):
        self.p, self.cfg, self.device = params, cfg, device
        self.actor = make_actor(obs_dim, action_dim, params, device)
        self.ema_decay = float(params.get("ema_decay", 0.0))
        self.ema_actor = freeze(copy.deepcopy(self.actor))
        self.critic = TwinQ(obs_dim, action_dim, tuple(params["critic_hidden"])).to(device)
        self.target = freeze(copy.deepcopy(self.critic))
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.optimizer.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.optimizer.critic_lr)
        self.actor_updates = self.critic_updates = 0

    @property
    def inference_actor(self):
        return self.ema_actor if self.ema_decay else self.actor

    def critic_step(self, batch, reference, norm, generator):
        self.critic.requires_grad_(True)
        cond = norm.normalize(batch["obs"])
        next_cond = norm.normalize(batch["next_obs"])
        actions = reference.sample(batch["next_obs"], self.p["fqe_samples"], generator)
        y = fqe_target(batch, actions, self.target, next_cond, self.cfg.algorithm.gamma, self.cfg.env.reward_scale)
        q1, q2 = self.critic(cond, batch["action"])
        loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
        assert_finite("best-of-kappa FQE loss", loss)
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.train.max_grad_norm)
        self.critic_opt.step()
        ema_update(self.target, self.critic, self.cfg.algorithm.target_tau)
        self.critic_updates += 1
        return {"critic/loss": float(loss.detach()), "critic/q_mean": float(q1.detach().mean()),
                "critic/ensemble_disagreement": float((q1.detach() - q2.detach()).abs().mean())}

    def actor_step(self, obs, reference, norm, generator):
        self.critic.requires_grad_(False)
        self.critic.eval()
        # Repeated targets are coupled only inside identical raw states and kappa.
        obs = obs.repeat_interleave(self.p.get("labels_per_state",1),dim=0)
        with torch.no_grad():
            cond = norm.normalize(obs)
            candidates = reference.sample(obs, self.p["candidate_pool"], generator)
            q1, q2 = self.critic(cond, candidates)
            labels, stats = best_of_kappa(candidates, torch.minimum(q1, q2), self.p["strengths"], generator, self.p["sampler"])
            stats["teacher/critic_disagreement"] = float((q1 - q2).abs().mean())
        levels = torch.as_tensor(self.p["strengths"], device=obs.device).repeat(len(obs))
        state = cond.repeat_interleave(len(self.p["strengths"]), dim=0)
        targets=labels.reshape(-1,candidates.shape[-1])
        noise=None
        stats["actor/pairs"]=float(len(targets))
        stats["teacher/candidate_samples"]=float(candidates.shape[0]*candidates.shape[1])
        if self.p.get("coupling","independent")=="scalar_ot":
            from .coupling import scalar_conditional_ot
            noise=torch.randn(targets.shape,generator=generator,device=obs.device)
            eps=self.p["atanh_eps"]
            stats["actor/coupling_cost_before"]=float((noise-torch.atanh(targets.clamp(-1+eps,1-eps))).square().mean())
            raw_states=obs.repeat_interleave(len(self.p["strengths"]),dim=0)
            targets=scalar_conditional_ot(noise,targets,raw_states,levels)
            stats["actor/coupling_cost_after"]=float((noise-torch.atanh(targets.clamp(-1+eps,1-eps))).square().mean())
        loss, flow_stats = self.actor.loss(state, levels, targets, generator,noise=noise)
        assert_finite("best-of-kappa conditional actor loss", loss)
        self.actor_opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.train.max_grad_norm)
        self.actor_opt.step()
        self.actor_updates += 1
        ema_update(self.ema_actor, self.actor, 1.0 - self.ema_decay)
        return {"loss/actor": float(loss.detach()), "actor/grad_norm": float(gn), **stats, **flow_stats}

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "ema_actor": self.ema_actor.state_dict(), "critic": self.critic.state_dict(), "target": self.target.state_dict(),
                "actor_opt": self.actor_opt.state_dict(), "critic_opt": self.critic_opt.state_dict(),
                "actor_updates": self.actor_updates, "critic_updates": self.critic_updates}

    def load_state_dict(self, state, weights_only=False):
        for name in ("actor", "critic", "target"):
            getattr(self, name).load_state_dict(state[name])
        self.ema_actor.load_state_dict(state.get("ema_actor", state["actor"]))
        if not weights_only:
            self.actor_opt.load_state_dict(state["actor_opt"])
            self.critic_opt.load_state_dict(state["critic_opt"])
            self.actor_updates, self.critic_updates = state["actor_updates"], state["critic_updates"]
