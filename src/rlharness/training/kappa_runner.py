"""Staged Best-of-kappa: collect under frozen mu -> FQE(mu) -> distill -> deploy.

Offline mode consumes a fixed, trajectory-split dataset; only the final frozen
model is tested in the environment. Selection interactions are charged online.
"""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import time
import uuid

import numpy as np
import torch

from ..algorithms.best_of_kappa.data import FIELDS, Transitions
from ..algorithms.best_of_kappa.learner import Learner, Reference, fqe_target
from ..algorithms.best_of_kappa.sampling import ideal_kl
from ..algorithms.best_of_kappa.selection import select_paired
from ..config.compose import config_hash, save_resolved, to_container
from ..config.validate import validate_config
from ..core.exceptions import ConfigError, ResumeIncompatibleError
from ..core.specs import SourceSpec
from ..core.types import MetricRecord
from ..envs.factory import make_pool
from ..evaluation.evaluator import EpisodeResult, summarize
from ..logging.logger import Logger
from ..utils.normalization import RunningNorm
from ..utils.provenance import collect_provenance
from ..utils.seed import RngStreams, seed_everything
from ..utils.torch_utils import select_device
from .checkpoint import CheckpointManager, check_resume_compat, compat_fingerprint


class BestOfKappaRunner:
    def __init__(self, cfg, run_dir=None):
        self.cfg = cfg
        self.warnings = validate_config(cfg)
        self.p = to_container(cfg)["algorithm"]["params"]
        self.name = cfg.run_name or f"{cfg.env.id}__best_of_kappa__{self.p['method']}__s{cfg.seed}__{config_hash(cfg)[:8]}"
        self.run_dir = Path(run_dir) if run_dir else Path(cfg.output_dir) / f"{self.name}__{uuid.uuid4().hex[:6]}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.env_transitions = self.collection_steps = self.selection_steps = self.test_steps = 0
        self.round = self.trajectory = 0
        self.pending = False
        self.actor_norm = None
        self.teacher_reference = None
        self.teacher_reference_params = None
        self.outcome = "created"
        self.logger = None
        self._built = self._closed = False
        self._resumed = False
        self._reference_restored = False
        self.best_eval = -float("inf")
        self.compat_extra = {"best_of_kappa": self.p}
        self.ckpt = CheckpointManager(self.run_dir)

    def build(self):
        if self._built:
            return self
        seed_everything(self.cfg.seed)
        self.device = select_device(self.cfg.device)
        self.rng = RngStreams(self.cfg.seed, self.device)
        self.pool = make_pool(self.cfg, 1, self.cfg.seed, "train")
        self.eval_pool = make_pool(self.cfg, 1, self.cfg.seed, "eval")
        self.env_spec = self.pool.spec
        if self.p.get("coupling")=="scalar_ot" and self.env_spec.action_dim!=1:
            self.pool.close()
            self.eval_pool.close()
            raise ConfigError("scalar_ot currently supports one-dimensional actions only")
        self.norm = RunningNorm(self.env_spec.obs_dim, self.cfg.env.obs_clip, enabled=self.cfg.env.normalize_obs)
        self.data = Transitions(self.env_spec.obs_dim, self.env_spec.action_dim, self.cfg.replay.capacity)
        self.learner = Learner(self.env_spec.obs_dim, self.env_spec.action_dim, self.p, self.cfg, self.device)
        self.reference = Reference(self.env_spec.action_dim)
        self._built = True
        self.reference_params = self.p
        return self

    def _load_training_inputs(self):
        if self.p.get('reference_ppo_artifact') and not self._reference_restored:
            from ..algorithms.best_of_kappa.ppo_reference import PPOReference
            self.reference=PPOReference.from_artifact(self.p['reference_ppo_artifact'],self.env_spec.env_id,
                self.env_spec.obs_dim,self.env_spec.action_dim,device=self.device,
                exploration=self.p['exploration_fraction'])
        if self.p["mode"] == "offline" and len(self.data) == 0:
            if not Path(self.p["dataset_path"]).is_file():
                raise ConfigError("offline dataset_path is missing")
            self.data.load(self.p["dataset_path"], self.env_spec.env_id)
            train, _ = self.data.split(self.p["validation_fraction"], self.cfg.seed)
            self.norm.update(self.data.arrays["obs"][train])
            if len(np.unique(self.data.arrays["trajectory_id"])) < 2:
                raise ConfigError("offline data requires at least two trajectories for a leakage-free validation split")
        if self.p["reference_checkpoint"] and not self._reference_restored:
            if not Path(self.p["reference_checkpoint"]).is_file():
                raise ConfigError("reference_checkpoint is missing")
            state = CheckpointManager(Path(self.p["reference_checkpoint"]).parent.parent).load(self.p["reference_checkpoint"])
            # Full policy snapshot includes its own norm, kappa and exploration rule.
            if state.get("cfg_yaml") is None or "reference" not in state:
                raise ConfigError("reference_checkpoint must be a Best-of-kappa policy checkpoint")
            from omegaconf import OmegaConf
            old_cfg = OmegaConf.create(state["cfg_yaml"])
            if to_container(old_cfg)["env"] != to_container(self.cfg)["env"]:
                raise ConfigError("reference checkpoint environment/action chart mismatch")
            # Use the reference actor's original architecture, sampler and kappa_max.
            old_params = state.get("reference_params", to_container(old_cfg)["algorithm"]["params"])
            self.reference = Reference.load(state["reference"], self.env_spec.obs_dim,
                                            self.env_spec.action_dim, old_params, self.device)
            self.reference_params = old_params
        self._reference_restored = True

    @property
    def gradient_steps(self):
        return self.learner.actor_updates + self.learner.critic_updates

    def _collect(self, count):
        obs = self.pool.reset_slot(0)
        records = {k: [] for k in FIELDS}
        for i in range(count):
            raw = torch.as_tensor(obs[None], dtype=torch.float32, device=self.device)
            action = self.reference.sample(raw, 1, self.rng.torch("behavior_source"))[0, 0].cpu().numpy()
            out = self.pool.step_slot(0, self.env_spec.action.to_physical(action).astype(np.float32))
            truncated = bool(out.truncated or (i == count - 1 and not out.terminated))
            row = dict(obs=obs.copy(), action=action, reward=out.reward, next_obs=out.next_obs.copy(),
                       terminated=float(out.terminated), truncated=float(truncated),
                       trajectory_id=self.trajectory, policy_version=self.reference.version)
            for k in FIELDS:
                records[k].append(row[k])
            self.norm.update(obs[None])
            self.env_transitions += 1
            self.collection_steps += 1
            obs = out.next_obs
            if out.terminated or truncated:
                self.trajectory += 1
                if i < count - 1:
                    obs = self.pool.reset_slot(0)
        self.data.extend(records)

    def _evaluate_reference(self, reference, episodes, seed_base, max_steps=None, *, charge=False, deterministic=False):
        cap = max_steps or self.cfg.eval.max_steps or self.env_spec.max_episode_steps or 10000
        results = []
        for episode in range(episodes):
            obs = self.eval_pool.reset_slot(0, seed=seed_base + episode)
            # Identical environment seed and policy noise seed across paired candidates.
            g = torch.Generator(device=self.device).manual_seed(seed_base + episode)
            total, terminated, truncated = 0.0, False, False
            for step in range(cap):
                raw = torch.as_tensor(obs[None], dtype=torch.float32, device=self.device)
                if deterministic and hasattr(reference,'deterministic_action'):
                    action=reference.deterministic_action(raw)[0]
                elif deterministic and reference.actor is not None:
                    action = reference.actor.sample(reference.norm.normalize(raw), reference.kappa,
                                                    noise=torch.zeros(1, self.env_spec.action_dim, device=self.device))[0]
                elif deterministic and reference.actor is None:
                    action = torch.zeros(self.env_spec.action_dim, device=self.device)
                else:
                    action = reference.sample(raw, 1, g)[0, 0]
                out = self.eval_pool.step_slot(0, self.env_spec.action.to_physical(action.cpu().numpy()).astype(np.float32))
                total += out.reward
                if charge:
                    self.env_transitions += 1
                    self.selection_steps += 1
                else:
                    self.test_steps += 1
                obs, terminated, truncated = out.next_obs, out.terminated, out.truncated
                if terminated or truncated:
                    break
            results.append(EpisodeResult(seed_base + episode, total, step + 1, bool(terminated),
                                         bool(truncated or (step + 1 >= cap and not terminated))))
        return results

    def evaluate_frozen(self, episodes, seed_base, *, deterministic=False, K=None, max_steps=None):
        if episodes < 1 or K not in (None, 1) or (max_steps is not None and max_steps < 1):
            raise ConfigError("Best-of-kappa evaluation requires episodes>=1 and K_eval=1 (kappa is an actor condition)")
        return self._evaluate_reference(self.reference, episodes, seed_base, max_steps, deterministic=deterministic), SourceSpec(kind="gaussian")

    def evaluate_at_kappa(self, episodes, seed_base, *, kappa, deterministic=False, K=None, max_steps=None):
        if self.actor_norm is None:
            raise ConfigError("checkpoint has no distilled actor; train before evaluating a kappa condition")
        if not np.isfinite(kappa) or not 1 <= kappa <= self.p["kappa_max"] or K not in (None, 1):
            raise ConfigError("kappa outside the trained conditioning range or K_eval != 1")
        policy = Reference(self.env_spec.action_dim, copy.deepcopy(self.learner.inference_actor), self.actor_norm, kappa)
        return self._evaluate_reference(policy, episodes, seed_base, max_steps,
                                        deterministic=deterministic), SourceSpec(kind="gaussian")

    def evaluate_teacher(self, episodes, seed_base, *, kappa, deterministic=False, K=None, max_steps=None):
        if self.teacher_reference is None or self.actor_norm is None:
            raise ConfigError("checkpoint has no frozen teacher from a completed distillation round")
        if not np.isfinite(kappa) or not 1 <= kappa <= self.p["kappa_max"] or K not in (None, 1):
            raise ConfigError("invalid teacher kappa or K_eval")
        from ..algorithms.best_of_kappa.sampling import best_of_kappa
        runner = self
        class TeacherPolicy:
            @torch.no_grad()
            def sample(self, obs, count, generator):
                raw = obs.repeat_interleave(count, dim=0)
                size = max(runner.p["candidate_pool"], int(kappa)) if float(kappa).is_integer() else runner.p["candidate_pool"]
                candidates = runner.teacher_reference.sample(raw, size, generator)
                scores = runner.learner.critic.min_q(runner.actor_norm.normalize(raw), candidates)
                labels, _ = best_of_kappa(candidates, scores, [kappa], generator)
                return labels[:, 0].reshape(len(obs), count, -1)
        # Direct best-of-n is intrinsically stochastic; no representative zero-noise variant.
        return self._evaluate_reference(TeacherPolicy(), episodes, seed_base, max_steps), SourceSpec(kind="gaussian")

    def _deploy(self, norm):
        candidate = Reference(self.env_spec.action_dim, copy.deepcopy(self.learner.inference_actor), norm,
                              self.p["deploy_kappa"], self.p["exploration_fraction"], max(self.round, self.reference.version) + 1)
        selection = {"mode": self.p["selection"], "old_reference_version": self.reference.version,
                     "old_exec_kappa": self.reference.kappa, "accepted": True}
        if self.p["selection"] == "adaptive" and self.p["mode"] == "online":
            levels = [k for k in self.p["selection_strengths"]
                      if self.p["kl_budget"] is None or ideal_kl(k) <= self.p["kl_budget"]]
            remaining = self.cfg.train.total_env_steps - self.env_transitions
            episodes = self.p["selection_episodes"]
            cap = min(self.cfg.eval.max_steps or self.env_spec.max_episode_steps or 10000,
                      remaining // ((len(levels) + 1) * episodes))
            selection["evaluation_cap"] = cap
            if cap < 1 or not levels:
                selection.update(accepted=False, reason="insufficient interaction budget or no allowed strength")
                return selection
            seed = self.p["selection_seed_base"] + self.round * episodes
            before = self.selection_steps
            old = self._evaluate_reference(self.reference, episodes, seed, cap, charge=True)
            returns = {}
            for k in levels:
                candidate.kappa = float(k)
                results = self._evaluate_reference(candidate, episodes, seed, cap, charge=True)
                returns[k] = [r.ret for r in results]
            selected, evidence = select_paired([r.ret for r in old], returns,
                                                confidence=self.p["selection_confidence"],
                                                bootstrap=self.p["selection_bootstrap"], rng=self.rng.numpy("eval_env"))
            selection.update(paired_evidence=evidence, seed_base=seed, env_steps=self.selection_steps - before)
            if selected is None:
                selection.update(accepted=False, reason="no positive paired gain lower bound")
                return selection
            candidate.kappa = selected
        elif self.p["selection"] == "adaptive":
            raise ConfigError("adaptive rollout selection is online-only; predeclare deploy_kappa offline")
        self.reference = candidate
        self.reference_params = self.p
        selection["selected_kappa"] = candidate.kappa
        return selection

    @torch.no_grad()
    def _distribution_diagnostics(self, norm, indices):
        from ..algorithms.best_of_kappa.sampling import best_of_kappa

        n = 64
        count = min(4, len(indices))
        ids = self.rng.numpy("eval_env").choice(indices, count, replace=False)
        obs = torch.as_tensor(self.data.arrays["obs"][ids], device=self.device)
        cond = norm.normalize(obs)
        g = self.rng.torch("eval_policy")
        # An independent pool estimates F_mu; it is not the training / label pool.
        reference_actions = self.reference.sample(obs, 256, g)
        reference_q = self.learner.critic.min_q(cond, reference_actions).cpu().numpy()
        repeated = obs.repeat_interleave(n, dim=0)
        candidates = self.reference.sample(repeated, self.p["candidate_pool"], g)
        scores = self.learner.critic.min_q(norm.normalize(repeated), candidates)
        targets, _ = best_of_kappa(candidates, scores, self.p["strengths"], g, self.p["sampler"])
        report = {}
        for j, k in enumerate(self.p["strengths"]):
            generated = self.learner.inference_actor.sample(norm.normalize(repeated), k, g).reshape(count, n, -1)
            generated_q = self.learner.critic.min_q(cond, generated).cpu().numpy()
            errors = []
            for r, q in zip(reference_q, generated_q):
                grid = np.unique(np.concatenate([r, q]))
                mu_cdf = np.searchsorted(np.sort(r), grid, side="right") / len(r)
                pi_cdf = np.searchsorted(np.sort(q), grid, side="right") / len(q)
                errors.append(float(np.max(np.abs(pi_cdf - mu_cdf ** k))))
            teacher = targets[:, j].reshape(count, n, -1)
            report[str(k)] = {"score_cdf_ks_mean": float(np.mean(errors)),
                              "generated_q_mean": float(generated_q.mean()),
                              "reference_q_mean": float(reference_q.mean()),
                              "action_marginal_w1": float((generated.sort(dim=1).values - teacher.sort(dim=1).values).abs().mean()),
                              "generated_action_spread": float(generated.var(dim=1, unbiased=False).sum(-1).mean()),
                              "nfe": self.learner.actor.nfe, "critic_calls_at_deployment": 0}
        return report

    def _fit_round(self):
        p, cfg = self.p, self.cfg
        norm = self.norm.snapshot(self.device)
        self.actor_norm = norm
        self.teacher_reference = self.reference
        self.teacher_reference_params = self.reference_params
        train, validation = self.data.split(p["validation_fraction"], cfg.seed)
        report = {"round": self.round, "reference_version": self.reference.version,
                  "reference_exec_kappa": self.reference.kappa, "reference_exploration": self.reference.exploration,
                  "normalizer_version": norm.version, "train_transitions": len(train), "validation_transitions": len(validation),
                  "candidate_pool": p["candidate_pool"], "strengths": p["strengths"], "mode": p["mode"]}
        for stage, updates in (("fqe", p["critic_steps"]), ("distillation", p["actor_steps"])):
            for i in range(updates):
                batch = self.data.sample(cfg.train.batch_size, self.rng.numpy("replay"), self.device, train)
                if stage == "fqe":
                    metrics = self.learner.critic_step(batch, self.reference, norm, self.rng.torch("target_source"))
                else:
                    metrics = self.learner.actor_step(batch["obs"], self.reference, norm, self.rng.torch("candidates"))
                self.logger.progress(stage, i + 1, updates, message=f"round={self.round}; env_steps={self.env_transitions}")
                if i == updates - 1 or (i + 1) % max(1, cfg.train.log_interval) == 0:
                    self.logger.write_scalars(MetricRecord(self.env_transitions, {**metrics, "kappa/round": float(self.round),
                                              "charts/gradient_steps": float(self.gradient_steps),
                                              "charts/collection_steps": float(self.collection_steps),
                                              "charts/selection_steps": float(self.selection_steps)}))
        if len(validation):
            with torch.no_grad():
                batch = self.data.sample(min(256, len(validation)), self.rng.numpy("eval_env"), self.device, validation)
                actions = self.reference.sample(batch["next_obs"], p["fqe_samples"], self.rng.torch("eval_policy"))
                target = fqe_target(batch, actions, self.learner.target, norm.normalize(batch["next_obs"]), cfg.algorithm.gamma, cfg.env.reward_scale)
                q = self.learner.critic.min_q(norm.normalize(batch["obs"]), batch["action"])
                report["heldout_fqe_mse"] = float((q - target).square().mean())
        report["distribution_diagnostics"] = self._distribution_diagnostics(norm, validation if len(validation) else train)
        report["selection"] = self._deploy(norm)
        report["env_transitions"] = self.env_transitions
        report["policy_versions_in_replay"] = {str(v): int((self.data.arrays["policy_version"] == v).sum())
                                               for v in np.unique(self.data.arrays["policy_version"])}
        out = self.run_dir / "rounds"
        out.mkdir(exist_ok=True)
        (out / f"round_{self.round:04d}.json").write_text(json.dumps(report, indent=2))
        from omegaconf import OmegaConf
        CheckpointManager(out / f"round_{self.round:04d}").save("policy", {
            "cfg_yaml": OmegaConf.to_yaml(self.cfg), "reference": self.reference.state_dict(),
            "reference_params": self.reference_params, "counters": {"env_transitions": self.env_transitions}})
        self.logger.event("round_completed", **report)
        self.round += 1
        self.pending = False

    def state_dict(self):
        from omegaconf import OmegaConf
        return {"runner_kind": "best_of_kappa", "cfg_yaml": OmegaConf.to_yaml(self.cfg),
                "compat": compat_fingerprint(self.cfg, self.compat_extra), "learner": self.learner.state_dict(),
                "reference": self.reference.state_dict(), "reference_params": self.reference_params,
                "teacher_reference": None if self.teacher_reference is None else self.teacher_reference.state_dict(),
                "teacher_reference_params": self.teacher_reference_params,
                "normalizer": self.norm.state_dict(), "rng": self.rng.state_dict(), "data": self.data.arrays,
                "round": self.round, "trajectory": self.trajectory, "pending": self.pending,
                "actor_norm": None if self.actor_norm is None else self.actor_norm.__dict__,
                "counters": {"env_transitions": self.env_transitions, "collection_steps": self.collection_steps,
                             "selection_steps": self.selection_steps, "test_steps": self.test_steps,
                             "gradient_steps": self.gradient_steps}, "best_eval": self.best_eval}

    def load_state(self, state, mode):
        if mode not in ("episode_restart", "weights_only"):
            raise ResumeIncompatibleError("Best-of-kappa supports episode_restart|weights_only, not exact_resume")
        check_resume_compat(state, self.cfg, self.compat_extra, mode)
        self.learner.load_state_dict(state["learner"], weights_only=mode == "weights_only")
        self.norm.load_state_dict(state["normalizer"])
        from ..utils.normalization import NormSnapshot
        self.actor_norm = NormSnapshot(**state["actor_norm"]).to(self.device) if state.get("actor_norm") else None
        self.reference_params = state["reference_params"]
        self.reference = Reference.load(state["reference"], self.env_spec.obs_dim,
                                        self.env_spec.action_dim, self.reference_params, self.device)
        if state.get("teacher_reference"):
            self.teacher_reference_params = state["teacher_reference_params"]
            self.teacher_reference = Reference.load(state["teacher_reference"], self.env_spec.obs_dim,
                self.env_spec.action_dim, self.teacher_reference_params, self.device)
        self._reference_restored = True
        if mode == "weights_only":
            return
        self.rng.load_state_dict(state["rng"])
        self.data.arrays = state["data"]
        self.round, self.trajectory, self.pending = state["round"], state["trajectory"], state["pending"]
        for key in ("env_transitions", "collection_steps", "selection_steps", "test_steps"):
            setattr(self, key, state["counters"][key])
        self.best_eval = state["best_eval"]
        self._resumed = True

    def train(self):
        self.build()
        started = time.time()
        summary = {}
        self.logger = Logger(self.run_dir, self.cfg, to_container(self.cfg), self.name,
                             resume_step=self.env_transitions if self._resumed else None)
        save_resolved(self.cfg, self.run_dir / "config_resolved.yaml")
        self.outcome = "running"
        try:
            self._load_training_inputs()
            if self.p["mode"] == "offline":
                if self.round == 0 or self.pending:
                    self.pending = True
                    self._fit_round()
            else:
                while self.env_transitions < self.cfg.train.total_env_steps or self.pending:
                    if not self.pending:
                        amount = min(self.p["collection_steps"], self.cfg.train.total_env_steps - self.env_transitions)
                        self.logger.progress("collection", self.env_transitions, self.cfg.train.total_env_steps)
                        self._collect(amount)
                    if self.p["mode"] != "collect":
                        self.pending = True
                        self._fit_round()
                    self.ckpt.save("last", self.state_dict())
            if self.p["mode"] == "collect":
                dataset = Path(self.p["dataset_path"]) if self.p["dataset_path"] else self.run_dir / "dataset.npz"
                dataset.parent.mkdir(parents=True, exist_ok=True)
                self.data.save(dataset, self.env_spec.env_id)
            final, _ = self.evaluate_frozen(self.cfg.eval.episodes, self.cfg.eval.seed_base, max_steps=self.cfg.eval.max_steps)
            metrics = summarize(final)
            self.logger.write_scalars(MetricRecord(self.env_transitions, metrics))
            self.best_eval = metrics["eval/return_mean"]
            eval_dir = self.run_dir / "evaluation"
            eval_dir.mkdir(exist_ok=True)
            with (eval_dir / "episodes.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["checkpoint_step", "eval_seed", "return", "length", "terminated", "truncated"])
                writer.writerows([self.env_transitions, r.seed, r.ret, r.length, r.terminated, r.truncated] for r in final)
            self.outcome = "completed"
            summary = {"outcome": self.outcome, "env_transitions": self.env_transitions, "gradient_steps": self.gradient_steps,
                       "collection_steps": self.collection_steps, "selection_steps": self.selection_steps,
                       "test_eval_steps": self.test_steps, "rounds": self.round, "deploy_kappa": self.reference.kappa,
                       "reference_version": self.reference.version, "wall_time_sec": time.time() - started, "final_eval": metrics}
            (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2))
            for name in ("last", "final", "best"):
                self.ckpt.save(name, self.state_dict())
            self.logger.progress("completed", self.env_transitions, self.env_transitions, status="completed", force=True)
            return summary
        except KeyboardInterrupt:
            self.outcome = "interrupted"
            self.ckpt.save("last", self.state_dict())
            summary = {"outcome": self.outcome, "env_transitions": self.env_transitions, "gradient_steps": self.gradient_steps}
            return summary
        except Exception as error:
            self.outcome = "failed"
            self.logger.event("exception", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            (self.run_dir / "manifest.json").write_text(json.dumps({"outcome": self.outcome, "algorithm": self.cfg.algorithm.name,
                "smoke": self.cfg.smoke, "summary": summary, "provenance": collect_provenance()}, indent=2))
            self.logger.close(0 if self.outcome in ("completed", "interrupted") else 1)
            self.close()

    def close(self):
        if self._built and not self._closed:
            self.pool.close()
            self.eval_pool.close()
            self._closed = True
