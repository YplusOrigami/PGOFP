"""PPO training lifecycle with the same checkpoint/evaluation contract as off-policy runners."""
from __future__ import annotations

import csv
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from omegaconf import OmegaConf

from ..config.compose import config_hash, save_resolved, to_container
from ..config.validate import validate_config
from ..core.exceptions import ConfigError, ResumeIncompatibleError
from ..core.specs import SourceSpec
from ..core.types import MetricRecord
from ..evaluation.evaluator import summarize
from ..logging.logger import Logger
from ..utils.provenance import collect_provenance, utc_now
from ..utils.torch_utils import select_device
from .checkpoint import CheckpointManager, check_resume_compat, compat_fingerprint
from .hooks import IntervalTrigger
from .prior_trainer import PPOTrainer


class PPORunner:
    """On-policy lifecycle adapter. Resumes restart episodes at a rollout boundary."""

    def __init__(self, cfg, run_dir: Optional[str | Path] = None):
        self.cfg = cfg
        self.warnings = validate_config(cfg)
        if cfg.train.total_env_steps % cfg.train.num_envs:
            raise ConfigError("PPO train.total_env_steps must be a multiple of train.num_envs")
        self.name = cfg.run_name or f"{cfg.env.id}__{cfg.algorithm.name}__s{cfg.seed}__{config_hash(cfg)[:8]}"
        self.run_dir = Path(run_dir) if run_dir is not None else Path(cfg.output_dir) / f"{self.name}__{uuid.uuid4().hex[:6]}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = self.run_dir.name
        self.parent_run_id = None
        self.outcome = "created"
        self.best_eval = -float("inf")
        self._built = False
        self._closed = False
        self._resume_state = None
        self.logger = None
        self.triggers = {"eval": IntervalTrigger(cfg.eval.interval), "ckpt": IntervalTrigger(cfg.checkpoint.interval)}
        self.compat_extra = {"ppo_params": {k: v for k, v in to_container(cfg).get("algorithm", {}).get("params", {}).items()
                                            if k != "total_steps"}}
        self.ckpt = CheckpointManager(self.run_dir)

    @property
    def env_transitions(self) -> int:
        return self.trainer.env_steps if self._built else 0

    def build(self) -> "PPORunner":
        if not self._built:
            self.device = select_device(self.cfg.device)
            self.trainer = PPOTrainer(self.cfg, self.cfg.seed, self.device, int(self.cfg.train.num_envs))
            self.env_spec = self.trainer.spec
            self._built = True
        return self

    def state_dict(self) -> Dict[str, Any]:
        return {"runner_kind": "ppo", "trainer": self.trainer.state_dict(),
                "cfg_yaml": OmegaConf.to_yaml(self.cfg),
                "compat": compat_fingerprint(self.cfg, self.compat_extra),
                "counters": {"env_transitions": self.env_transitions,
                             "gradient_steps": self.trainer.gradient_steps},
                "best_eval": self.best_eval,
                "triggers": {k: v.state_dict() for k, v in self.triggers.items()},
                "run": {"run_id": self.run_id, "parent_run_id": self.parent_run_id,
                        "wandb_id": self.logger.wandb_id if self.logger else None,
                        "last_logged_step": self.logger.last_step if self.logger else -1}}

    def load_state(self, state: Dict[str, Any], mode: str) -> None:
        if mode == "exact_resume":
            raise ResumeIncompatibleError("PPO checkpoints resume with episode_restart or weights_only; exact_resume is not supported")
        if mode not in ("episode_restart", "weights_only"):
            raise ConfigError("PPO resume_mode must be episode_restart or weights_only")
        check_resume_compat(state, self.cfg, self.compat_extra, mode)
        self.trainer.load_state_dict(state["trainer"], weights_only=mode == "weights_only")
        if mode == "weights_only":
            return
        self.best_eval = float(state.get("best_eval", -float("inf")))
        self._resume_state = state
        self.parent_run_id = state["run"]["run_id"] if state["run"]["run_id"] != self.run_id else state["run"].get("parent_run_id")
        for key, trigger in self.triggers.items():
            trigger.load_state_dict(state["triggers"][key])

    def evaluate_frozen(self, episodes: int, seed_base: int, *, deterministic: bool = False,
                        K: Optional[int] = None, max_steps: Optional[int] = None):
        if K not in (None, 1):
            raise ConfigError("PPO supports K_eval=1")
        results = self.trainer.evaluate_episodes(episodes, seed_base, deterministic,
                                                max_steps=max_steps if max_steps is not None else self.cfg.eval.max_steps)
        return results, SourceSpec(kind="gaussian")

    def _append_episodes(self, results) -> None:
        path = self.run_dir / "evaluation" / "episodes.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.is_file()
        with path.open("a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["checkpoint_step", "eval_seed", "return", "length", "terminated", "truncated"])
            for result in results:
                writer.writerow([self.env_transitions, result.seed, result.ret, result.length,
                                 int(result.terminated), int(result.truncated)])

    def _evaluate(self) -> Dict[str, float]:
        cfg = self.cfg.eval
        results, _ = self.evaluate_frozen(cfg.episodes, cfg.seed_base)
        metrics = summarize(results)
        if cfg.representative_action:
            representative, _ = self.evaluate_frozen(min(cfg.episodes, 5), cfg.seed_base, deterministic=True)
            metrics.update(summarize(representative, "eval_representative"))
        self._append_episodes(results)
        self.logger.write_scalars(MetricRecord(self.env_transitions, metrics))
        if metrics["eval/return_mean"] > self.best_eval:
            self.best_eval = metrics["eval/return_mean"]
            self.save_checkpoint("best")
        return metrics

    def save_checkpoint(self, name: str) -> Path:
        path = self.ckpt.save(name, self.state_dict())
        if self.logger:
            self.logger.event("checkpoint", name=name, env_transitions=self.env_transitions, path=str(path))
        return path

    def _write_manifest(self, summary=None) -> None:
        payload = {"run_id": self.run_id, "parent_run_id": self.parent_run_id,
                   "outcome": self.outcome, "algorithm": self.cfg.algorithm.name,
                   "config_hash": config_hash(self.cfg), "smoke": bool(self.cfg.smoke),
                   "env_spec_hash": self.env_spec.hash, "updated_utc": utc_now(),
                   "provenance": collect_provenance()}
        if summary is not None:
            payload["summary"] = summary
        (self.run_dir / "manifest.json").write_text(json.dumps(payload, indent=2, default=str))

    def train(self) -> Dict[str, Any]:
        self.build()
        cfg, trainer = self.cfg, self.trainer
        start = time.time()
        summary = {}
        try:
            self.logger = Logger(self.run_dir, cfg, to_container(cfg), self.name,
                                 resume_step=self.env_transitions if self._resume_state else None,
                                 wandb_id=self._resume_state["run"].get("wandb_id") if self._resume_state else None)
            save_resolved(cfg, self.run_dir / "config_resolved.yaml")
            self.outcome = "running"
            self._write_manifest()
            for warning in self.warnings:
                self.logger.event("config_warning", message=warning)
            if self._resume_state:
                self.logger.event("resume", mode="episode_restart", env_transitions=self.env_transitions,
                                  note="episodes restarted at a rollout boundary")
            while trainer.env_steps < cfg.train.total_env_steps:
                before = trainer.env_steps
                self.logger.progress("ppo_rollout", before, cfg.train.total_env_steps)
                last_value = trainer.collect(self.logger.progress, cfg.train.total_env_steps,
                                             max_steps=cfg.train.total_env_steps - before)
                self.logger.progress("ppo_update", trainer.env_steps, cfg.train.total_env_steps)
                metrics = trainer.update(last_value, min(before / cfg.train.total_env_steps, 1.0))
                if trainer.recent:
                    metrics["charts/episode_return"] = float(np.mean([row["ret"] for row in trainer.recent]))
                    metrics["charts/episode_length"] = float(np.mean([row["len"] for row in trainer.recent]))
                    trainer.recent.clear()
                metrics.update({"charts/env_steps": float(trainer.env_steps),
                                "charts/gradient_steps": float(trainer.gradient_steps),
                                "charts/steps_per_second": (trainer.env_steps - (self._resume_state or {}).get("counters", {}).get("env_transitions", 0)) / max(time.time() - start, 1e-9)})
                self.logger.write_scalars(MetricRecord(trainer.env_steps, metrics))
                if self.triggers["eval"].due(trainer.env_steps):
                    self.triggers["eval"].fire(trainer.env_steps)
                    self._evaluate()
                if self.triggers["ckpt"].due(trainer.env_steps):
                    self.triggers["ckpt"].fire(trainer.env_steps)
                    self.save_checkpoint("last")
            final_eval = self._evaluate()
            self.outcome = "completed"
            self.save_checkpoint("last")
            self.save_checkpoint("final")
            summary = {"outcome": self.outcome, "env_transitions": self.env_transitions,
                       "gradient_steps": trainer.gradient_steps, "wall_time_sec": time.time() - start,
                       "best_eval_return": self.best_eval, "final_eval": final_eval}
            (self.run_dir / "evaluation" / "summary.json").write_text(json.dumps(summary, indent=2))
            self.logger.progress("completed", self.env_transitions, cfg.train.total_env_steps,
                                 status="completed", force=True)
            self.logger.wandb.summary({k: v for k, v in summary.items() if k != "final_eval"})
            return summary
        except KeyboardInterrupt:
            self.outcome = "interrupted"
            # Preserve actual transitions and completed optimizer steps; episode_restart
            # discards any unfinished rollout when loading this checkpoint.
            if self.logger:
                self.logger.event("interrupted", env_transitions=self.env_transitions)
                self.save_checkpoint("last")
                self.logger.progress_file.fail("用户中断")
            summary = {"outcome": self.outcome, "env_transitions": self.env_transitions,
                       "gradient_steps": trainer.gradient_steps}
            return summary
        except Exception as error:
            self.outcome = "failed"
            if self.logger:
                self.logger.progress_file.fail(f"{type(error).__name__}: {error}")
                self.logger.event("exception", error=f"{type(error).__name__}: {error}")
            summary = {"outcome": self.outcome, "env_transitions": self.env_transitions,
                       "error": f"{type(error).__name__}: {error}"}
            raise
        finally:
            self._write_manifest(summary)
            if self.logger:
                self.logger.close(0 if self.outcome in ("completed", "interrupted") else 1)
            self.close()

    def close(self) -> None:
        if self._built and not self._closed:
            self.trainer.close()
            self._closed = True
