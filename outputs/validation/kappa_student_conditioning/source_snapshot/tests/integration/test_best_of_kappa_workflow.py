"""Real staged learning, dataset-only extraction, snapshot restore and charged selection."""
import json

import pytest
import torch

from rlharness.api import compose, build_runner, runner_from_checkpoint
from rlharness.core.exceptions import ResumeIncompatibleError


def config(tmp_path, extra=()):
    return compose(["algorithm=best_of_kappa", "env=toy", "smoke=true", f"output_dir={tmp_path}",
                    "train.total_env_steps=48", "train.batch_size=8", "algorithm.params.collection_steps=24",
                    "algorithm.params.actor_steps=3", "algorithm.params.critic_steps=3",
                    "algorithm.params.hidden=[16,16]", "algorithm.params.critic_hidden=[16,16]",
                    "algorithm.params.candidate_pool=4", "algorithm.params.fqe_samples=2",
                    "eval.episodes=2", "eval.max_steps=3", "logging.tensorboard=false"] + list(extra))


@pytest.mark.parametrize("method", ["meanflow", "flow_matching"])
def test_training_and_new_checkpoint_policy_restore(tmp_path, method):
    runner = build_runner(config(tmp_path, [f"algorithm.params.method={method}", "algorithm.params.exploration_fraction=0"])).build()
    initial = {k: v.clone() for k,v in runner.learner.actor.state_dict().items()}
    result = runner.train()
    assert result["rounds"] == 2 and result["gradient_steps"] == 12
    assert result["env_transitions"] == result["collection_steps"] == 48
    assert any(not torch.equal(initial[k], v) for k,v in runner.learner.actor.state_dict().items())
    assert runner.reference.version == 2 and runner.reference.kappa == 2
    ckpt = runner.run_dir / "checkpoints" / "final.pt"
    restored = runner_from_checkpoint(ckpt, run_dir=tmp_path / "restored")
    try:
        a, _ = runner.evaluate_frozen(2, 20000, deterministic=True, max_steps=3)
        b, _ = restored.evaluate_frozen(2, 20000, deterministic=True, max_steps=3)
        assert [x.ret for x in a] == [x.ret for x in b]
        assert restored.env_transitions == 48
        assert restored.teacher_reference.version == 1 and restored.teacher_reference.kappa == 2
        teacher, _ = restored.evaluate_teacher(2, 21000, kappa=4, max_steps=3)
        assert len(teacher) == 2
        with pytest.raises(ResumeIncompatibleError, match="exact_resume"):
            runner_from_checkpoint(ckpt, mode="exact_resume", run_dir=tmp_path / "bad")
    finally:
        restored.close()


def test_collect_then_offline_fqe_and_distillation_without_training_rollouts(tmp_path):
    path = tmp_path / "fixed.npz"
    collector = build_runner(config(tmp_path, ["algorithm.params.mode=collect", f"algorithm.params.dataset_path={path}"])).build()
    assert collector.train()["gradient_steps"] == 0
    offline = build_runner(config(tmp_path, ["algorithm.params.mode=offline", f"algorithm.params.dataset_path={path}"])).build()
    result = offline.train()
    assert result["env_transitions"] == result["collection_steps"] == result["selection_steps"] == 0
    assert result["gradient_steps"] == 6 and result["test_eval_steps"] == 6
    report = json.loads((offline.run_dir / "rounds" / "round_0000.json").read_text())
    assert report["validation_transitions"] > 0 and report["heldout_fqe_mse"] >= 0
    # Inference is self-contained: the original offline dataset need not remain present.
    path.unlink()
    restored = runner_from_checkpoint(offline.run_dir / "checkpoints" / "final.pt", run_dir=tmp_path / "offline_eval")
    try:
        episodes, _ = restored.evaluate_at_kappa(2, 31000, kappa=3.5, max_steps=3)
        assert len(episodes) == 2 and restored.actor_norm is not None
        assert restored.env_transitions == 0
    finally:
        restored.close()


def test_adaptive_selection_interactions_are_charged_and_do_not_exceed_budget(tmp_path):
    runner = build_runner(config(tmp_path, ["algorithm.params.selection=adaptive", "algorithm.params.selection_episodes=2",
                                           "algorithm.params.selection_bootstrap=50", "train.total_env_steps=60"])).build()
    result = runner.train()
    assert result["selection_steps"] > 0
    assert result["env_transitions"] == result["collection_steps"] + result["selection_steps"] == 60
    reports = [json.loads(p.read_text()) for p in (runner.run_dir / "rounds").glob("*.json")]
    assert any("paired_evidence" in r["selection"] for r in reports)


def test_episode_restart_preserves_reference_and_continues_rounds(tmp_path):
    runner = build_runner(config(tmp_path)).build()
    runner.train()
    resumed = runner_from_checkpoint(runner.run_dir / "checkpoints" / "last.pt",
                                      ["train.total_env_steps=72"], run_dir=tmp_path / "continued")
    try:
        result = resumed.train()
        assert result["env_transitions"] == 72 and result["rounds"] == 3 and result["gradient_steps"] == 18
    finally:
        resumed.close()


def test_new_recipe_checkpoint_restores_selected_ema_weights(tmp_path):
    runner=build_runner(config(tmp_path,["algorithm.params.loss_power=1", "algorithm.params.time_sampling=logit_normal",
        "algorithm.params.diagonal_ratio=0.75", "algorithm.params.time_condition=t_dt", "algorithm.params.raw_time=true", "algorithm.params.ema_decay=0.9", "algorithm.params.kappa_features=log_scale"])).build()
    runner.train()
    restored=runner_from_checkpoint(runner.run_dir/'checkpoints'/'final.pt',run_dir=tmp_path/'ema_restored')
    try:
        assert restored.learner.inference_actor is restored.learner.ema_actor
        assert all(torch.equal(v,restored.reference.actor.state_dict()[k])
                   for k,v in restored.learner.inference_actor.state_dict().items())
        assert restored.reference.actor.time_condition=='t_dt'
        assert restored.reference.actor.kappa_features=='log_scale'
        restored.evaluate_at_kappa(1,30000,kappa=3.5,max_steps=3)
    finally:restored.close()


def test_scalar_ot_conditional_training_and_checkpoint(tmp_path):
    cfg=config(tmp_path,["env.kwargs.action_dim=1","algorithm.params.coupling=scalar_ot",
                         "algorithm.params.labels_per_state=4","algorithm.params.loss_power=1"])
    runner=build_runner(cfg).build()
    result=runner.train()
    assert result['gradient_steps']==12
    records=[json.loads(line) for line in (runner.run_dir/'metrics.jsonl').read_text().splitlines()]
    updates=[r for r in records if 'actor/coupling_cost_before' in r]
    assert updates and all(r['actor/coupling_cost_after']<=r['actor/coupling_cost_before']+1e-6 for r in updates)
    assert all(r['actor/pairs']==8*4*3 for r in updates)
    restored=runner_from_checkpoint(runner.run_dir/'checkpoints'/'final.pt',run_dir=tmp_path/'ot_restored')
    try:restored.evaluate_at_kappa(1,44000,kappa=2,max_steps=3)
    finally:restored.close()
