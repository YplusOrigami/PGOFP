"""Adaptive-weight gradients, time-coordinate chain rule, sampling proportions and EMA persistence."""
import copy

import pytest
import torch

from rlharness.algorithms.best_of_kappa.policy import ConditionalFlow, adaptive_regression_loss
from rlharness.algorithms.best_of_kappa.learner import Learner, Reference
from rlharness.api import compose
from rlharness.math.meanflow_target import meanflow_jvp


def test_adaptive_weight_is_detached_and_legacy_mse_is_exact():
    e = torch.tensor([[1.0,2.0],[3.0,4.0]], requires_grad=True)
    assert torch.equal(adaptive_regression_loss(e), e.square().mean())
    loss = adaptive_regression_loss(e, 1, 0.01)
    loss.backward()
    weight = (e.detach().square().sum(-1) + 0.01).reciprocal()
    assert torch.allclose(e.grad, 2 * e.detach() * weight[:,None] / e.numel())


def test_logit_normal_time_pairs_have_requested_diagonal_proportion():
    actor = ConditionalFlow(1,1,hidden=(8,),time_sampling="logit_normal",diagonal_ratio=0.75)
    r,t = actor.time_pairs(60000,torch.Generator().manual_seed(11),"cpu")
    assert (r<=t).all() and (t>=0).all() and (t<=1).all()
    assert float((r==t).float().mean()) == pytest.approx(.75,abs=.01)
    assert .45 < float(t.mean()) < .6


@pytest.mark.parametrize("raw_time",[False,True])
def test_interval_embedding_keeps_jvp_r_fixed_and_matches_finite_differences(raw_time):
    model = ConditionalFlow(1,1,hidden=(8,),time_condition="t_dt",raw_time=raw_time).double()
    rng=torch.Generator().manual_seed(221)
    with torch.no_grad():
        for p in model.parameters(): p.uniform_(-.4,.4,generator=rng)
    x=torch.randn(6,1,generator=rng,dtype=torch.float64)
    r=torch.full((6,1),.2,dtype=torch.float64); t=torch.full((6,1),.7,dtype=torch.float64)
    v=torch.randn(6,1,generator=rng,dtype=torch.float64)
    cond=model.condition(torch.zeros(6,1,dtype=torch.float64),2)
    fn=lambda x,r,t:model.net(x,r,t,cond)
    _,j=meanflow_jvp(fn,x,r,t,v)
    h=1e-6
    finite=(fn(x+h*v,r,t+h)-fn(x-h*v,r,t-h))/(2*h)
    assert torch.allclose(j,finite,atol=1e-7,rtol=1e-6)


def test_ema_is_used_for_inference_and_restored_with_optimizer_state():
    from rlharness.config.compose import to_container
    cfg=compose(["algorithm=best_of_kappa","env=toy","algorithm.params.hidden=[8,8]",
                 "algorithm.params.critic_hidden=[8,8]","algorithm.params.ema_decay=0.9"])
    p=to_container(cfg)["algorithm"]["params"]
    learner=Learner(2,2,p,cfg,"cpu")
    norm=__import__('rlharness.utils.normalization',fromlist=['RunningNorm']).RunningNorm(2).snapshot()
    reference=Reference(2)
    before={k:v.clone() for k,v in learner.ema_actor.state_dict().items()}
    learner.actor_step(torch.randn(4,2),reference,norm,torch.Generator().manual_seed(4))
    assert learner.inference_actor is learner.ema_actor
    assert any(not torch.equal(before[k],v) for k,v in learner.ema_actor.state_dict().items())
    restored=Learner(2,2,p,cfg,"cpu"); restored.load_state_dict(copy.deepcopy(learner.state_dict()))
    assert restored.actor_updates==1
    assert all(torch.equal(v,restored.inference_actor.state_dict()[k]) for k,v in learner.inference_actor.state_dict().items())


@pytest.mark.parametrize("kw", [{"time_sampling":"invalid"},{"loss_power":-1},{"loss_epsilon":0},{"time_std":0}])
def test_invalid_recipes_rejected(kw):
    with pytest.raises(ValueError): ConditionalFlow(1,1,**kw)


def test_recipe_selection_uses_validation_and_reports_independent_holdout(tmp_path,monkeypatch):
    from rlharness.experiments import kappa_recipes
    outcomes=iter([.2,.3,.1,.4,.9])
    def fake_evaluate(*args):
        value=next(outcomes)
        return {"worst_error":value,"fit_passed":value<.05,"metrics":{}}
    monkeypatch.setattr(kappa_recipes,"evaluate",fake_evaluate)
    report=kappa_recipes.trial(tmp_path,recipe={},steps=2,pairs=5,check_every=1,hidden=4)
    assert report["best_step"]==2 and report["best_variant"]=="raw"
    assert report["validation"]["worst_error"]==.1
    assert report["test"]["worst_error"]==.9
    assert report["test_seed"]!=report["validation_seed"]
