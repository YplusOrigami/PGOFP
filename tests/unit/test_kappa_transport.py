"""The coupling may permute labels only inside identical states AND strengths."""
import pytest
import torch

from rlharness.algorithms.best_of_kappa.coupling import scalar_conditional_ot
from rlharness.algorithms.best_of_kappa.policy import ConditionalFlow


def test_ot_preserves_each_condition_and_reduces_pairing_cost():
    noise=torch.tensor([[2.0],[-2.0],[1.0],[-1.0],[3.0]])
    target=torch.tensor([[-.5],[.5],[-.2],[.2],[.9]],requires_grad=True)
    state=torch.tensor([[0.0],[0.0],[1.0],[1.0],[0.0]])
    strength=torch.tensor([2,2,2,2,4])
    result=scalar_conditional_ot(noise,target,state,strength)
    assert torch.equal(result[:,0],torch.tensor([.5,-.5,.2,-.2,.9]))
    assert not result.requires_grad
    assert (noise-result).square().sum() <= (noise-target).square().sum()
    assert torch.equal(result[4],target[4])


def test_external_noise_does_not_receive_gradients():
    actor=ConditionalFlow(1,1,hidden=(8,))
    noise=torch.randn(8,1,requires_grad=True)
    target=torch.rand(8,1,requires_grad=True)
    loss,_=actor.loss(torch.zeros(8,1),2,target,noise=noise)
    loss.backward()
    assert noise.grad is None and target.grad is None
    with pytest.raises(ValueError):scalar_conditional_ot(torch.zeros(4,2),torch.zeros(4,2),torch.zeros(4,1),torch.ones(4))


def test_fm_endpoint_mixture_trains_and_still_uses_ode():
    actor=ConditionalFlow(1,1,hidden=(8,),method='flow_matching',fm_time_sampling='endpoint_mixture')
    loss,_=actor.loss(torch.zeros(8,1),16,torch.rand(8,1))
    loss.backward()
    assert torch.isfinite(loss) and actor.nfe==64
