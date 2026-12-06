"""Scalar conditional minibatch OT diagnostic; preserve empirical marginals within (state,kappa)."""
import torch


@torch.no_grad()
def scalar_conditional_ot(noise, targets, states, strengths):
    if noise.ndim != 2 or noise.shape[1] != 1 or targets.shape != noise.shape:
        raise ValueError("scalar conditional OT requires matching [N,1] noise and targets")
    if len(states) != len(noise) or len(strengths) != len(noise):
        raise ValueError("condition batch mismatch")
    condition = torch.cat([states.detach(), strengths.reshape(-1,1).to(states)],dim=1)
    _,groups = torch.unique(condition,dim=0,return_inverse=True)
    coupled=targets.detach().clone()
    for group in groups.unique():
        indices=torch.where(groups==group)[0]
        source_order=indices[noise[indices,0].argsort()]
        coupled[source_order,0]=targets[indices,0].sort().values
    return coupled
