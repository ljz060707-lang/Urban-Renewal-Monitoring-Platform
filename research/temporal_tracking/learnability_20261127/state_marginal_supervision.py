"""Supervise joint-state occupancy marginals using known per-date occupancy GT.

States: absent/absent, absent/present, present/absent, present/present.
Unknown occupancy at either date contributes no loss for that date. This does
not assign a joint state, direction, or physical building identity to a pixel.
"""
import torch
from torch.nn import functional as F


def objective(state_logits, data):
    z=state_logits.float()
    if z.ndim!=4 or z.shape[1]!=4:
        raise ValueError('Expected B,4,H,W state logits')
    losses=[]
    for key,positive,negative in [('presence1',[2,3],[0,1]),('presence2',[1,3],[0,2])]:
        target=data[key]
        if target.shape!=z[:,0].shape:
            raise ValueError('Occupancy GT shape mismatch')
        known=(target==0)|(target==1)
        logodds=torch.logsumexp(z[:,positive],dim=1)-torch.logsumexp(z[:,negative],dim=1)
        safe_target=torch.where(known,target,torch.zeros_like(target)).float()
        per_pixel=F.binary_cross_entropy_with_logits(logodds,safe_target,reduction='none')
        losses.append((per_pixel*known).sum()/known.sum().clamp_min(1))
    return .5*(losses[0]+losses[1])
