"""Candidate semantic consistency respecting same-class SECOND change labels.

No GT mutation or pseudo labels. Class0 is excluded from semantic probabilities.
Unchanged valid pixels encourage equal distributions without inventing a class.
Changed pixels encourage different distributions only when both semantic labels
are known and different. Same-class changed pixels are excluded from this term.
This is an untrained candidate, not an accuracy claim.
"""
import torch
from torch.nn import functional as F


def compatible_similarity(first, second, data, margin=0.1):
    assert first.shape==second.shape and first.shape[1]==7
    valid=data['valid']>0
    changed=data['cd']>0
    a,b=data['sem1'],data['sem2']
    known_a=(a>=1)&(a<=6)
    known_b=(b>=1)&(b<=6)
    positive=valid&~changed
    negative=valid&changed&known_a&known_b&(a!=b)
    mask=positive|negative
    p=first[:,1:].softmax(1).permute(0,2,3,1).reshape(-1,6)
    q=second[:,1:].softmax(1).permute(0,2,3,1).reshape(-1,6)
    target=torch.where(positive,1.,-1.).reshape(-1).to(p.dtype)
    values=F.cosine_embedding_loss(p,q,target,margin=margin,reduction='none')
    active=mask.reshape(-1)
    loss=(values*active).sum()/active.sum().clamp_min(1)
    return loss,dict(unchanged=positive.sum(),changed_different=negative.sum(),
                     changed_same_excluded=(valid&changed&known_a&known_b&(a==b)).sum(),
                     changed_unknown_excluded=(valid&changed&~(known_a&known_b)).sum())
