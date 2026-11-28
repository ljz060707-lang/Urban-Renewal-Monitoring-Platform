"""TRAIN-only bounded regional event weighting, accounting for paired reversal."""
import collections
import numpy as np
import torch
from torch.nn import functional as F

def build(records):
    counts=collections.Counter()
    for r in records:
        assert r['row']['split']=='train'
        v=r['receipt']['valid_event_pixels']
        counts[r['receipt']['aoi']]+=v['new']+v['dem']
    names=sorted(counts);mass=np.array([counts[n] for n in names],dtype=np.float64)
    assert np.all(mass>0)
    raw=np.sqrt(mass.mean()/mass)
    lo,hi=0.,100.
    for _ in range(100):
        mid=(lo+hi)/2;f=np.clip(mid*raw,.5,2.)
        if np.dot(f,mass)<mass.sum():lo=mid
        else:hi=mid
    factors=np.clip((lo+hi)/2*raw,.5,2.)
    assert np.isclose(np.dot(factors,mass),mass.sum(),rtol=1e-12)
    return dict(zip(names,factors.tolist())),dict(
        paired_positive_pixels_per_direction=int(mass.sum()),aoi_count=len(names),
        raw_event_pixels=dict(counts),min_factor=float(factors.min()),max_factor=float(factors.max()),
        weighted_positive_mass=float(np.dot(factors,mass)),
        rationale='Each paired direction has original new+dem pixels per AOI; use the same factor for both directions.',
        rule='inverse square root of TRAIN paired-event support, clipped0.5..2, scale solved to conserve each paired class total positive mass',
        unchanged='background/stable weights, Dice and auxiliary losses; sample order and GT',
        caveat='Preserves TRAIN aggregate CE label mass; per-batch normalization and actual gradient mass can differ.')

def wrap(base_objective,paired_data,targets,factors):
    def objective(out,data,weights):
        total=base_objective(out,data,weights)
        if out['paired']:data=paired_data(data,True)
        target,valid=targets(data)
        if not bool(valid.any()):return total
        logits=out['state_logits'].float()
        region=logits.new_tensor([factors[ident.rsplit('_',6)[0]] for ident in data['id']])[:,None,None]
        pixel_weight=weights.to(logits)[target]
        adjusted=pixel_weight*torch.where((target==1)|(target==2),region,1.)
        ce=F.cross_entropy(logits,target,reduction='none')
        old=(ce*pixel_weight)[valid].sum()/pixel_weight[valid].sum().clamp_min(1)
        new=(ce*adjusted)[valid].sum()/adjusted[valid].sum().clamp_min(1)
        return total+new-old
    return objective
