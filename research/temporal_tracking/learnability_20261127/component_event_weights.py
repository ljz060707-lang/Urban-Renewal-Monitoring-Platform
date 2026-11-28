"""TRAIN-only bounded component weighting, conserving paired positive label mass."""
import collections
import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F


def size_map(target,valid):
    sizes=np.zeros(target.shape,dtype=np.int64)
    for task in (1,2):
        labels,_=ndimage.label((target==task)&valid,structure=np.ones((3,3)))
        area=np.bincount(labels.ravel());area[0]=0
        sizes+=area[labels]
    return sizes


def build(records,samples,targets):
    hist=collections.Counter();counts={1:collections.Counter(),2:collections.Counter()}
    for index in range(len(samples)):
        assert records[index]['row']['split']=='train'
        data=torch.utils.data.default_collate([samples[index]])
        target,valid=targets(data);target=target[0].numpy();valid=valid[0].numpy()
        sizes=size_map(target,valid)
        for task in (1,2):
            values,n=np.unique(sizes[(target==task)&valid],return_counts=True)
            counts[task].update(dict(zip(map(int,values),map(int,n))))
            hist.update(dict(zip(map(int,values),map(int,n))))
    assert hist and min(hist)>0
    sizes=np.array(list(hist));mass=np.array(list(hist.values()),dtype=np.float64)
    raw=np.sqrt(64/sizes);lo,hi=0.,100.
    for _ in range(100):
        mid=(lo+hi)/2
        if np.dot(np.clip(mid*raw,.5,2),mass)<mass.sum():lo=mid
        else:hi=mid
    scale=(lo+hi)/2;factors=np.clip(scale*raw,.5,2)
    assert np.isclose(np.dot(factors,mass),mass.sum(),rtol=1e-12)
    receipt=dict(train_pixels_by_component_size={str(k):dict(v) for k,v in counts.items()},
        paired_positive_mass_per_direction=int(mass.sum()),weighted_mass=float(np.dot(factors,mass)),
        rule='clip(scale*sqrt(64/component_pixels),0.5,2); scale solved using TRAIN only',
        scope='8-connected event fragments on original joint valid mask, not building instances',
        unchanged='sample order, GT, background/stable weights, Dice and auxiliary losses',
        caveat='Conserves aggregate label mass, not actual gradient mass')
    return dict(scale=scale),receipt


def wrap(base_objective,paired_data,targets,factors):
    def objective(out,data,weights):
        total=base_objective(out,data,weights)
        if out['paired']:data=paired_data(data,True)
        target,valid=targets(data)
        if not bool(valid.any()):return total
        yy,vv=target.detach().cpu().numpy(),valid.detach().cpu().numpy()
        maps=[]
        for y,v in zip(yy,vv):
            sizes=size_map(y,v)
            factor=np.ones(y.shape,dtype=np.float32);event=sizes>0
            factor[event]=np.clip(factors['scale']*np.sqrt(64/sizes[event]),.5,2)
            maps.append(factor)
        logits=out['state_logits'].float();pw=weights.to(logits)[target]
        adjusted=pw*torch.as_tensor(np.stack(maps),device=logits.device)
        ce=F.cross_entropy(logits,target,reduction='none')
        old=(ce*pw)[valid].sum()/pw[valid].sum().clamp_min(1)
        new=(ce*adjusted)[valid].sum()/adjusted[valid].sum().clamp_min(1)
        return total+new-old
    return objective


def check():
    # Diagonally touching foreground is connected; unknown pixels never join it.
    y=np.array([[1,0,2],[0,1,2],[1,0,0]]);v=np.ones_like(y,dtype=bool);v[2,0]=False
    s=size_map(y,v)
    assert s.tolist()==[[2,0,2],[0,2,2],[0,0,0]]
    def targets(d):return d['target'],d['valid']
    def base(o,d,w):
        t,v=targets(d);pw=w[t];ce=F.cross_entropy(o['state_logits'],t,reduction='none')
        return (ce*pw)[v].sum()/pw[v].sum()
    z=torch.randn(1,4,3,3,requires_grad=True);d=dict(target=torch.tensor(y,dtype=torch.long)[None],valid=torch.tensor(v)[None])
    loss=wrap(base,None,targets,dict(scale=1))(dict(state_logits=z,paired=False),d,torch.tensor([1.,20.,20.,5.]))
    loss.backward();assert torch.isfinite(z.grad).all() and bool((z.grad[0,:,2,0]==0).all())
    return dict(connectivity_passed=True,invalid_gradient_zero=True,finite_gradient=True)
