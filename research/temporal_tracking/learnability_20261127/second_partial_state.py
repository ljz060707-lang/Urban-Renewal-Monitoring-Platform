"""SECOND direction supervision for a four-state model without inventing stable GT."""
import torch
from torch.nn import functional as F


def objective(out,data):
    logits=out['state_logits'].float()
    assert not bool(out.get('paired',False)), 'Pass already paired/sliced SECOND labels explicitly.'
    valid=(data['valid']>0)&(data['dv']>0)
    valid=valid&((data['new']==0)|(data['new']==1))&((data['dem']==0)|(data['dem']==1))
    if not bool(valid.any()):return logits.sum()*0
    assert not bool(((data['new']==1)&(data['dem']==1)&valid).any())
    target=torch.zeros_like(data['new'],dtype=torch.long)
    target[data['new']==1]=1;target[data['dem']==1]=2
    # No directional event is a partial label {both absent, both present}.
    # It does not assert either occupancy state or identity persistence.
    collapsed=torch.stack([torch.logsumexp(logits[:,[0,3]],dim=1),logits[:,1],logits[:,2]],dim=1)
    weights=logits.new_tensor([1.,20.,20.])
    ce=F.cross_entropy(collapsed,target,weight=weights,reduction='none')
    ce=ce[valid].sum()/weights[target][valid].sum().clamp_min(1)
    probability=collapsed.softmax(1);dice=[]
    for label in [1,2]:
        positive=(target==label)&valid;p=probability[:,label]*valid
        dice.append(1-(2*(p*positive).sum()+1)/(p.sum()+positive.sum()+1))
    return ce+.5*torch.stack(dice).mean()


def check():
    logits=torch.tensor([[[[.2,.3,.1]],[[.4,.2,-.3]],[[.1,.8,.7]],[[.7,.1,.2]]]],requires_grad=True)
    data=dict(valid=torch.tensor([[[1,1,0]]]),dv=torch.ones(1,1,3,dtype=torch.uint8),
              new=torch.tensor([[[0,1,1]]]),dem=torch.zeros(1,1,3,dtype=torch.uint8))
    loss=objective(dict(state_logits=logits),data);loss.backward()
    assert torch.count_nonzero(logits.grad[:,:,:,-1])==0
    assert logits.grad[0,1,0,1]<0
    swapped=logits.detach()[:,[3,1,2,0]]
    torch.testing.assert_close(loss.detach(),objective(dict(state_logits=swapped),data),rtol=0,atol=0)
    reverse=dict(data,new=data['dem'],dem=data['new'])
    torch.testing.assert_close(loss.detach(),objective(dict(state_logits=logits.detach()[:,[0,2,1,3]]),reverse),rtol=1e-6,atol=1e-6)
    invalid=dict(data,valid=torch.zeros_like(data['valid']))
    empty=objective(dict(state_logits=logits),invalid);assert float(empty)==0
    return dict(passed=True,invalid_gradient_zero=True,positive_direction_gradient_correct=True,
        absent_present_swap_invariant=True,time_reversal_invariant=True,all_invalid_zero=True)
