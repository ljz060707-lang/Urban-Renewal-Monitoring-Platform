"""Training-only shared-epoch agreement between two joint-state predictions.

State order: 00,01,10,11. This never requires unchanged occupancy across dates.
Call with original chronological outputs, not auto-reversed concatenated batches.
"""
import torch


def penalty(left_logits,right_logits,middle_gt,valid):
    assert left_logits.shape==right_logits.shape and left_logits.shape[1]==4
    assert middle_gt.shape==valid.shape==left_logits[:,0].shape
    left=left_logits.float().softmax(1)
    right=right_logits.float().softmax(1)
    middle_from_left=left[:,1]+left[:,3]
    middle_from_right=right[:,2]+right[:,3]
    difference=(middle_from_left-middle_from_right).square()
    terms=[]
    for value in (0,1):
        mask=valid.bool()&(middle_gt==value)
        if bool(mask.any()):terms.append(difference[mask].mean())
    return torch.stack(terms).mean() if terms else difference.sum()*0


def check():
    # All eight valid occupancy trajectories, including 010 and101, are allowed.
    trajectories=torch.tensor([[i>>2,(i>>1)&1,i&1] for i in range(8)])
    left=torch.full((8,4,1,1),-30.)
    right=left.clone()
    for i,(a,b,c) in enumerate(trajectories):
        left[i,2*a+b]=30.;right[i,2*b+c]=30.
    gt=trajectories[:,1,None,None];valid=torch.ones_like(gt,dtype=torch.bool)
    assert float(penalty(left,right,gt,valid))<1e-12
    torch.manual_seed(1801)
    a=torch.randn(2,4,2,2,requires_grad=True);b=torch.randn(2,4,2,2,requires_grad=True)
    target=torch.tensor([[[0,1],[255,1]],[[1,0],[0,255]]]);mask=target!=255
    mask[0,1,1]=False
    value=penalty(a,b,target,mask);assert float(value)>0
    perm=[0,2,1,3]
    torch.testing.assert_close(value,penalty(b[:,perm],a[:,perm],target,mask))
    value.backward()
    for tensor in [a,b]:
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.permute(0,2,3,1)[~mask].abs().sum()==0
        assert tensor.grad.permute(0,2,3,1)[mask].abs().sum()>0
    zero=penalty(a,b,target,torch.zeros_like(mask))
    assert zero.requires_grad and float(zero)==0
    return dict(all_eight_true_trajectories_unpenalized=True,reversal_invariant=True,both_pair_gradients_nonzero=True,invalid_gradient_zero=True,all_invalid_differentiable_zero=True,synthetic_conflict_loss=float(value.detach()),scope='Synthetic correctness only; real model signal and matched training still required.')
