"""Sparse events must retain gradients and be protected during selection."""
import importlib.util
from pathlib import Path
import copy
import torch

spec=importlib.util.spec_from_file_location('event_balance',Path(__file__).resolve().parents[1]/'research/temporal_tracking/event_balance_20261126/train.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)


def test_sparse_positive_has_equal_class_mass():
    logits=torch.zeros(1,1000,requires_grad=True)
    target=torch.zeros_like(logits);target[0,0]=1
    c.balanced_bce(logits,target,torch.ones_like(target)).backward()
    assert torch.allclose(-logits.grad[0,0],logits.grad[0,1:].sum())


def test_unknown_pixels_receive_no_gradient():
    logits=torch.zeros(1,3,requires_grad=True)
    c.balanced_bce(logits,torch.tensor([[1,0,255]]),torch.tensor([[1,1,0]])).backward()
    assert logits.grad[0,0]<0 and logits.grad[0,1]>0 and logits.grad[0,2]==0


def test_collapsed_sn7_demolition_is_rejected():
    tasks=['second/cd','second/new','second/dem','s2looking/cd','bandon/cd','bandon/stable','sn7/stable','sn7/new','sn7/dem']
    ref={t:dict(f1=.5,recall=.4,support=100) for t in tasks}
    for t in ('sn7/temporal_presence_flicker','sn7/temporal_stable_missing'):ref[t]=dict(false_positive_rate=.2)
    metrics=copy.deepcopy(ref);metrics['sn7/dem'].update(f1=0.,recall=0.)
    assert not c.choose(metrics,ref)['eligible']
    assert c.choose(ref,ref)['eligible']


def test_state_loss_time_reversal_symmetry():
    batch={k:torch.tensor([[[0,1]]],dtype=torch.uint8) for k in ('new','dem','presence1','presence2')}
    batch['dem']=1-batch['new'];batch.update(dv=torch.ones(1,1,2),valid=torch.ones(1,1,2))
    out={k:torch.randn(1,1,2) for k in ('new','dem','presence1','presence2')}
    swapped_out=dict(out);swapped_batch=dict(batch)
    for a,b in [('new','dem'),('presence1','presence2')]:
        swapped_out[a],swapped_out[b]=out[b],out[a]
        swapped_batch[a],swapped_batch[b]=batch[b],batch[a]
    assert torch.allclose(c.state_loss(out,batch),c.state_loss(swapped_out,swapped_batch))
