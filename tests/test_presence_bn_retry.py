"""A rejected AMP attempt must not count twice toward BN evidence."""
import importlib
from pathlib import Path
import sys

import pytest
import torch


class BadGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):return x.clone()

    @staticmethod
    def backward(ctx,g):return g*float('inf')


class Toy(torch.nn.Module):
    def __init__(self,fail_count):
        super().__init__();self.norm=torch.nn.BatchNorm2d(1);self.scale=torch.nn.Parameter(torch.tensor(1.))
        self.calls=0;self.fail_count=fail_count

    def forward(self,x):
        self.calls+=1;y=self.norm(x)[:,0]*self.scale
        return BadGradient.apply(y) if self.calls<=self.fail_count else y


def training():
    folder=str(Path(__file__).resolve().parents[1]/'research/temporal_tracking/learnability_20261127')
    if folder not in sys.path:sys.path.insert(0,folder)
    return importlib.import_module('train_presence_adaptive_bn')


def batch():
    a=torch.arange(8,dtype=torch.float32).reshape(2,1,2,2)
    return dict(a=a,b=a+3,presence1=torch.ones(2,2,2,dtype=torch.uint8),presence2=torch.zeros(2,2,2,dtype=torch.uint8))


def test_same_batch_retry_advances_bn_statistics_only_once():
    module=training();model=Toy(2);reference=Toy(0);d=batch()
    reference(d['a']);reference(d['b'])
    optimizer=torch.optim.SGD(model.parameters(),lr=.01)
    result=module.update(model,optimizer,torch.cuda.amp.GradScaler(enabled=False),d)
    assert result['fp32_retry'] and model.calls==4
    for key,value in model.named_buffers():
        torch.testing.assert_close(value,dict(reference.named_buffers())[key],rtol=0,atol=0)
    assert model.norm.num_batches_tracked.item()==2


def test_persistent_nonfinite_retry_restores_bn_and_parameters():
    module=training();model=Toy(100);d=batch()
    before={k:v.clone() for k,v in model.state_dict().items()}
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
    with pytest.raises(FloatingPointError):
        module.update(model,optimizer,torch.cuda.amp.GradScaler(enabled=False),d)
    for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],rtol=0,atol=0)
    assert not optimizer.state
