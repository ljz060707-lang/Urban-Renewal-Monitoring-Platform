import importlib.util
from pathlib import Path
import pytest
import torch

spec=importlib.util.spec_from_file_location('finite_retry',Path(__file__).resolve().parents[1]/'research/temporal_tracking/protected_state_20261126/recover_train.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_amp_loss_failure_retries_same_parameter_in_fp32():
    p=torch.nn.Parameter(torch.tensor(1.));opt=torch.optim.SGD([p],lr=.1)
    scaler=torch.cuda.amp.GradScaler(enabled=False);calls=[]
    def loss(amp):
        calls.append(amp)
        return p*(float('nan') if amp else 1.),{}
    result=m.finite_step(loss,opt,scaler,[p])
    assert calls==[True,False] and result['fp32_retry']
    assert torch.allclose(p.detach(),torch.tensor(.9))


def test_nonfinite_gradient_is_not_applied():
    class BadGradient(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):return x.clone()
        @staticmethod
        def backward(ctx,g):return g*float('inf')
    p=torch.nn.Parameter(torch.tensor(1.));opt=torch.optim.SGD([p],lr=.1)
    scaler=torch.cuda.amp.GradScaler(enabled=False)
    result=m.finite_step(lambda amp:(BadGradient.apply(p) if amp else p,{}),opt,scaler,[p])
    assert result['fp32_retry'] and torch.allclose(p.detach(),torch.tensor(.9))


def test_persistent_failure_keeps_parameters_and_optimizer_unchanged():
    p=torch.nn.Parameter(torch.tensor(1.));opt=torch.optim.AdamW([p],lr=.1)
    scaler=torch.cuda.amp.GradScaler(enabled=False)
    with pytest.raises(FloatingPointError):m.finite_step(lambda amp:(p*float('nan'),{}),opt,scaler,[p])
    assert p.item()==1. and not opt.state
