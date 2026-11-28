import importlib.util
from pathlib import Path
import torch
from torch import nn

spec=importlib.util.spec_from_file_location('spatial_retry',Path(__file__).resolve().parents[1]/'research/temporal_tracking/direction_adapter_20261127/spatial_retry.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_fp16_quantization_must_not_hide_nonzero_residual():
    base=torch.full((2,),66.,dtype=torch.float16)
    residual=torch.full((2,),.001,dtype=torch.float16,requires_grad=True)
    assert torch.equal(base+residual,base)
    fused=m.fuse_direction(base,residual)
    assert fused.dtype==torch.float32 and torch.all(fused>base.float())
    fused.sum().backward();assert torch.all(residual.grad==1)


def test_zero_residual_is_exact_identity():
    base=torch.tensor([-66.,0.,66.],dtype=torch.float16)
    assert torch.equal(m.fuse_direction(base,torch.zeros_like(base)),base.float())


class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.base=nn.Module();self.base.binary_change_head=nn.Identity()
    def forward(self,a,b):
        x=self.base.binary_change_head(torch.zeros(a.shape[0],32,*a.shape[2:]))
        logits=(x[:,0]+66.).half()
        return {k:logits for k in ('cd','new','dem','stable','presence1','presence2')}


class ConstantResidual(nn.Module):
    def __init__(self):super().__init__();self.bias=nn.Parameter(torch.tensor(.001))
    def forward(self,x):return self.bias.half().expand(x.shape[0],2,*x.shape[2:])


def test_model_preserves_protected_outputs_and_keeps_small_delta():
    model=m.PreciseResidualModel(Toy(),'spatial');model.adapter=ConstantResidual()
    a=torch.zeros(1,3,4,4);out=model(a,a)
    assert torch.all(out['new']>66.) and torch.all(out['dem']>66.)
    for k in ('cd','stable','presence1','presence2'):
        assert out[k].dtype==torch.float16 and torch.all(out[k]==66.)
