import importlib.util
from pathlib import Path
import torch
from torch import nn
s=importlib.util.spec_from_file_location('direction_adapter',Path(__file__).resolve().parents[1]/'research/temporal_tracking/direction_adapter_20261127/train.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Toy(nn.Module):
 def __init__(self):
  super().__init__();self.base=nn.Module();self.base.encoder=nn.Conv2d(3,32,1);self.base.binary_change_head=nn.Conv2d(32,1,1)
 def forward(self,a,b):
  x=self.base.encoder(a+b);cd=self.base.binary_change_head(x)[:,0]
  return dict(cd=cd,new=cd+1,dem=cd-1,stable=cd+2,presence1=cd+3,presence2=cd+4)
def test_zero_initialization_and_protected_output_invariance():
 for kind in ('linear','spatial'):
  model=m.Model(Toy(),kind);model.train();a=torch.randn(1,3,8,8)
  before=model(a,a);assert not before['delta'].any()
  opt=torch.optim.SGD(model.adapter.parameters(),lr=.1);opt.zero_grad();before['new'].sum().backward();opt.step()
  after=model(a,a)
  assert not torch.equal(before['new'],after['new'])
  assert all(torch.equal(before[k],after[k]) for k in ('cd','stable','presence1','presence2'))
  assert all(p.grad is None and not p.requires_grad for p in model.student.parameters())
