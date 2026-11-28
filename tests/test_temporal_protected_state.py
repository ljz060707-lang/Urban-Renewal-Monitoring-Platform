"""Verify frozen features, staged head gradients, and valid-only anchors."""
import importlib.util
from pathlib import Path
import torch
from torch import nn

spec=importlib.util.spec_from_file_location('protected_state',Path(__file__).resolve().parents[1]/'research/temporal_tracking/protected_state_20261126/train.py')
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)


class Toy(nn.Module):
    def __init__(self):
        super().__init__();self.variant='factorized';self.base=nn.Module()
        self.base.encoder=nn.Conv2d(3,2,1)
        for key in ('binary_change_head','new_building_head','demolition_head'):setattr(self.base,key,nn.Conv2d(2,1,1))
        self.presence=nn.Conv2d(2,1,1)

    def forward(self,a,b):
        x=self.base.encoder(a+b)
        return {'cd':self.base.binary_change_head(x)[:,0],'new':self.base.new_building_head(x)[:,0],
                'dem':self.base.demolition_head(x)[:,0],'presence1':self.presence(x)[:,0]}


def test_state_training_keeps_change_predictions_identical():
    model=c.ProtectedModel(Toy());a=torch.randn(1,3,4,4)
    before=model(a,a)['cd'].detach().clone()
    opt=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.1)
    opt.zero_grad();model(a,a)['presence1'].sum().backward();opt.step()
    assert torch.equal(before,model(a,a)['cd'])
    assert all(p.grad is None for p in model.student.base.parameters())


def test_direction_heads_open_only_after_warmup():
    model=c.ProtectedModel(Toy(),True)
    model.update_count=2*c.STEPS-1
    assert not model.configure_stage()
    model.update_count+=1
    assert model.configure_stage()
    assert model.student.base.new_building_head.weight.requires_grad
    assert not model.student.base.encoder.weight.requires_grad
    assert not model.student.base.binary_change_head.weight.requires_grad


def test_anchor_excludes_unknown_direction_pixels():
    out={k:torch.ones(1,1,2,requires_grad=True) for k in ('new','dem')}
    out['teacher']={k:torch.zeros(1,1,2) for k in ('new','dem')}
    batch={'valid':torch.ones(1,1,2),'dv':torch.tensor([[[1,0]]])}
    c.anchor_loss(out,batch).backward()
    assert out['dem'].grad[0,0,0]>0 and out['dem'].grad[0,0,1]==0
