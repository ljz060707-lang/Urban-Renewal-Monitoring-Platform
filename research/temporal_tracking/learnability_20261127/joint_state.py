"""Four-state feature probe. Frozen parent; private head is never production-promoted."""
from pathlib import Path
import importlib.util
import torch
from torch import nn
from torch.nn import functional as F

spec=importlib.util.spec_from_file_location('learnability',Path(__file__).with_name('run.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def targets(data):
    p,q=data['presence1'],data['presence2']
    known=((p==0)|(p==1))&((q==0)|(q==1))
    valid=known&(data['valid']>0)&(data['dv']>0)&(data['sv']>0)
    labels=2*(p==1).long()+(q==1).long()
    return labels,valid


def outputs(logits):
    logits=logits.float()
    # A binary logit for a categorical state is log(p / (1-p)).
    result={'state_logits':logits}
    for name,index in [('new',1),('dem',2),('stable',3)]:
        others=[i for i in range(4) if i!=index]
        result[name]=logits[:,index]-torch.logsumexp(logits[:,others],dim=1)
    return result


class JointStateModel(nn.Module):
    def __init__(self,student,arm):
        super().__init__()
        if arm not in ('change_only','ordered_single'):raise ValueError(arm)
        self.student=student;self.arm=arm
        for p in student.parameters():p.requires_grad=False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(m.SEED)
            self.head=nn.Sequential(nn.Conv2d(128,32,1),nn.GroupNorm(8,32),nn.ReLU(),
                nn.Conv2d(32,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,4,1))
        self.train()

    def train(self,mode=True):
        super().train(mode);self.student.eval();return self

    @torch.no_grad()
    def features(self,first,second):
        mean=first.new_tensor([.485,.456,.406])[None,:,None,None]
        std=first.new_tensor([.229,.224,.225])[None,:,None,None]
        base=self.student.base
        f1=base._encode((first-mean)/std);f2=base._encode((second-mean)/std)
        f=base._fuse(f1,f2);x=base.bottleneck(f[4])
        for name,level in [('dec4',3),('dec3',2),('dec2',1),('dec1',0)]:
            x=getattr(base,name)(x,f[level])
        x=F.interpolate(base.full(x),size=first.shape[-2:],mode='bilinear',align_corners=False)
        if self.arm=='ordered_single':
            u=self.student.single(f1,first.shape[-2:]);v=self.student.single(f2,second.shape[-2:])
            return torch.cat([x,u,v,(u-v).abs()],dim=1)
        zero=torch.zeros_like(x)
        return torch.cat([x,zero,zero,zero],dim=1)

    def forward(self,first,second):
        return outputs(self.head(self.features(first,second)))


def objective(out,data,weights):
    target,valid=targets(data)
    logits=out['state_logits'].float()
    if not bool(valid.any()):return logits.sum()*0
    ce=F.cross_entropy(logits,target,weight=weights.to(logits),reduction='none')
    # Fixed TRAIN-derived weights; no per-batch positive rebalance.
    normalizer=weights.to(logits)[target][valid].sum().clamp_min(1)
    ce=ce[valid].sum()/normalizer
    prob=logits.softmax(1)
    dice=[]
    for state in (1,2,3):
        t=(target==state)&valid;p=prob[:,state]*valid
        dice.append(1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1))
    return ce+.5*torch.stack(dice).mean()
