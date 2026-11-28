"""Isolate native presence FPN from event FPN; preserve initial outputs and moments."""
import copy
import torch
from torch.nn import functional as F
import train_duration_control as run

m=run.m

class SplitPresence(run.e.PrivateEncoder):
    def forward(self,first,second):
        paired=self.training and torch.is_grad_enabled()
        if paired:first,second=torch.cat([first,second]),torch.cat([second,first])
        with torch.no_grad():
            mean=first.new_tensor([.485,.456,.406])[None,:,None,None]
            std=first.new_tensor([.229,.224,.225])[None,:,None,None]
            base=self.student.base;f1=base._encode((first-mean)/std);f2=base._encode((second-mean)/std)
            fused=base._fuse(f1,f2);x=base.bottleneck(fused[4])
            for name,level in [('dec4',3),('dec3',2),('dec2',1),('dec1',0)]:x=getattr(base,name)(x,fused[level])
            x=F.interpolate(base.full(x),size=first.shape[-2:],mode='bilinear',align_corners=False)
        self.private_layer4.eval();self.private_single.eval();self.presence_single.eval()
        f1=list(f1);f2=list(f2)
        f1[4]=self.private_layer4(f1[3]);f2[4]=self.private_layer4(f2[3])
        u=self.private_single(f1,first.shape[-2:]);v=self.private_single(f2,second.shape[-2:])
        out=run.t.r.j.outputs(self.head(torch.cat([x,u,v,(u-v).abs()],dim=1)))
        if self.split_enabled:
            pu=self.presence_single(f1,first.shape[-2:]);pv=self.presence_single(f2,second.shape[-2:])
        else:pu,pv=u,v
        out.update(presence1=self.private_presence(pu)[:,0].float(),presence2=self.private_presence(pv)[:,0].float(),paired=paired)
        return out

def restore(enabled):
    model,opt,scaler=run.restore()
    model.__class__=SplitPresence
    model.presence_single=copy.deepcopy(model.private_single)
    model.split_enabled=enabled
    for p in model.presence_single.parameters():p.requires_grad_(enabled)
    if enabled:
        # Clone the inherited shared-FPN Adam moments, not a fresh optimizer.
        original=list(model.private_single.parameters());cloned=list(model.presence_single.parameters())
        assert len(original)==len(cloned)
        group=next(g for g in opt.param_groups if any(p is original[0] for p in g['params']))
        options={k:copy.deepcopy(v) for k,v in group.items() if k!='params'}
        opt.add_param_group(dict(options,params=cloned))
        for p,q in zip(original,cloned):
            assert p in opt.state
            opt.state[q]=copy.deepcopy(opt.state[p])
            assert float(opt.state[q]['step'])==3500
    return model,opt,scaler
