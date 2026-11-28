"""Native RGB detail path, zero-initialized; diagnostic smoke only."""
import json
import os
import shutil
import torch
from torch import nn
from torch.nn import functional as F
import train_event_zoom as z

e,t,m=z.e,z.t,z.m


class NativeDetail(nn.Module):
    def __init__(self,core,enabled):
        super().__init__();self.core=core;self.enabled=enabled
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(m.SEED)
            self.detail=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.GroupNorm(4,16),nn.ReLU(),
                nn.Conv2d(16,16,3,padding=1),nn.GroupNorm(4,16),nn.ReLU(),nn.Conv2d(16,32,1)).cuda()
            nn.init.zeros_(self.detail[-1].weight);nn.init.zeros_(self.detail[-1].bias)
        for p in self.detail.parameters():p.requires_grad=enabled

    def forward(self,first,second):
        core=self.core;paired=self.training and torch.is_grad_enabled()
        if paired:first,second=torch.cat([first,second]),torch.cat([second,first])
        with torch.no_grad():
            mean=first.new_tensor([.485,.456,.406])[None,:,None,None];std=first.new_tensor([.229,.224,.225])[None,:,None,None]
            base=core.student.base;f1=base._encode((first-mean)/std);f2=base._encode((second-mean)/std)
            fused=base._fuse(f1,f2);x=base.bottleneck(fused[4])
            for name,level in [('dec4',3),('dec3',2),('dec2',1),('dec1',0)]:x=getattr(base,name)(x,fused[level])
            x=F.interpolate(base.full(x),size=first.shape[-2:],mode='bilinear',align_corners=False)
        core.private_layer4.eval();core.private_single.eval()
        f1=list(f1);f2=list(f2);f1[4]=core.private_layer4(f1[3]);f2[4]=core.private_layer4(f2[3])
        u=core.private_single(f1,first.shape[-2:]);v=core.private_single(f2,second.shape[-2:])
        if self.enabled:
            u=u.float()+self.detail((first-mean)/std).float()
            v=v.float()+self.detail((second-mean)/std).float()
        out=t.r.j.outputs(core.head(torch.cat([x,u,v,(u-v).abs()],dim=1)))
        out.update(presence1=core.private_presence(u)[:,0].float(),presence2=core.private_presence(v)[:,0].float(),paired=paired)
        return out


def restore(enabled):
    core,opt,scaler=z.restore();model=NativeDetail(core,enabled)
    if enabled:opt.add_param_group(dict(params=list(model.detail.parameters()),lr=1e-4,weight_decay=1e-4))
    return model,opt,scaler


def main():
    out=m.ROOT/'work/temporal_native_detail_smoke_20261128_v1';out.mkdir(exist_ok=False)
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.enabled=False;torch.set_num_threads(2)
    m.b.tensors=m.e.recovery.slim_tensors
    records=json.loads(t.PREP.read_text('utf8'));samples=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records])
    order=z.c.order_for(2500,len(samples));data=m.b.to_device(torch.utils.data.default_collate([samples[i] for i in order[4000:4002]]))
    source_hash=m.b.digest(z.SOURCE/'frozen/last.pth');proof=[];shapes={}
    for enabled in [False,True]:
        repeats=[]
        for repeat in range(2):
            model,opt,scaler=restore(enabled);core=model.core;parent=m.tensor_digest(core.student);layer=m.tensor_digest(core.private_layer4)
            model.eval()
            with torch.no_grad(),torch.autocast('cuda'):
                baseline=core(data['a'],data['b']);actual=model(data['a'],data['b'])
                for k,v in baseline.items():
                    if torch.is_tensor(v):torch.testing.assert_close(v,actual[k],rtol=0,atol=0)
                normalized=(data['a']-data['a'].new_tensor([.485,.456,.406])[None,:,None,None])/data['a'].new_tensor([.229,.224,.225])[None,:,None,None]
                features=core.student.base._encode(normalized)
                shapes=dict(input=list(data['a'].shape),encoder=[list(v.shape) for v in features],detail=list(model.detail(normalized).shape),single=list(core.private_single(features,data['a'].shape[-2:]).shape))
            grads=[];losses=[]
            for step in range(2):
                model.train()
                def forward(amp):
                    with torch.autocast('cuda',enabled=amp):loss=e.p.objective(model(data['a'],data['b']),data,core.weights)
                    return loss,{}
                result=m.a.r.finite_step(forward,opt,scaler,[p for p in model.parameters() if p.requires_grad])
                grads.append(dict(first_conv=sum(float(p.grad.abs().sum()) for p in model.detail[0].parameters() if p.grad is not None),
                                  final_conv=sum(float(p.grad.abs().sum()) for p in model.detail[-1].parameters() if p.grad is not None)))
                losses.append(result['loss'])
            assert m.tensor_digest(core.student)==parent and m.tensor_digest(core.private_layer4)==layer
            if enabled:assert grads[0]['final_conv']>0 and grads[1]['first_conv']>0
            else:assert all(v['first_conv']==v['final_conv']==0 for v in grads)
            repeats.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('core.student.')})
            proof.append(dict(enabled=enabled,repeat=repeat,losses=losses,gradients=grads,initial_outputs_exact=True))
            del model,core,opt,scaler,features,baseline,actual;m.e.recovery.release()
        difference=max(float((repeats[0][k]-repeats[1][k]).abs().max()) for k in repeats[0]);assert difference==0
    assert m.b.digest(z.SOURCE/'frozen/last.pth')==source_hash
    m.save(out/'RESULTS.json',dict(passed=True,proof=proof,shapes=shapes,duplicate_two_step_exact=True,
        source_sha256=source_hash,source_unchanged=True,training_started=False,production_qualified=False,
        limitation='Runtime shapes and gradient reachability do not prove missing spatial information or accuracy gain.'))
    shutil.copy2(__file__,out/'source.py');print(json.dumps(dict(passed=True,shapes=shapes,proof=proof)),flush=True)


if __name__=='__main__':main()
