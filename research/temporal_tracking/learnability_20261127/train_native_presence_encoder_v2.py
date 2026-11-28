"""Matched SN7 native-presence recovery: decoder-only versus full encoder.

Finite500 updates per arm; no changes to original pixel supervision. Presence
state masks are diagnostic and do not claim physical building identity.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse
import copy
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
import native_feature_transfer as prior
from deterministic_fpn import install

m=prior.m
OUT=m.ROOT/'work/temporal_native_presence_encoder_20261129_v2'


class NativePresence(torch.nn.Module):
    def __init__(self,parent,full):
        super().__init__()
        base=parent.student.base
        self.stem=copy.deepcopy(base.stem);self.pool=copy.deepcopy(base.pool)
        for name in ('layer1','layer2','layer3'):setattr(self,name,copy.deepcopy(getattr(base,name)))
        self.layer4=copy.deepcopy(parent.private_layer4)
        self.single=copy.deepcopy(parent.private_single);self.presence=copy.deepcopy(parent.private_presence)
        install(self.single)
        for name,p in self.named_parameters():p.requires_grad_(full or name.startswith(('single.','presence.')))

    def forward(self,x):
        mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
        std=x.new_tensor([.229,.224,.225])[None,:,None,None]
        a=self.stem((x-mean)/std);b=self.layer1(self.pool(a));c=self.layer2(b);d=self.layer3(c);e=self.layer4(d)
        return self.presence(self.single([a,b,c,d,e],x.shape[-2:]))[:,0].float()


def setup():
    prior.prior.base.safe_json.install(m)
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261128);m.b.tensors=m.e.recovery.slim_tensors
    records=json.loads(prior.t.PREP.read_text(encoding='utf-8'))
    audit=json.loads((m.ROOT/'work/temporal_stable_tiny_bottlenecks_20261128_v1/PROTOCOL.json').read_text(encoding='utf-8'))
    for path,digest in audit['cache_sha256'].items():assert m.b.digest(path)==digest
    train=prior.t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records])
    rows=json.loads((m.b.OLD/'manifest.json').read_text(encoding='utf-8'))
    val=m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']=='sn7' and r['split']=='validation']))
    return records,train,val


def build(full):
    parent,opt,scaler=prior.restore(False);del opt,scaler
    model=NativePresence(parent,full).cuda().eval()
    return model,parent


def update(model,opt,scaler,d):
    # BN running statistics stay fixed in both arms; parameters can still learn.
    model.eval()
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):
            losses=[]
            for image,label in [('a','presence1'),('b','presence2')]:
                logits=model(d[image]);known=(d[label]==0)|(d[label]==1)
                losses.append(m.b.old.binary_loss(logits,(d[label]==1).float(),known))
            loss=torch.stack(losses).mean()
        return loss,{}
    return m.a.r.finite_step(forward,opt,scaler,[p for p in model.parameters() if p.requires_grad])


@torch.no_grad()
def evaluate(model,samples):
    counts={k:np.zeros(4,np.int64) for k in ('presence1','presence2','stable','new','dem')}
    tiny=np.zeros(4,np.int64)
    for batch in torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0):
        d=m.b.to_device(batch)
        with torch.autocast('cuda'):a=model(d['a'])>=0;b=model(d['b'])>=0
        predictions=dict(presence1=a,presence2=b,stable=a&b,new=~a&b,dem=a&~b)
        for k,p in predictions.items():
            v=((d[k]==0)|(d[k]==1)) if k.startswith('presence') else d['sv' if k=='stable' else 'dv']>0
            g=d[k]==1
            counts[k]+=np.array([int((p&g&v).sum()),int((p&~g&v).sum()),int((~p&g&v).sum()),int((~p&~g&v).sum())])
        pp=predictions['dem'].cpu().numpy();gg=((d['dem']==1)&(d['dv']>0)).cpu().numpy()
        for p,g in zip(pp,gg):
            labels,n=ndimage.label(g,np.ones((3,3)));sizes=np.bincount(labels.ravel());hits=np.bincount(labels[p],minlength=n+1)
            for k in range(1,n+1):
                if sizes[k]<=16:tiny+=[hits[k],sizes[k],1,int(hits[k]>0)]
    return dict(metrics={k:m.b.old.scores(v) for k,v in counts.items()},tiny_dem=dict(zip(('tp','pixels','fragments','hit_fragments'),map(int,tiny))),
                scope='Native per-date labels; events from two thresholded presence predictions, not old event heads or identity-qualified events')


def arm(name):
    records,train,val=setup();full=name=='full_encoder';folder=OUT/name;folder.mkdir(parents=True,exist_ok=False)
    model,parent=build(full)
    sample=m.b.to_device(torch.utils.data.default_collate([train[0],train[1]]))
    parent.eval()
    with torch.no_grad(),torch.autocast('cuda'):
        original=parent(sample['a'],sample['b'])
        for image,key in [('a','presence1'),('b','presence2')]:
            assert torch.equal(model(sample[image]),original[key])
    del parent
    initial=evaluate(model,val)
    reference=json.loads((m.ROOT/'work/temporal_native_feature_transfer_event_sizes_20261128_v1/RESULTS.json').read_text(encoding='utf-8'))['arms']['control']['validation']['native_presence_known']
    for key in ('presence1','presence2'):assert initial['metrics'][key]==reference[key]
    m.save(folder/'initial.json',initial)
    generator=np.random.default_rng(20261128);order=generator.integers(0,len(train),size=1000).tolist()
    m.save(folder/'PROTOCOL.json',dict(arm=name,updates=500,lr=1e-4,order=order,
        initial_presence_exact=True,initial_amp_scale=512.,gradient_clip_norm=5.,retry="same batch FP32 on nonfinite AMP; no skipped updates",bn_running_statistics_frozen=True,full_encoder=full,
        windows_sha256=m.b.digest(prior.t.PREP),trainer_sha256=m.b.digest(Path(__file__)),
        source_model_sha256=m.b.digest(prior.SOURCE),original_gt=True,threshold=.5,
        objective='Mean of two native-presence masked binary losses; identical in both arms'))
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    retries=0
    before=model.stem[0].weight.detach().clone()
    for step in range(1,501):
        batch=m.b.to_device(torch.utils.data.default_collate([train[k] for k in order[2*(step-1):2*step]]))
        result=update(model,opt,scaler,batch)
        loss=result["loss"];retries+=int(result["fp32_retry"])
        if step==1:
            assert (not torch.equal(before,model.stem[0].weight))==full
            m.save(folder/'GRADIENT_CHECK.json',dict(complete=True,encoder_updated=full,loss=loss))
        if step%25==0:m.status(folder,'training',step=step,end=500,loss=loss,fp32_retries=retries)
        if step%250==0:
            tmp=folder/'checkpoint.tmp'
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),step=step,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),tmp)
            os.replace(tmp,folder/'last.pth')
    final=evaluate(model,val);state=torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
    model.load_state_dict(state['model']);assert evaluate(model,val)==final
    m.save(folder/'RESULTS.json',dict(complete=True,initial=initial,final=final,checkpoint_replay_exact=True,fp32_retries=retries,
                                    checkpoint_sha256=m.b.digest(folder/'last.pth')))
    m.status(folder,'complete',step=500)


def pipeline():
    OUT.mkdir(exist_ok=False)
    for name in ('decoder_only','full_encoder'):
        with (OUT/(name+'.stdout.log')).open('w') as out,(OUT/(name+'.stderr.log')).open('w') as err:
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--arm',name],cwd=m.ROOT,
                stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            m.status(OUT,'running',arm=name,child_pid=p.pid)
            assert p.wait()==0, name+' failed; no automatic restart'
    a=json.loads((OUT/'decoder_only/RESULTS.json').read_text());b=json.loads((OUT/'full_encoder/RESULTS.json').read_text())
    assert a['initial']==b['initial']
    pa=json.loads((OUT/'decoder_only/PROTOCOL.json').read_text());pb=json.loads((OUT/'full_encoder/PROTOCOL.json').read_text())
    for p in (pa,pb):
        for k in ('arm','full_encoder'):p.pop(k)
    assert pa==pb
    m.save(OUT/'RESULTS.json',dict(complete=True,matched_protocols=True,decoder_only=a,full_encoder=b,production_weights_replaced=False))
    m.status(OUT,'complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['decoder_only','full_encoder']);args=p.parse_args()
    try:arm(args.arm) if args.arm else pipeline()
    except Exception:
        OUT.mkdir(exist_ok=True);(OUT/('FAILURE_'+str(args.arm)+'.json')).write_text(json.dumps({'traceback':traceback.format_exc()}),encoding='utf-8')
        raise
