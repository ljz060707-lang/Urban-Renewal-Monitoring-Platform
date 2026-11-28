"""Matched6000-to7000 full-model semantic-consistency contrast, one GPU worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import torch
from torch.nn import functional as F
import train_scannet_second as run
from semantic_consistency_compatible import compatible_similarity

SOURCE=run.ROOT/'work/temporal_scannet_duration_20261128_v1'
OUT=run.ROOT/'work/temporal_scannet_consistency_20261128_v1'


def update(model,opt,items,coefficient):
    model.train();opt.zero_grad(set_to_none=True)
    d=run.batch(items);cd,a,b=model(d['a'],d['b'])
    terms=[]
    for logits,key in [(a,'sem1'),(b,'sem2')]:
        known=d[key]!=255;labels=d[key].long().masked_fill(~known,0)
        nll=-logits.log_softmax(1).gather(1,labels[:,None])[:,0]
        terms.append((nll*known).sum()/known.sum().clamp_min(1))
    pixels=F.binary_cross_entropy_with_logits(cd[:,0],d['cd'].float(),reduction='none')
    parts=[]
    for value in (0,1):
        mask=(d['valid']>0)&(d['cd']==value)
        if mask.any():parts.append(pixels[mask].mean())
    base=.5*sum(terms)+torch.stack(parts).mean()
    similarity,_=compatible_similarity(a,b,d)
    loss=base+coefficient*similarity
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.FCN.layer0[0].weight.grad.norm()>0
    opt.step()
    return dict(loss=float(loss.detach()),base=float(base.detach()),similarity=float(similarity.detach()))


def state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def exact(expected,model):return all(torch.equal(v,model.state_dict()[k].cpu()) for k,v in expected.items())


def prepare():
    receipt=json.loads((SOURCE/'audit/RESULTS.json').read_text(encoding='utf-8'))
    assert receipt['complete'] and receipt['full_validation_replay_exact']
    sha=hashlib.sha256((SOURCE/'last.pth').read_bytes()).hexdigest()
    assert sha==receipt['checkpoint_sha256']
    train,val=run.setup();items=run.schedule(train,7000)
    model,opt=run.model_optimizer()
    assert run.restore(SOURCE/'last.pth',model,opt)==6000
    return model,opt,items,val,sha


def smoke():
    model,opt,items,_,sha=prepare();folder=OUT/'smoke';folder.mkdir(parents=True,exist_ok=True)
    base_loss=run.update(model,opt,items[12000:12002]);expected=state(model)
    run.restore(SOURCE/'last.pth',model,opt)
    control=update(model,opt,items[12000:12002],0.)
    assert base_loss==control['loss'] and exact(expected,model)
    run.restore(SOURCE/'last.pth',model,opt)
    first=update(model,opt,items[12000:12002],1.)
    assert not exact(expected,model),'Treatment must change update'
    run.save(folder/'resume.pth',model,opt,6001)
    second=update(model,opt,items[12002:12004],1.);expected=state(model)
    assert run.restore(folder/'resume.pth',model,opt)==6001
    replay=update(model,opt,items[12002:12004],1.)
    assert second==replay and exact(expected,model)
    run.write(folder/'RESULTS.json',dict(complete=True,control_update_matches_original_exact=True,
        nonzero_treatment_resume_exact=True,treatment_changes_update=True,source_sha256=sha,
        first=first,second=second))
    print('Matched control and nonzero treatment resume checks passed',flush=True)


def train(arm):
    model,opt,items,val,sha=prepare()
    smoke=json.loads((OUT/'smoke/RESULTS.json').read_text(encoding='utf-8'))
    assert smoke['complete'] and smoke['source_sha256']==sha
    folder=OUT/arm;folder.mkdir(parents=True,exist_ok=True)
    assert not (folder/'RESULTS.json').exists()
    coefficient=0. if arm=='control' else 1.
    protocol=dict(arm=arm,start=6000,end=7000,coefficient=coefficient,source_sha256=sha,
        trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        loss_sha256=hashlib.sha256(Path(__file__).with_name('semantic_consistency_compatible.py').read_bytes()).hexdigest(),
        base_trainer_sha256=hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest(),
        lr=1e-4,batch_size=2,crop=256,all_parameters_trainable=True,
        exposures=[dict(id=r['id'],cache=r['cache'],y=y,x=x) for r,y,x in items[12000:]])
    if (folder/'PROTOCOL.json').exists():assert json.loads((folder/'PROTOCOL.json').read_text())==protocol
    else:run.write(folder/'PROTOCOL.json',protocol)
    start=run.restore(folder/'last.pth',model,opt) if (folder/'last.pth').exists() else 6000
    for i in range(start,7000):
        loss=update(model,opt,items[2*i:2*i+2],coefficient)
        if (i+1)%25==0:
            run.write(folder/'STATUS.json',dict(stage='training',step=i+1,end=7000,arm=arm,**loss,pid=os.getpid(),time=time.time()))
            print(arm,i+1,loss,flush=True)
        if (i+1)%250==0:run.save(folder/'last.pth',model,opt,i+1)
    run.write(folder/'STATUS.json',dict(stage='validation',step=7000,pid=os.getpid(),time=time.time()))
    metrics=run.evaluate(model,val)
    run.write(folder/'validation_7000.json',metrics)
    # Independent restore into a fresh model; same full validation counted again.
    del model,opt
    torch.cuda.empty_cache()
    model,opt=run.model_optimizer()
    assert run.restore(folder/'last.pth',model,opt)==7000
    replay=run.evaluate(model,val)
    assert replay==metrics
    run.write(folder/'RESULTS.json',dict(complete=True,step=7000,full_validation_replay_exact=True,
        checkpoint_sha256=hashlib.sha256((folder/'last.pth').read_bytes()).hexdigest(),metrics=metrics))
    run.write(folder/'STATUS.json',dict(stage='complete',step=7000,pid=os.getpid(),time=time.time()))


def pipeline():
    OUT.mkdir(parents=True,exist_ok=True)
    assert json.loads((OUT/'smoke/RESULTS.json').read_text())['complete']
    for arm in ['control','consistent']:
        with (OUT/f'{arm}.stdout.log').open('w',encoding='utf-8') as stdout,(OUT/f'{arm}.stderr.log').open('w',encoding='utf-8') as stderr:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--arm',arm],cwd=run.ROOT,
                stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            run.write(OUT/'STATUS.json',dict(stage='running',arm=arm,child_pid=child.pid,pid=os.getpid(),time=time.time()))
            code=child.wait()
            if code:raise RuntimeError(f'{arm} failed with exitcode{code}; no restart')
    results={arm:json.loads((OUT/arm/'RESULTS.json').read_text()) for arm in ['control','consistent']}
    protocols={arm:json.loads((OUT/arm/'PROTOCOL.json').read_text()) for arm in results}
    for p in protocols.values():p.pop('arm');p.pop('coefficient')
    assert protocols['control']==protocols['consistent']
    for task in ('new','dem','cd'):
        a,b=[results[arm]['metrics'][task] for arm in results]
        assert a['tp']+a['fn']==b['tp']+b['fn']
        assert sum(a[k] for k in ['tp','fp','fn','tn'])==sum(b[k] for k in ['tp','fp','fn','tn'])
    run.write(OUT/'RESULTS.json',dict(complete=True,matched_protocols=True,arms=results,
              production_weights_replaced=False))
    run.write(OUT/'STATUS.json',dict(stage='complete',time=time.time()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');parser.add_argument('--pipeline',action='store_true');parser.add_argument('--arm',choices=['control','consistent']);args=parser.parse_args()
    try:
        if args.check:smoke()
        elif args.pipeline:pipeline()
        else:
            assert args.arm
            train(args.arm)
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        run.write(OUT/f'FAILURE_{args.arm or "coordinator"}.json',dict(time=time.time(),traceback=traceback.format_exc()))
        raise
