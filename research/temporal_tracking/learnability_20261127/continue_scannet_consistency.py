"""Extend both matched arms7000-to10000 without changing their objectives."""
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
import train_scannet_consistency as paired

run=paired.run
SOURCE=paired.OUT
OUT=run.ROOT/'work/temporal_scannet_consistency_duration_20261128_v1'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(arm):
    summary=json.loads((SOURCE/'RESULTS.json').read_text())
    assert summary['complete'] and summary['matched_protocols']
    folder=SOURCE/arm;receipt=summary['arms'][arm]
    assert receipt['full_validation_replay_exact'] and sha(folder/'last.pth')==receipt['checkpoint_sha256']
    protocol=json.loads((folder/'PROTOCOL.json').read_text())
    assert sha(Path(paired.__file__))==protocol['trainer_sha256']
    assert sha(Path(run.__file__))==protocol['base_trainer_sha256']
    assert sha(Path(__file__).with_name('semantic_consistency_compatible.py'))==protocol['loss_sha256']
    train,val=run.setup();items=run.schedule(train,10000)
    expected=[dict(id=r['id'],cache=r['cache'],y=y,x=x) for r,y,x in items[12000:14000]]
    assert expected==protocol['exposures']
    model,opt=run.model_optimizer();assert run.restore(folder/'last.pth',model,opt)==7000
    return model,opt,items,val,receipt,protocol


def work(arm,check=False):
    model,opt,items,val,source,previous=prepare(arm)
    coefficient=previous['coefficient'];folder=OUT/arm;folder.mkdir(parents=True,exist_ok=True)
    if check:
        first=paired.update(model,opt,items[14000:14002],coefficient);expected=paired.state(model)
        run.restore(SOURCE/arm/'last.pth',model,opt)
        repeated=paired.update(model,opt,items[14000:14002],coefficient)
        assert first==repeated and paired.exact(expected,model)
        run.write(folder/'CHECK.json',dict(complete=True,step7001_repeat_exact=True,source_sha256=source['checkpoint_sha256'],loss=first))
        print(arm,'step7001 exact',flush=True);return
    checked=json.loads((folder/'CHECK.json').read_text());assert checked['step7001_repeat_exact'] and checked['source_sha256']==source['checkpoint_sha256']
    assert not (folder/'RESULTS.json').exists()
    protocol=dict(arm=arm,coefficient=coefficient,start=7000,end=10000,
        source_sha256=source['checkpoint_sha256'],parent_protocol_sha256=sha(SOURCE/arm/'PROTOCOL.json'),
        cumulative_common_source_sha256=previous['source_sha256'],trainer_sha256=sha(Path(__file__)),
        paired_trainer_sha256=sha(Path(paired.__file__)),base_trainer_sha256=sha(Path(run.__file__)),
        loss_sha256=previous['loss_sha256'],lr=1e-4,batch_size=2,crop=256,
        exposures=[dict(id=r['id'],cache=r['cache'],y=y,x=x) for r,y,x in items[14000:]])
    if (folder/'PROTOCOL.json').exists():assert json.loads((folder/'PROTOCOL.json').read_text())==protocol
    else:run.write(folder/'PROTOCOL.json',protocol)
    run.write(folder/'validation_7000.json',source['metrics'])
    start=run.restore(folder/'last.pth',model,opt) if (folder/'last.pth').exists() else 7000
    for i in range(start,10000):
        loss=paired.update(model,opt,items[2*i:2*i+2],coefficient)
        if (i+1)%25==0:
            run.write(folder/'STATUS.json',dict(stage='training',step=i+1,end=10000,arm=arm,**loss,pid=os.getpid(),time=time.time()))
            print(arm,i+1,loss,flush=True)
        if (i+1)%250==0:run.save(folder/'last.pth',model,opt,i+1)
        if (i+1)%1000==0:
            run.save(folder/f'step_{i+1}.pth',model,opt,i+1)
            run.write(folder/'STATUS.json',dict(stage='validation',step=i+1,end=10000,pid=os.getpid(),time=time.time()))
            metrics=run.evaluate(model,val);run.write(folder/f'validation_{i+1}.json',metrics)
    del model,opt;torch.cuda.empty_cache()
    model,opt=run.model_optimizer();assert run.restore(folder/'last.pth',model,opt)==10000
    assert run.evaluate(model,val)==metrics
    run.write(folder/'RESULTS.json',dict(complete=True,step=10000,full_validation_replay_exact=True,metrics=metrics,checkpoint_sha256=sha(folder/'last.pth')))
    run.write(folder/'STATUS.json',dict(stage='complete',step=10000,time=time.time()))


def pipeline():
    OUT.mkdir(exist_ok=True)
    for arm in ('control','consistent'):
        assert json.loads((OUT/arm/'CHECK.json').read_text())['complete']
        with (OUT/f'{arm}.stdout.log').open('w',encoding='utf-8') as stdout,(OUT/f'{arm}.stderr.log').open('w',encoding='utf-8') as stderr:
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--arm',arm],cwd=run.ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
            run.write(OUT/'STATUS.json',dict(stage='running',arm=arm,child_pid=p.pid,pid=os.getpid(),time=time.time()))
            code=p.wait()
            if code:raise RuntimeError(f'{arm} failed: {code}; no restart')
    results={a:json.loads((OUT/a/'RESULTS.json').read_text()) for a in ('control','consistent')}
    protocols={a:json.loads((OUT/a/'PROTOCOL.json').read_text()) for a in results}
    for p in protocols.values():
        for k in ('arm','coefficient','source_sha256','parent_protocol_sha256'):p.pop(k)
    assert protocols['control']==protocols['consistent']
    run.write(OUT/'RESULTS.json',dict(complete=True,matched_cumulative_contrast=True,arms=results,production_weights_replaced=False))
    run.write(OUT/'STATUS.json',dict(stage='complete',time=time.time()))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['control','consistent']);parser.add_argument('--check',action='store_true');parser.add_argument('--pipeline',action='store_true');args=parser.parse_args()
    try:
        if args.pipeline:pipeline()
        else:
            assert args.arm;work(args.arm,args.check)
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True)
        run.write(OUT/f'FAILURE_{args.arm or "pipeline"}.json',dict(traceback=traceback.format_exc(),time=time.time()))
        raise
