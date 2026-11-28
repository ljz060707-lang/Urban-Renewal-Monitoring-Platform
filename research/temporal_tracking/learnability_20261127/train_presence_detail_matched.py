"""Finite matched native/full-resolution presence study on original TRAIN data."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
import torch
import train_native_presence_encoder_v2 as run
import native_presence_detail as detail

OUT=run.m.ROOT/'work/temporal_presence_detail_matched_20261129_v1'
END=3000


def arm(name):
    records,train,val=run.setup();folder=OUT/name;folder.mkdir(exist_ok=False)
    model,parent=detail.build() if name=='detail' else run.build(True)
    sample=run.m.b.to_device(torch.utils.data.default_collate([train[0],train[1]]));parent.eval()
    with torch.no_grad(),torch.autocast('cuda'):
        original=parent(sample['a'],sample['b'])
        for image,key in [('a','presence1'),('b','presence2')]:assert torch.equal(model(sample[image]),original[key])
    del parent
    initial=run.evaluate(model,val)
    reference=json.loads((run.OUT/'RESULTS.json').read_text(encoding='utf-8'))['full_encoder']['initial']
    assert initial==reference
    order=np.random.default_rng(20261129).integers(0,len(train),size=2*END).tolist()
    run.m.save(folder/'PROTOCOL.json',dict(arm=name,updates=END,order=order,lr=3e-4,
        final_lr=3e-5,schedule='cosine',batch=2,bn_statistics_frozen=True,augmentation=False,
        objective='Same native presence BCE(pos_weight=2)+Dice per date; mean of both dates',
        seed=20261129,initial_exact=True,windows_sha256=run.m.b.digest(run.prior.t.PREP),
        native_source_sha256=run.m.b.digest(Path(run.__file__)),detail_source_sha256=run.m.b.digest(Path(detail.__file__)),
        trainer_sha256=run.m.b.digest(Path(__file__)),original_gt=True,selection='Fixed final endpoint; internal validation only'))
    run.m.save(folder/'initial.json',initial)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=END,eta_min=3e-5)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.);retries=0;history=[]
    for step in range(1,END+1):
        d=run.m.b.to_device(torch.utils.data.default_collate([train[k] for k in order[2*(step-1):2*step]]))
        result=run.update(model,opt,scaler,d);retries+=int(result['fp32_retry']);scheduler.step()
        if step%100==0:run.m.status(folder,'training',step=step,end=END,loss=result['loss'],fp32_retries=retries)
        if step%1000==0:
            checkpoint=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),step=step,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
            torch.save(checkpoint,folder/'last.tmp');os.replace(folder/'last.tmp',folder/'last.pth');del checkpoint
            scores=run.evaluate(model,val);history.append(dict(step=step,evaluation=scores))
            run.m.save(folder/'history.json',history)
    final=history[-1]['evaluation'];checkpoint=torch.load(folder/'last.pth',map_location='cpu');model.load_state_dict(checkpoint['model']);del checkpoint
    assert run.evaluate(model,val)==final
    run.m.save(folder/'RESULTS.json',dict(complete=True,initial=initial,final=final,
        checkpoint_replay_exact=True,checkpoint_sha256=run.m.b.digest(folder/'last.pth'),fp32_retries=retries))
    run.m.status(folder,'complete')


def main():
    OUT.mkdir(exist_ok=False)
    for name in ('native','detail'):
        with (OUT/(name+'.stdout.log')).open('w') as out,(OUT/(name+'.stderr.log')).open('w') as err:
            p=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--arm',name],cwd=run.m.ROOT,
                stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            run.m.status(OUT,'running',arm=name,child_pid=p.pid)
            assert p.wait()==0,name+' failed'
    a=json.loads((OUT/'native/RESULTS.json').read_text(encoding='utf-8'))
    b=json.loads((OUT/'detail/RESULTS.json').read_text(encoding='utf-8'));assert a['initial']==b['initial']
    protocols=[json.loads((OUT/name/'PROTOCOL.json').read_text(encoding='utf-8')) for name in ('native','detail')]
    for p in protocols:p.pop('arm')
    assert protocols[0]==protocols[1]
    run.m.save(OUT/'RESULTS.json',dict(complete=True,matched_protocols=True,native=a,detail=b,production_weights_replaced=False))
    run.m.status(OUT,'complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['native','detail']);args=p.parse_args()
    try:arm(args.arm) if args.arm else main()
    except Exception:
        OUT.mkdir(exist_ok=True);run.m.save(OUT/('FAILURE_'+str(args.arm)+'.json'),dict(traceback=traceback.format_exc()));raise
