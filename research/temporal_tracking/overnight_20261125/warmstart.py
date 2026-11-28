"""Use preparation time for a common SECOND warm start, never as final accuracy evidence."""
from pathlib import Path
import json,time,random,argparse,collections
import numpy as np
import torch
from torch.utils.data import DataLoader,RandomSampler,WeightedRandomSampler
from train import WORK,StateModel,Pairs,seed_all,loss_function,save_json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--joint',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;seed_all()
    datasets=['second','s2looking','bandon'] if args.joint else ['second']
    files=[p for ds in datasets for p in sorted((WORK/'cache'/ds/'train').glob('*.npz')) if '.partial.' not in p.name]
    rows=[]
    for p in files:
        if args.joint:
            # Prepared cache names are atomically installed; opening every image here
            # would compete with preparation IO and would not improve supervision.
            rows.append(dict(cache=str(p),dataset=p.parents[1].name,id=p.stem))
            continue
        try:
            with np.load(p) as z:
                if not all(k in z.files for k in ('a','b','sem1','sem2','cd')):continue
        except Exception:continue
        rows.append(dict(cache=str(p),dataset=p.parents[1].name,id=p.stem))
    prefix='JOINT_WARMSTART' if args.joint else 'WARMSTART';steps=4000 if args.joint else 2000
    save_json(WORK/(prefix+'_PROTOCOL.json'),dict(created=time.time(),steps_planned=steps,batch=4,training_cache_paths=[r['cache'] for r in rows],
              source_counts=dict(collections.Counter(r['dataset'] for r in rows)),scope='fixed snapshot of prepared TRAIN only; common initialization only',test_images_read=0))
    data=Pairs(rows,True)
    generator=torch.Generator().manual_seed(20261125)
    if args.joint:
        freq=collections.Counter(r['dataset'] for r in rows);weights={'second':.3,'s2looking':.4,'bandon':.3}
        sampler=WeightedRandomSampler([weights[r['dataset']]/freq[r['dataset']] for r in rows],num_samples=steps*4,replacement=True,generator=generator)
    else:sampler=RandomSampler(data,replacement=True,num_samples=steps*4,generator=generator)
    loader=DataLoader(data,batch_size=4,sampler=sampler,num_workers=2,pin_memory=True,persistent_workers=True)
    m=StateModel('baseline').cuda();m.load_state_dict(torch.load(WORK/('initial_second.pth' if args.joint else 'initial.pth'),map_location='cpu'))
    optimizer=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler();history=[];started=time.time();m.train()
    for step,batch in enumerate(loader,1):
        b={k:v.cuda(non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda'):out=m(b['a'],b['b']);loss,_=loss_function(out,b,'baseline')
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite common warmstart loss')
        scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(m.parameters(),5.)
        scaler.step(optimizer);scaler.update()
        if step%25==0:
            row=dict(step=step,loss=float(loss.detach()),seconds=time.time()-started,samples=len(rows));history.append(row)
            save_json(WORK/(prefix+'_HISTORY.json'),history);save_json(WORK/'LIVE_STATUS.json',dict(variant=prefix,updated=time.time(),**row));print(row,flush=True)
    name='initial_joint' if args.joint else 'initial_second'
    torch.save(m.state_dict(),WORK/(name+'.tmp'));(WORK/(name+'.tmp')).replace(WORK/(name+'.pth'))
    save_json(WORK/('JOINT_WARMSTART_DONE.json' if args.joint else 'SECOND_WARMSTART_DONE.json'),dict(steps=step,seconds=time.time()-started,training_pairs=len(rows),completed=time.time()))

if __name__=='__main__':main()
