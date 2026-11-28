"""SECOND-only full SCanNet baseline, original GT and fixed internal split.

Adaptation, not a reproduction of the paper score: 256 crops, AdamW,
semantic CE plus balanced binary CD BCE, no pseudo labels or similarity loss.
All network parameters train; only ImageNet initialization is used.
"""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import argparse
import copy
import hashlib
import json
import pathlib
import random
import time
import sys
import numpy as np
import torch
from torch.nn import functional as F
from check_scannet_runtime import ROOT, REVIEW
from deterministic_fpn import Bilinear
import models.SCanNet as official


class FunctionalProxy:
    def __getattr__(self, name):
        return getattr(F, name)

    def upsample(self, x, size, mode):
        assert mode == 'bilinear'
        return Bilinear.apply(x, size)


# Preserve official source files; only replace atomic interpolation backward.
official.F = FunctionalProxy()


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def setup():
    torch.set_num_threads(4)
    torch.manual_seed(20261128)
    random.seed(20261128)
    np.random.seed(20261128)
    torch.backends.cudnn.enabled = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    for row in json.loads((REVIEW/'SOURCE_RECEIPT.json').read_text(encoding='utf-8')):
        if row['repository'] == 'DingLei14/SCanNet':
            assert hashlib.sha256((REVIEW/'sources/SCanNet'/row['path']).read_bytes()).hexdigest() == row['sha256']
    weights = pathlib.Path(torch.hub.get_dir())/'checkpoints/resnet34-b627a593.pth'
    assert hashlib.sha256(weights.read_bytes()).hexdigest() == 'b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f'
    rows = json.loads((ROOT/'work/temporal_20261125/manifest.json').read_text(encoding='utf-8'))
    train = sorted([r for r in rows if r['dataset']=='second' and r['split']=='train'], key=lambda r:r['id'])
    val = sorted([r for r in rows if r['dataset']=='second' and r['split']=='validation'], key=lambda r:r['id'])
    assert len(train)==2668 and len(val)==300
    assert not ({r['id'] for r in train} & {r['id'] for r in val})
    return train, val


def model_optimizer():
    model = official.SCanNet(input_size=256).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    return model, opt


def batch(items):
    arrays=[]
    for row,y,x in items:
        with np.load(row['cache']) as z:
            d={k:z[k][y:y+256,x:x+256].copy() for k in ('a','b','sem1','sem2','cd','valid','dv','new','dem')}
        assert d['a'].shape == (256,256,3)
        for key in ('sem1','sem2'):
            assert set(np.unique(d[key])).issubset({1,2,3,4,5,6,255})
        valid=d['dv']>0
        assert np.array_equal(d['new']>0,(d['cd']>0)&(d['sem1']!=5)&(d['sem2']==5)&valid)
        assert np.array_equal(d['dem']>0,(d['cd']>0)&(d['sem1']==5)&(d['sem2']!=5)&valid)
        for key,mean,std in [('a',[113.40,114.08,116.45],[48.30,46.27,48.14]),('b',[111.07,114.04,118.18],[49.41,47.01,47.94])]:
            d[key]=((d[key].astype('float32')-np.array(mean,dtype='float32'))/np.array(std,dtype='float32')).transpose(2,0,1)
        arrays.append(d)
    return {k:torch.from_numpy(np.stack([d[k] for d in arrays])).cuda() for k in arrays[0]}


def schedule(train, steps):
    rng=np.random.default_rng(20261128)
    indices=[]
    while len(indices)<steps*2:
        indices.extend(rng.permutation(len(train)).tolist())
    # Separate RNG makes crop/order prefixes invariant to requested step budget.
    crops=np.random.default_rng(20261129).integers(0,257,size=(steps*2,2))
    return [(train[i],int(y),int(x)) for i,(y,x) in zip(indices[:steps*2],crops)]


def update(model,opt,items):
    model.train(); opt.zero_grad(set_to_none=True)
    d=batch(items); cd,a,b=model(d['a'],d['b'])
    terms=[]
    for logits,key in [(a,'sem1'),(b,'sem2')]:
        known=d[key]!=255
        labels=d[key].long().masked_fill(~known,0)
        nll=-logits.log_softmax(1).gather(1,labels[:,None])[:,0]
        terms.append((nll*known).sum()/known.sum().clamp_min(1))
    pixels=F.binary_cross_entropy_with_logits(cd[:,0],d['cd'].float(),reduction='none')
    parts=[]
    for value in (0,1):
        mask=(d['valid']>0)&(d['cd']==value)
        if mask.any(): parts.append(pixels[mask].mean())
    loss=.5*sum(terms)+torch.stack(parts).mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.FCN.layer0[0].weight.grad.norm()>0
    opt.step()
    return float(loss.detach())


def save(path,model,opt,step):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),step=step,
                    torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),tmp)
    os.replace(tmp,path)


def restore(path,model,opt):
    state=torch.load(path,map_location='cpu')
    model.load_state_dict(state['model']); opt.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng']); torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state['step']


@torch.no_grad()
def evaluate(model,val):
    model.eval(); counts={k:np.zeros(4,dtype=np.int64) for k in ('new','dem','cd')}
    items=[(r,y,x) for r in val for y in (0,256) for x in (0,256)]
    for i in range(0,len(items),2):
        d=batch(items[i:i+2]); cd,a,b=model(d['a'],d['b'])
        changed=cd[:,0]>=0
        # Official-style semantic argmax excludes the unknown class0.
        pa=a[:,1:].argmax(1)+1; pb=b[:,1:].argmax(1)+1
        preds={'new':changed&(pa!=5)&(pb==5),'dem':changed&(pa==5)&(pb!=5),'cd':changed}
        for k,p in preds.items():
            v=d['valid' if k=='cd' else 'dv']>0; t=d[k]>0
            counts[k]+=np.array([int((p&t&v).sum()),int((p&~t&v).sum()),int((~p&t&v).sum()),int((~p&~t&v).sum())])
    result={}
    for k,c in counts.items():
        tp,fp,fn,tn=map(int,c)
        result[k]=dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))
    return result


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--smoke',action='store_true'); parser.add_argument('--steps',type=int,default=1000)
    args=parser.parse_args(); train,val=setup()
    out=ROOT/'work'/('temporal_scannet_second_smoke_20261128_v1' if args.smoke else 'temporal_scannet_second_20261128_v1')
    out.mkdir(parents=True,exist_ok=True)
    assert not (out/'COMPLETE.json').exists(), 'Completed run must not be overwritten'
    model,opt=model_optimizer(); exposures=schedule(train,max(3,args.steps))
    if args.smoke:
        losses=[update(model,opt,exposures[0:2])]; save(out/'resume.pth',model,opt,1)
        losses.append(update(model,opt,exposures[2:4]))
        expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        restore(out/'resume.pth',model,opt)
        replay=update(model,opt,exposures[2:4])
        exact=all(torch.equal(v,model.state_dict()[k].cpu()) for k,v in expected.items())
        assert exact and replay==losses[1], 'Checkpoint continuation mismatch'
        write(out/'COMPLETE.json',dict(complete=True,real_train_batches=True,checkpoint_replay_exact=exact,losses=losses,replay_loss=replay,unknown_semantics_preserved=True))
        print('REAL DATA AND EXACT RESUME CHECK PASSED',flush=True); return
    smoke=json.loads((ROOT/'work/temporal_scannet_second_smoke_20261128_v1/COMPLETE.json').read_text(encoding='utf-8'))
    assert smoke['checkpoint_replay_exact']
    protocol=dict(steps=args.steps,batch_size=2,crop=256,all_parameters_trainable=True,lr=1e-4,
          loss='0.5*(semantic_CE_A+semantic_CE_B)+balanced_binary_CD_BCE',pseudo_labels=False,similarity_loss=False,
          source_commit='9c80d463bd0ca8cacca68b71c8b9adb7efd9f7a3',official_score_reproduction=False,
          validation='internal development, all300 pairs as1200 fixed256 windows',
          trainer_sha256=hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
          source_receipt_sha256=hashlib.sha256((REVIEW/'SOURCE_RECEIPT.json').read_bytes()).hexdigest(),
          manifest_sha256=hashlib.sha256((ROOT/'work/temporal_20261125/manifest.json').read_bytes()).hexdigest(),
          exposures=[dict(id=r['id'],cache=r['cache'],y=y,x=x) for r,y,x in exposures[:args.steps*2]])
    if (out/'PROTOCOL.json').exists():
        assert json.loads((out/'PROTOCOL.json').read_text(encoding='utf-8'))==protocol
    else:
        write(out/'PROTOCOL.json',protocol)
    start=restore(out/'last.pth',model,opt) if (out/'last.pth').exists() else 0
    if not (out/'initial.json').exists():
        assert start==0
        write(out/'STATUS.json',dict(stage='initial_full_validation',step=0,total=args.steps,pid=os.getpid(),time=time.time()))
        write(out/'initial.json',evaluate(model,val))
    for step in range(start,args.steps):
        loss=update(model,opt,exposures[step*2:step*2+2])
        if (step+1)%10==0:
            write(out/'STATUS.json',dict(stage='training',step=step+1,total=args.steps,loss=loss,pid=os.getpid(),time=time.time()))
            print(f'step={step+1} loss={loss:.6f}',flush=True)
        if (step+1)%250==0 or step+1==args.steps:
            save(out/'last.pth',model,opt,step+1)
            save(out/f'step_{step+1}.pth',model,opt,step+1)
            write(out/'STATUS.json',dict(stage='validation',step=step+1,pid=os.getpid(),time=time.time()))
            write(out/f'validation_{step+1}.json',evaluate(model,val))
    write(out/'COMPLETE.json',dict(complete=True,step=args.steps,production_weights_replaced=False))


if __name__=='__main__':
    main()
