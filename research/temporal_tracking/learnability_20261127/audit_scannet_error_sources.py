"""Partition existing internal-validation errors without tuning thresholds or GT."""
import collections
import argparse
import hashlib
import json
import time
import torch
import train_scannet_second as run

SOURCE=run.ROOT/'work/temporal_scannet_duration_20261128_v1'
OUT=run.ROOT/'work/temporal_scannet_error_sources_20261128_v1'


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['control','consistent']);args=parser.parse_args()
    source=run.ROOT/'work/temporal_scannet_consistency_20261128_v1'/args.arm if args.arm else SOURCE
    out=run.ROOT/f'work/temporal_scannet_consistency_errors_{args.arm}_20261128_v1' if args.arm else OUT
    receipt_path=source/'RESULTS.json' if args.arm else source/'audit/RESULTS.json'
    receipt=json.loads(receipt_path.read_text(encoding='utf-8'))
    assert receipt['complete'] and receipt['full_validation_replay_exact']
    sha=hashlib.sha256((source/'last.pth').read_bytes()).hexdigest()
    assert sha==receipt['checkpoint_sha256']
    _,val=run.setup(); model,opt=run.model_optimizer()
    assert run.restore(source/'last.pth',model,opt)==(7000 if args.arm else 6000)
    model.eval(); out.mkdir(exist_ok=True)
    items=[(r,y,x) for r in val for y in (0,256) for x in (0,256)]
    counts={k:collections.Counter() for k in ('new','dem')}
    for i in range(0,len(items),2):
        d=run.batch(items[i:i+2]); cd,a,b=model(d['a'],d['b'])
        gate=cd[:,0]>=0; gt_change=d['cd']>0; valid=d['dv']>0
        pa=a[:,1:].argmax(1)+1; pb=b[:,1:].argmax(1)+1
        semantic={'new':(pa!=5)&(pb==5),'dem':(pa==5)&(pb!=5)}
        for task,other in [('new','dem'),('dem','new')]:
            c=counts[task]; gt=d[task]>0; s=semantic[task]; pred=gate&s
            fp=valid&pred&~gt; fn=valid&~pred&gt
            masks=dict(tp=valid&pred&gt,fp=fp,fn=fn,tn=valid&~pred&~gt,
                fp_unchanged=fp&~gt_change,
                fp_reverse=fp&gt_change&(d[other]>0),
                fp_other_change=fp&gt_change&(d[other]==0),
                fn_cd_only=fn&~gate&s,
                fn_semantic_only=fn&gate&~s,
                fn_both=fn&~gate&~s)
            for key,mask in masks.items():c[key]+=int(mask.sum())
        if (i+2)%200==0:
            run.write(out/'STATUS.json',dict(windows=i+2,total=len(items),time=time.time()))
    for task,c in counts.items():
        assert all(c[k]==receipt['metrics'][task][k] for k in ('tp','fp','fn','tn'))
        assert c['fp']==sum(c[k] for k in ('fp_unchanged','fp_reverse','fp_other_change'))
        assert c['fn']==sum(c[k] for k in ('fn_cd_only','fn_semantic_only','fn_both'))
    run.write(out/'RESULTS.json',dict(complete=True,checkpoint_sha256=sha,windows=len(items),
        existing_endpoint_counts_exact=True,partition_counts_reconcile=True,counts=counts,
        internal_development_only=True,thresholds_changed=False,gt_changed=False))
    print(json.dumps(counts,indent=2))


if __name__=='__main__':main()
