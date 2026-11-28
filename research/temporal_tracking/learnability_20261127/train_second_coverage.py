"""Matched1500-step SECOND source coverage comparison; all original GT retained."""
import argparse
import collections
import json
import os
import shutil
import time
import traceback
from pathlib import Path
import numpy as np
import torch
import train_mixed_small_recovery as base
import second_partial_unweighted as partial

e,t,m=base.e,base.t,base.m
START,END=2000,3500
CONTROL=m.ROOT/'work/temporal_mixed_small_20261128_v2/control'


def update(model,opt,scaler,sn7,second,order,second_order,step):
    data=m.b.to_device(torch.utils.data.default_collate([sn7[i] for i in order[(step-1)*2:step*2]]))
    offset=(step-START-1)*2
    extra=m.b.to_device(torch.utils.data.default_collate([second[i] for i in second_order[offset:offset+2]]))
    labels=t.p.paired_data(extra,True)
    model.train()
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):
            a=e.p.objective(model(data['a'],data['b']),data,model.weights)
            out=model(extra['a'],extra['b']);assert out['paired']
            out=dict(out,paired=False)
            b=partial.objective(out,labels)
        return a+.5*b,dict(sn7_loss=float(a.detach()),second_loss=float(b.detach()))
    return m.a.r.finite_step(forward,opt,scaler,[p for p in model.parameters() if p.requires_grad])


@torch.no_grad()
def second_eval(model,loader,work,label):
    model.eval();counts=collections.defaultdict(lambda:np.zeros(4,np.int64))
    for i,batch in enumerate(loader):
        data=m.b.to_device(batch)
        with torch.autocast('cuda'):out=model(data['a'],data['b'])
        mask=(data['valid']>0)&(data['dv']>0)
        for task in ['new','dem']:
            p=out[task].float().sigmoid()>=.5;g=data[task]==1
            counts[task]+=np.array([int((p&g&mask).sum()),int((p&~g&mask).sum()),int((~p&g&mask).sum()),int((~p&~g&mask).sum())])
        if (i+1)%64==0:m.status(work,'evaluating_second',evaluation=label,batches=i+1,total_batches=len(loader))
    return {k:m.b.old.scores(v) for k,v in counts.items()}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--arm',choices=['subset','expanded'],required=True);args=parser.parse_args()
    work=m.ROOT/'work'/('temporal_second_coverage_'+args.arm+'_'+('smoke_' if args.smoke else '')+'20261128_v1')
    work.mkdir(exist_ok=False);base.safe_json.install(m)
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
        m.b.tensors=m.e.recovery.slim_tensors
        source=base.SOURCE/'frozen/last.pth';source_hash=m.b.digest(source)
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        m.save(work/'LOSS_CHECK.json',partial.check())
        records=json.loads(t.PREP.read_text('utf8'))
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        byid={r['id']:r for r in rows if r['dataset']=='second'}
        assert json.loads((m.ROOT/'work/temporal_second_full_preparation_20261128_v1/RESULTS.json').read_text('utf8'))['complete']
        receipt_path=m.ROOT/('work/temporal_second_joint_20261128_v2/SECOND_WINDOWS.json' if args.arm=='subset' else 'work/temporal_second_full_preparation_20261128_v1/WINDOWS.json')
        receipts=json.loads(receipt_path.read_text('utf8'))
        second_records=[(byid[r['id']],r) for r in receipts]
        for row,r in [(v['row'],v['receipt']) for v in records]+second_records:
            assert row['split']=='train' and m.b.digest(row['cache'])==r['cache_sha256']
        sn7=t.r.x.FixedWindows([(v['row'],v['receipt']) for v in records]);second=t.r.x.FixedWindows(second_records)
        assert len(sn7)==1024 and len(second)==(256 if args.arm=='subset' else 2668)
        order=base.c.order_for(END,len(sn7));second_order=base.c.order_for(END-START,len(second))
        m.save(work/'SECOND_WINDOWS.json',receipts);m.save(work/'EXPOSURES.json',dict(sn7=order[START*2:],second=second_order))
        hashes=json.loads((base.SOURCE/'SOURCE_RECEIPT.json').read_text('utf8'))
        for name,digest in hashes.items():assert m.b.digest(m.ROOT/name)==digest
        for path in [m.ROOT/k for k in hashes]+[Path(__file__),Path(base.__file__),Path(partial.__file__),Path(base.safe_json.__file__)]:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        m.save(work/'PROTOCOL.json',dict(start=START,end=END,source_sha256=source_hash,arm=args.arm,receipt_sha256=m.b.digest(receipt_path),control='work/temporal_second_coverage_subset_20261128_v1',
            intervention='Original SN7 loss plus0.5 SECOND partial state loss per update; two native crops each source with paired time reversal',
            second_ce_weights=[1,1,1],paired_comparison='subset256 versus expanded2668, same1500 steps and original SN7 order; no gradient routing',second_train_windows=len(second),sn7_train_windows=1024,second_sampling='fixed existing TRAIN receipts, seeded uniform shuffle cycles',
            unchanged='SN7 order,optimizer state,learning rate,1500updates,frozen encoders,threshold0.5,GT',
            evaluation='full internal SN7 and SECOND validation; development evidence only',
            test_images_read=0,production_qualified=False,deadline_unix=time.time()+7200))
        if args.smoke:
            states=[];results=[]
            for repeat in range(2):
                model,opt,scaler=base.restore();parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4);before=m.tensor_digest(model.head)
                results.append(update(model,opt,scaler,sn7,second,order,second_order,START+1))
                assert m.tensor_digest(model.head)!=before and m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer
                states.append({k:v.cpu().clone() for k,v in model.state_dict().items() if not k.startswith('student.')})
                del model,opt,scaler;m.e.recovery.release()
            difference=max(float((states[0][k]-states[1][k]).abs().max()) for k in states[0]);assert difference==0
            m.save(work/'RESULTS.json',dict(passed=True,duplicate_update_max_difference=difference,updates=results,frozen_unchanged=True))
            m.status(work,'complete');return
        assert json.loads((m.ROOT/f'work/temporal_second_coverage_{args.arm}_smoke_20261128_v1/RESULTS.json').read_text('utf8'))['passed']
        loaders={name:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==name and r['split']=='validation'])),batch_size=2,num_workers=0) for name in ['sn7','second']}
        train=torch.utils.data.DataLoader(sn7,batch_size=2,num_workers=0)
        model,opt,scaler=base.restore();parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4)
        initial=t.evaluate(model,loaders['sn7'],work,'initial_sn7',temporal=True)
        expected=json.loads((base.SOURCE/'frozen/RESULTS.json').read_text('utf8'))['final']['validation'];assert initial==expected
        initial_second=second_eval(model,loaders['second'],work,'initial')
        baseline=json.loads((m.ROOT/'work/temporal_second_full_baseline_20261128_v1/RESULTS.json').read_text('utf8'))['metrics']
        assert all(initial_second[k]==baseline['sn7_candidate/'+k] for k in initial_second)
        m.save(work/'INITIAL_REPLAY.json',dict(passed=True,sn7=initial,second=initial_second))
        ck=torch.load(source,map_location='cpu',weights_only=False);m.e.recovery.restore_rng(ck['rng']);del ck
        history=[];deadline=time.time()+7200
        for step in range(START+1,END+1):
            if time.time()>deadline:raise TimeoutError('Bounded joint training deadline')
            result=update(model,opt,scaler,sn7,second,order,second_order,step)
            if step%25==0:m.status(work,'training',updates=step,target_updates=END);print('UPDATE',step,result,flush=True)
            if step%500==0:
                opt.zero_grad(set_to_none=True)
                torch.save(dict(head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),layer4=model.private_layer4.state_dict(),updates=step,class_weights=model.weights.cpu(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),parent_sha256=m.a.PARENT_SHA,arm='second_joint'),work/f'step_{step}.pth')
                shutil.copy2(work/f'step_{step}.pth',work/'last.pth')
                history.append(dict(step=step,train=t.evaluate(model,train,work,'train'),sn7=t.evaluate(model,loaders['sn7'],work,'sn7',temporal=True),second=second_eval(model,loaders['second'],work,'joint')))
                m.save(work/'history.json',history)
                if args.arm=='subset' and step==2500:
                    expected=json.loads((m.ROOT/'work/temporal_second_joint_20261128_v2/RESULTS.json').read_text('utf8'))['final']
                    assert history[-1]==expected
                    m.save(work/'PREFIX_REPLAY.json',dict(passed=True,step=2500,reference='temporal_second_joint_20261128_v2'))
        assert m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer
        assert m.b.digest(source)==source_hash and m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        assert len(second_order)==3000 and len(set(second_order))==len(second)
        m.save(work/'RESULTS.json',dict(complete=True,arm=args.arm,final=history[-1],second_unique_windows=len(set(second_order)),second_exposures=len(second_order),source_unchanged=True,production_qualified=False))
        m.status(work,'complete')
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
