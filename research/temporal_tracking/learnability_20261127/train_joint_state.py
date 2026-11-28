"""Matched four-state feature experiments with a real-update smoke mode."""
from pathlib import Path
import argparse, collections, datetime, importlib.util, json, random, shutil, time, traceback
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('joint',Path(__file__).with_name('joint_state.py'))
j=importlib.util.module_from_spec(spec);spec.loader.exec_module(j)
spec=importlib.util.spec_from_file_location('expanded',Path(__file__).with_name('expand_second.py'))
x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)
m=j.m
PREP=m.ROOT/'work/temporal_sn7_diversity_preparation_20261128_v1/WINDOWS.json'
CUTOFF=datetime.datetime(2026,11,28,8,30,tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp()


@torch.no_grad()
def evaluate(model,loader,work,label):
    model.eval();counts=collections.defaultdict(lambda:np.zeros(4,np.int64))
    hist=collections.defaultdict(lambda:np.zeros((2,2048),np.int64))
    for i,batch in enumerate(loader):
        data=m.b.to_device(batch)
        with torch.autocast('cuda'):out=model(data['a'],data['b'])
        for task,maskname in [('new','dv'),('dem','dv'),('stable','sv')]:
            logits=out[task].float();p=logits.sigmoid()>=.5;t=data[task]>0;v=data[maskname]>0
            for k in range(len(batch['id'])):
                keys=['sn7/'+task,'aoi/'+batch['id'][k].rsplit('_',6)[0]+'/'+task]
                value=np.array([int((p[k]&t[k]&v[k]).sum()),int((p[k]&~t[k]&v[k]).sum()),int((~p[k]&t[k]&v[k]).sum()),int((~p[k]&~t[k]&v[k]).sum())])
                for key in keys:counts[key]+=value
            hist[task]+=m.histogram(logits.cpu().numpy(),t.cpu().numpy(),v.cpu().numpy())
        event=(out['new'].float().sigmoid()>=.5)|(out['dem'].float().sigmoid()>=.5)
        stable=(data['stable']>0)&(data['sv']>0)
        counts['sn7/stable_event_false_alarm']+=np.array([0,int((event&stable).sum()),0,int((~event&stable).sum())])
        if (i+1)%64==0:m.status(work,'evaluating_joint_state',evaluation=label,batches=i+1,total_batches=len(loader))
    return dict(metrics={k:m.b.old.scores(v) for k,v in counts.items()},probability={k:m.summarize(v) for k,v in hist.items()})


def train(work,arm,samples,val,weights,steps):
    folder=work/arm;folder.mkdir()
    m.b.old.seed_all(m.SEED)
    model=j.JointStateModel(m.load_parent(),arm).cuda()
    frozen_hash=m.tensor_digest(model.student)
    initial={k:v.detach().clone() for k,v in model.head.state_dict().items()}
    params=list(model.head.parameters());opt=torch.optim.AdamW(params,lr=3e-4,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    loader=torch.utils.data.DataLoader(samples,batch_size=2,shuffle=False,num_workers=0)
    order=[];rng=random.Random(m.SEED)
    while len(order)<steps*2:
        part=list(range(len(samples)));rng.shuffle(part);order.extend(part)
    history=[];retries=0
    for step in range(steps+1):
        if time.time()>=CUTOFF:raise TimeoutError('08:30 training cutoff; last complete checkpoint retained')
        if step:
            model.train();data=m.b.to_device(torch.utils.data.default_collate([samples[n] for n in order[(step-1)*2:step*2]]))
            def forward(amp):
                with torch.autocast('cuda',enabled=amp):loss=j.objective(model(data['a'],data['b']),data,weights)
                return loss,{}
            result=m.a.r.finite_step(forward,opt,scaler,params);retries+=int(result['fp32_retry'])
            if step==1:
                assert all(p.grad is None for p in model.student.parameters())
                delta=max(float((v-initial[k]).abs().max()) for k,v in model.head.state_dict().items())
                assert delta>0 and all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
                m.save(folder/'SMOKE.json',dict(real_update=True,max_parameter_change=delta,frozen_gradients_absent=True,loss=result['loss']))
                del initial
            if step%10==0 or step==1:
                m.status(work,'training_joint_state',arm=arm,updates=step,target_updates=steps,loss=result['loss'],fp32_retries=retries)
                print('UPDATE',arm,step,result['loss'],flush=True)
            del data
        if step%100==0 or step==steps:
            opt.zero_grad(set_to_none=True)
            row=dict(updates=step,train=evaluate(model,loader,work,arm+'_train'),validation=evaluate(model,val,work,arm+'_validation'),fp32_retries=retries)
            history.append(row);m.save(folder/'history.json',history)
            torch.save(dict(head=model.head.state_dict(),arm=arm,updates=step,parent_sha256=m.a.PARENT_SHA,
                optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),class_weights=weights.cpu()),folder/'last.tmp')
            (folder/'last.tmp').replace(folder/'last.pth')
    assert m.tensor_digest(model.student)==frozen_hash
    m.save(folder/'RESULTS.json',dict(complete=True,updates=steps,original_student_unchanged=True,final=history[-1],production_qualified=False))
    del model,opt,scaler,params;m.e.recovery.release()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    name='temporal_joint_state_smoke_20261128_v1' if args.smoke else 'temporal_joint_state_20261128_v1'
    work=m.ROOT/'work'/name;work.mkdir(exist_ok=False)
    try:
        if time.time()>=CUTOFF-1800:raise RuntimeError('Insufficient time before cutoff')
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA and m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        if not args.smoke:
            smoke=json.loads((m.ROOT/'work/temporal_joint_state_smoke_20261128_v1/STATUS.json').read_text('utf8'))
            assert smoke['stage']=='complete'
        records=json.loads(PREP.read_text('utf8'))
        for r in records:
            assert r['row']['split']=='train' and r['row']['dataset']=='sn7'
            assert m.b.digest(r['row']['cache'])==r['receipt']['cache_sha256']
        audit=json.loads((m.ROOT/'work/temporal_joint_state_audit_20261128_v1/RESULTS.json').read_text('utf8'))
        assert audit['windows_sha256']==m.b.digest(PREP)
        totals=audit['totals']
        assert all(totals[t+'/label_mismatch']==0 for t in ('new','dem','stable'))
        support=torch.tensor([totals['joint/state_'+str(k)] for k in range(4)],dtype=torch.float32)
        weights=(support[0]/support).sqrt().clamp(max=20)
        steps=2 if args.smoke else 500
        used=records[:4] if args.smoke else records
        samples=x.FixedWindows([(r['row'],r['receipt']) for r in used])
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        vals=m.b.old.expand_validation([r for r in rows if r['split']=='validation' and r['dataset']=='sn7'])
        if args.smoke:vals=vals[:4]
        val=torch.utils.data.DataLoader(m.b.Pairs(vals),batch_size=2,num_workers=0)
        m.save(work/'PROTOCOL.json',dict(smoke=args.smoke,train_windows=len(samples),validation_windows=len(vals),steps_per_arm=steps,
            arms=['change_only','ordered_single'],seed=m.SEED,batch=2,lr=3e-4,class_counts=support.tolist(),class_weights=weights.tolist(),
            loss='weighted categorical CE +0.5 mean Dice for new/dem/stable; weights sqrt(background/count) capped20 from TRAIN',
            variable='same 128-channel head; control zeroes u,v,abs(u-v); experimental adds ordered frozen single-date features',
            comparison_limit='joint-state loss/head differs from previous binary experiments; only two new arms are matched',
            normalization='weighted CE normalized by sum of per-pixel weights; no per-batch positive rebalancing',
            parent_sha256=m.a.PARENT_SHA,manifest_sha256=m.b.MANIFEST_SHA,windows_sha256=m.b.digest(PREP),
            masks='TRAIN intersection of known presence,valid,dv,sv; original task masks for evaluation',
            evaluation='fixed binary probability0.5; no validation threshold selection; per-AOI metrics',
            stable='new supervised state head; original presence and temporal chains unchanged',
            test_images_read=0,evaluation_images_read=0,promotion_allowed=False,cutoff_unix=CUTOFF))
        old=json.loads((m.ROOT/'work/temporal_sn7_diversity_20261128_v1/SOURCE_RECEIPT.json').read_text('utf8'))
        paths={m.ROOT/p for p in old}|{Path(__file__),Path(__file__).with_name('joint_state.py')}
        receipt={}
        for path in paths:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dst);receipt[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',receipt)
        parent=m.load_parent();m.save(work/'PARENT.json',evaluate(parent,val,work,'parent_validation'))
        del parent;m.e.recovery.release()
        for arm in ('change_only','ordered_single'):train(work,arm,samples,val,weights.cuda(),steps)
        m.status(work,'complete',total_updates=steps*2,production_qualified=False)
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
