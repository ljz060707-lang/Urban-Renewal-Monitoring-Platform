"""Matched capped small-event sampling on unchanged native TRAIN windows."""
import argparse
import json
import os
import random
import shutil
import time
import traceback
from pathlib import Path
import torch
from torch.nn import functional as F
import continue_private_encoder as c
import small_event_sampler as sampling
import retry_json_write as safe_json

e,t,m,det=c.e,c.t,c.m,c.det
SOURCE=m.ROOT/'work/temporal_private_encoder_continue_20261128_v4'
START,END=2000,2500


def restore():
    ck=torch.load(SOURCE/'frozen/last.pth',map_location='cpu',weights_only=False)
    assert ck['updates']==START and ck['arm']=='frozen' and ck['parent_sha256']==m.a.PARENT_SHA
    model=e.PrivateEncoder(False).cuda();det.install(model.private_single)
    for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:
        module.load_state_dict(ck[key])
        for k,v in module.state_dict().items():torch.testing.assert_close(v.cpu(),ck[key][k],rtol=0,atol=0)
    model.weights=ck['class_weights'].cuda()
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1e-4,weight_decay=1e-4)
    opt.load_state_dict(ck['optimizer']);assert all(float(v['step'])==START for v in opt.state.values())
    assert all(g['lr']==1e-4 for g in opt.param_groups)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.);scaler.load_state_dict(ck['scaler'])
    m.e.recovery.restore_rng(ck['rng'])
    return model,opt,scaler


def update(model,opt,scaler,samples,order,step,arm):
    items=[samples[i] for i in order[(step-1)*2:step*2]];receipt=None
    data=m.b.to_device(torch.utils.data.default_collate(items));model.train()
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):loss=e.p.objective(model(data['a'],data['b']),data,model.weights)
        return loss,{}
    result=m.a.r.finite_step(forward,opt,scaler,[v for v in model.parameters() if v.requires_grad])
    return result,receipt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--deadline-unix',type=float,required=True);args=parser.parse_args()
    work=m.ROOT/'work'/('temporal_mixed_small_'+('smoke_' if args.smoke else '')+'20261128_v2');work.mkdir(exist_ok=False)
    safe_json.install(m)
    try:
        m.save(work/'IO_RETRY_CHECK.json',safe_json.check(work/'io_check'))
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.enabled=False;torch.set_num_threads(2)
        m.b.tensors=m.e.recovery.slim_tensors
        assert time.time()<args.deadline_unix-600
        assert json.loads((SOURCE/'MATCHED_AUDIT.json').read_text('utf8'))['passed']
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        source_sha=m.b.digest(SOURCE/'frozen/last.pth')
        previous=json.loads((SOURCE/'SOURCE_RECEIPT.json').read_text('utf8'));hashes={}
        for name,digest in previous.items():assert m.b.digest(m.ROOT/name)==digest
        for path in {m.ROOT/k for k in previous}|{Path(__file__),Path(sampling.__file__),Path(safe_json.__file__)}:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        records=json.loads(t.PREP.read_text('utf8'));assert len(records)==1024
        for r in records:assert r['row']['split']=='train' and m.b.digest(r['row']['cache'])==r['receipt']['cache_sha256']
        samples=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records]);order=c.order_for(END,len(samples))
        assert order[:START*2]==c.order_for(START,len(samples))
        candidates=json.loads((m.ROOT/'work/temporal_small_event_preparation_20261128_v1/CANDIDATES.json').read_text('utf8'))
        mixed,draws,sampler_audit=sampling.make_order(order,records,candidates,m.SEED)
        repeated,_,_=sampling.make_order(order,records,candidates,m.SEED);assert repeated==mixed
        m.save(work/'SAMPLER_CHECK.json',sampler_audit);m.save(work/'SAMPLER_RECEIPTS.json',draws)
        orders={'control':order,'mixed':mixed}
        m.save(work/'PROTOCOL.json',dict(source_checkpoint=str(SOURCE/'frozen/last.pth'),source_sha256=source_sha,start=START,end=END,
            steps_per_arm=500,arms=['control','mixed'],train_windows=1024,sampling='750 original slots and250 TRAIN small-dem replacement draws, balanced region round robin, no tensor transforms',
            interpretation='25percent replacement quota, not total event proportion; preserves native images and GT.',
            unchanged='loss,lr,optimizer,BN,parent,private layer4,thresholds,native-scale validation',deadline=args.deadline_unix,production_qualified=False))
        if args.smoke:
            checks=[]
            for arm in ['control','mixed']:
                states=[];losses=[]
                for repeat in range(2):
                    model,opt,scaler=restore();parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4)
                    initial=m.tensor_digest(model.head);result,receipt=update(model,opt,scaler,samples,orders[arm],START+1,arm)
                    assert m.tensor_digest(model.head)!=initial
                    assert m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer
                    states.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('student.')});losses.append(result['loss'])
                    del model,opt,scaler;m.e.recovery.release()
                difference=max(float((states[0][k]-states[1][k]).abs().max()) for k in states[0]);assert difference==0
                checks.append(dict(arm=arm,max_difference=difference,losses=losses));del states
            assert m.b.digest(SOURCE/'frozen/last.pth')==source_sha
            m.save(work/'RESUME_CHECK.json',dict(passed=True,arms=checks,source_unchanged=True));m.status(work,'complete');return
        assert json.loads((m.ROOT/'work/temporal_mixed_small_smoke_20261128_v2/RESUME_CHECK.json').read_text('utf8'))['passed']
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));valrows=m.b.old.expand_validation([r for r in rows if r['dataset']=='sn7' and r['split']=='validation'])
        train=torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0);val=torch.utils.data.DataLoader(m.b.Pairs(valrows),batch_size=2,num_workers=0)
        expected=json.loads((SOURCE/'frozen/RESULTS.json').read_text('utf8'))['final']
        for arm in ['control','mixed']:
            folder=work/arm;folder.mkdir();model,opt,scaler=restore();parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4)
            row=dict(step=START,train=t.evaluate(model,train,work,arm+'_initial_train'),validation=t.evaluate(model,val,work,arm+'_initial_validation',temporal=True));assert row==expected
            m.save(folder/'INITIAL_REPLAY.json',dict(matches_source=True));history=[row];m.save(folder/'history.json',history)
            ck=torch.load(SOURCE/'frozen/last.pth',map_location='cpu',weights_only=False);m.e.recovery.restore_rng(ck['rng']);del ck
            receipts=[];retries=0
            for step in range(START+1,END+1):
                if time.time()>args.deadline_unix:raise TimeoutError('Fixed-budget training deadline reached')
                result,receipt=update(model,opt,scaler,samples,orders[arm],step,arm);retries+=int(result['fp32_retry'])
                if receipt:receipts.append(receipt)
                if step%25==0:m.status(work,'training',arm=arm,updates=step,target_updates=END,fp32_retries=retries);print('UPDATE',arm,step,result['loss'],flush=True)
                if step%250==0:
                    opt.zero_grad(set_to_none=True)
                    row=dict(step=step,train=t.evaluate(model,train,work,arm+'_train'),validation=t.evaluate(model,val,work,arm+'_validation',temporal=True));history.append(row);m.save(folder/'history.json',history)
                    torch.save(dict(head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),layer4=model.private_layer4.state_dict(),updates=step,arm=arm,class_weights=model.weights.cpu(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),parent_sha256=m.a.PARENT_SHA),folder/f'step_{step}.pth')
                    shutil.copy2(folder/f'step_{step}.pth',folder/'last.pth');m.save(folder/'SAMPLER_EXPOSURES.json',orders[arm][4000:step*2])
            assert m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer
            m.save(folder/'RESULTS.json',dict(complete=True,final=history[-1],fp32_retries=retries,original_parent_unchanged=True,private_layer4_unchanged=True))
            del model,opt,scaler;m.e.recovery.release()
        assert m.b.digest(SOURCE/'frozen/last.pth')==source_sha
        m.save(work/'RESULTS.json',dict(complete=True,updates_per_arm=END,source_unchanged=True,production_qualified=False));m.status(work,'complete')
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
