"""Matched fixed-budget event-centered scale augmentation on unchanged TRAIN GT."""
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

e,t,m,det=c.e,c.t,c.m,c.det
SOURCE=m.ROOT/'work/temporal_private_encoder_continue_20261128_v4'
START,END=2000,2500


def zoom(sample,step):
    """One common 128 crop for all fields; alternate desired direction every two steps."""
    rng=random.Random(m.SEED+step)
    wanted='new' if ((step-START-1)//2)%2==0 else 'dem'
    selected=None
    for task in (wanted,'dem' if wanted=='new' else 'new'):
        coordinates=torch.nonzero((sample[task]==1)&(sample['dv']>0),as_tuple=False)
        if len(coordinates):
            selected=coordinates[rng.randrange(len(coordinates))].tolist();actual=task;break
    if selected is None:
        y,x=rng.randrange(129),rng.randrange(129);actual='ordinary'
    else:
        y=max(0,min(128,selected[0]-64));x=max(0,min(128,selected[1]-64))
    out={}
    for key,value in sample.items():
        if not torch.is_tensor(value):out[key]=value;continue
        if key in ('a','b'):
            out[key]=F.interpolate(value[None,:,y:y+128,x:x+128],size=(256,256),mode='bilinear',align_corners=False)[0]
        else:
            assert value.ndim==2 and value.shape==(256,256)
            # Integer nearest-neighbor duplication preserves categorical/unknown values exactly.
            out[key]=value[y:y+128,x:x+128].repeat_interleave(2,0).repeat_interleave(2,1)
    return out,dict(step=step,id=sample['id'],requested=wanted,actual=actual,x=x,y=y,size=128,
                    valid_new_pixels=int(((out['new']==1)&(out['dv']>0)).sum()),
                    valid_dem_pixels=int(((out['dem']==1)&(out['dv']>0)).sum()))


def transform_check():
    yy,xx=torch.meshgrid(torch.arange(256),torch.arange(256),indexing='ij')
    image=torch.stack([xx/255,yy/255,(xx+yy)/510])
    mask=torch.zeros((256,256),dtype=torch.uint8);mask[100,120]=1;mask[:16]=255
    s=dict(a=image,b=image.clone(),new=mask,dem=torch.zeros_like(mask),dv=(mask!=255).byte(),presence1=mask,
           presence2=mask.clone(),id='synthetic',dataset='sn7')
    before={k:v.clone() for k,v in s.items() if torch.is_tensor(v)}
    z,r=zoom(s,2001);z2,r2=zoom(s,2001)
    assert r==r2 and torch.equal(z['a'],z['b'])
    for k,v in before.items():
        assert torch.equal(s[k],v) and torch.equal(z[k],z2[k])
        if k not in ['a','b']:
            crop=v[r['y']:r['y']+128,r['x']:r['x']+128]
            for value in torch.unique(crop):assert int((z[k]==value).sum())==4*int((crop==value).sum())
    assert r['valid_new_pixels']==4
    # A crop filled with unknown must remain unknown, with no invented valid supervision.
    q={k:v.clone() if torch.is_tensor(v) else v for k,v in s.items()}
    for k in ['new','dem','presence1','presence2']:q[k].fill_(255)
    q['dv'].zero_();u,_=zoom(q,2002)
    assert (u['presence1']==255).all() and not u['dv'].any()
    return dict(passed=True,synchronized=True,unknown_preserved=True,source_unchanged=True,repeat_exact=True)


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
    if arm=='zoom':
        j=step%2;items[j],receipt=zoom(items[j],step)
    data=m.b.to_device(torch.utils.data.default_collate(items));model.train()
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):loss=e.p.objective(model(data['a'],data['b']),data,model.weights)
        return loss,{}
    result=m.a.r.finite_step(forward,opt,scaler,[v for v in model.parameters() if v.requires_grad])
    return result,receipt


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--deadline-unix',type=float,required=True);args=parser.parse_args()
    work=m.ROOT/'work'/('temporal_event_zoom_'+('smoke_' if args.smoke else '')+'20261128_v1');work.mkdir(exist_ok=False)
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.enabled=False;torch.set_num_threads(2)
        m.b.tensors=m.e.recovery.slim_tensors
        assert time.time()<args.deadline_unix-600
        assert json.loads((SOURCE/'MATCHED_AUDIT.json').read_text('utf8'))['passed']
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        m.save(work/'TRANSFORM_CHECK.json',transform_check())
        source_sha=m.b.digest(SOURCE/'frozen/last.pth')
        previous=json.loads((SOURCE/'SOURCE_RECEIPT.json').read_text('utf8'));hashes={}
        for name,digest in previous.items():assert m.b.digest(m.ROOT/name)==digest
        for path in {m.ROOT/k for k in previous}|{Path(__file__)}:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        records=json.loads(t.PREP.read_text('utf8'));assert len(records)==1024
        for r in records:assert r['row']['split']=='train' and m.b.digest(r['row']['cache'])==r['receipt']['cache_sha256']
        samples=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records]);order=c.order_for(END,len(samples))
        assert order[:START*2]==c.order_for(START,len(samples))
        m.save(work/'PROTOCOL.json',dict(source_checkpoint=str(SOURCE/'frozen/last.pth'),source_sha256=source_sha,start=START,end=END,
            steps_per_arm=500,arms=['control','zoom'],train_windows=1024,augmentation='one of two base samples per update zoom128-to256; alternate slot; paired dates and categorical masks synchronized; positive center only from TRAIN',
            interpretation='Combined change of scale, context and positive exposure; not improved source spatial resolution.',
            unchanged='loss,lr,optimizer,BN,parent,private layer4,thresholds,native-scale validation',deadline=args.deadline_unix,production_qualified=False))
        if args.smoke:
            checks=[]
            for arm in ['control','zoom']:
                states=[];losses=[]
                for repeat in range(2):
                    model,opt,scaler=restore();parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4)
                    initial=m.tensor_digest(model.head);result,receipt=update(model,opt,scaler,samples,order,START+1,arm)
                    assert m.tensor_digest(model.head)!=initial
                    assert m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer
                    states.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('student.')});losses.append(result['loss'])
                    del model,opt,scaler;m.e.recovery.release()
                difference=max(float((states[0][k]-states[1][k]).abs().max()) for k in states[0]);assert difference==0
                checks.append(dict(arm=arm,max_difference=difference,losses=losses));del states
            assert m.b.digest(SOURCE/'frozen/last.pth')==source_sha
            m.save(work/'RESUME_CHECK.json',dict(passed=True,arms=checks,source_unchanged=True));m.status(work,'complete');return
        assert json.loads((m.ROOT/'work/temporal_event_zoom_smoke_20261128_v1/RESUME_CHECK.json').read_text('utf8'))['passed']
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));valrows=m.b.old.expand_validation([r for r in rows if r['dataset']=='sn7' and r['split']=='validation'])
        train=torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0);val=torch.utils.data.DataLoader(m.b.Pairs(valrows),batch_size=2,num_workers=0)
        expected=json.loads((SOURCE/'frozen/RESULTS.json').read_text('utf8'))['final']
        for arm in ['control','zoom']:
            folder=work/arm;folder.mkdir();model,opt,scaler=restore();parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4)
            row=dict(step=START,train=t.evaluate(model,train,work,arm+'_initial_train'),validation=t.evaluate(model,val,work,arm+'_initial_validation',temporal=True));assert row==expected
            m.save(folder/'INITIAL_REPLAY.json',dict(matches_source=True));history=[row];m.save(folder/'history.json',history)
            ck=torch.load(SOURCE/'frozen/last.pth',map_location='cpu',weights_only=False);m.e.recovery.restore_rng(ck['rng']);del ck
            receipts=[];retries=0
            for step in range(START+1,END+1):
                if time.time()>args.deadline_unix:raise TimeoutError('Fixed-budget training deadline reached')
                result,receipt=update(model,opt,scaler,samples,order,step,arm);retries+=int(result['fp32_retry'])
                if receipt:receipts.append(receipt)
                if step%25==0:m.status(work,'training',arm=arm,updates=step,target_updates=END,fp32_retries=retries);print('UPDATE',arm,step,result['loss'],flush=True)
                if step%250==0:
                    opt.zero_grad(set_to_none=True)
                    row=dict(step=step,train=t.evaluate(model,train,work,arm+'_train'),validation=t.evaluate(model,val,work,arm+'_validation',temporal=True));history.append(row);m.save(folder/'history.json',history)
                    torch.save(dict(head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),layer4=model.private_layer4.state_dict(),updates=step,arm=arm,class_weights=model.weights.cpu(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),parent_sha256=m.a.PARENT_SHA),folder/f'step_{step}.pth')
                    shutil.copy2(folder/f'step_{step}.pth',folder/'last.pth');m.save(folder/'AUGMENTATION_RECEIPTS.json',receipts)
            assert m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer
            m.save(folder/'RESULTS.json',dict(complete=True,final=history[-1],fp32_retries=retries,original_parent_unchanged=True,private_layer4_unchanged=True))
            del model,opt,scaler;m.e.recovery.release()
        assert m.b.digest(SOURCE/'frozen/last.pth')==source_sha
        m.save(work/'RESULTS.json',dict(complete=True,updates_per_arm=END,source_unchanged=True,production_qualified=False));m.status(work,'complete')
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
