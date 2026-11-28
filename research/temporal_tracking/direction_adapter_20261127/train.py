"""Frozen state/CD model with linear-versus-spatial directional residuals."""
from pathlib import Path
import argparse,importlib.util,json,shutil,time,traceback
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('safe_recovery',ROOT/'research/temporal_tracking/protected_state_20261126/recover_train.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
c,e,b,l=r.c,r.e,r.b,r.l
WORK=ROOT/'work/temporal_direction_adapter_20261127_v1'
PARENT=ROOT/'work/temporal_protected_state_20261126_v1/staged_anchored/best.pth'
PARENT_SHA='54bbcfba7504959d2c7d5656f67299b1fb926f43d49f151011c5f2868079b5b8'

class Model(nn.Module):
    def __init__(self,student,kind):
        super().__init__();self.student=student;self.variant='factorized';self.feature=None
        for p in student.parameters():p.requires_grad=False
        if kind=='linear':self.adapter=nn.Conv2d(32,2,1)
        else:self.adapter=nn.Sequential(nn.Conv2d(32,16,3,padding=1),nn.GroupNorm(4,16),nn.GELU(),nn.Conv2d(16,2,1))
        last=self.adapter if kind=='linear' else self.adapter[-1]
        nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
        student.base.binary_change_head.register_forward_pre_hook(self.capture)
    def capture(self,module,inputs):self.feature=inputs[0].detach()
    def forward(self,a,d):
        with torch.no_grad():out=self.student(a,d)
        delta=self.adapter(self.feature);self.feature=None
        out['new']=out['new']+delta[:,0];out['dem']=out['dem']+delta[:,1]
        out['delta']=delta
        return out
    def train(self,mode=True):
        super().train(mode);self.student.eval();return self

def load_model(kind):
    student=c.original_load()
    payload=torch.load(PARENT,map_location='cpu',weights_only=False)
    student.load_state_dict({k[len('student.'):]:v for k,v in payload['model'].items() if k.startswith('student.')},strict=True)
    del payload
    return Model(student,kind).cuda()

def loss(out,data):
    valid=(data['dv']>0)&(data['valid']>0)
    supervised=sum(b.old.binary_loss(out[k],data[k],valid) for k in ('new','dem'))
    balanced=sum(e.balanced_bce(out[k],data[k],valid) for k in ('new','dem'))/2
    den=valid.sum().clamp_min(1)
    anchor=(out['delta'].float().square()*valid[:,None]).sum()/(2*den)
    exclusive=(out['new'].float().sigmoid()*out['dem'].float().sigmoid()*valid).sum()/den
    return supervised+.5*balanced+.02*anchor+.1*exclusive

def update(model,opt,scaler,data):
    rng=e.recovery.rng_state()
    def forward(amp):
        e.recovery.restore_rng(rng)
        with torch.autocast('cuda',enabled=amp):value=loss(model(data['a'],data['b']),data)
        return value,{}
    return r.finite_step(forward,opt,scaler,model.adapter.parameters())

def main():
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['linear','spatial'],required=True);args=p.parse_args();kind=args.kind
    WORK.mkdir(parents=True,exist_ok=True);folder=WORK/kind;folder.mkdir()
    e.WORK=WORK;b.WORK=WORK;l.WORK=WORK;c.ARM=kind
    stop=time.time()+2*3600;l.ARM_STOP=stop;l.FINAL_STOP=stop+3600
    b.tensors=e.recovery.slim_tensors;e.recovery.wait_memory=l.wait_memory
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=True
    b.old.seed_all(e.SEED)
    assert b.digest(PARENT)==PARENT_SHA and b.digest(b.OLD/'manifest.json')==b.MANIFEST_SHA
    e.status('initializing_direction_adapter',arm=kind)
    rows=json.loads((b.OLD/'manifest.json').read_text(encoding='utf-8'));train=[x for x in rows if x['split']=='train'];val=[x for x in rows if x['split']=='validation']
    monitor=b.old.expand_validation([x for x in val if x['dataset']!='sn7'],24)+b.old.expand_validation([x for x in val if x['dataset']=='sn7'])
    ref=json.loads((ROOT/'work/temporal_continuation_20261126_v7/PARENT_MONITOR.json').read_text(encoding='utf-8'))
    history0=json.loads((PARENT.parent/'history.json').read_text(encoding='utf-8'));initial=history0[-1]['validation']
    best=e.choose(initial,ref)['score'];dataset=e.EventPairs(train,True);pools=e.pools_for(train)
    l.wait_memory('initialize_adapter',reserve=3*1024**3);model=load_model(kind)
    opt=torch.optim.AdamW(model.adapter.parameters(),lr=1e-4,weight_decay=1e-4);scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    torch.save(dict(model=model.state_dict(),epoch=0),folder/'best.pth')
    b.SAVE(folder/'PROTOCOL.json',dict(parent_sha256=PARENT_SHA,seed=e.SEED,kind=kind,lr=1e-4,rounds=8,steps=128,batch=2,
        loss='new/dem BCE+Dice +.5 balanced BCE +.02 residual MSE +.1 exclusivity',frozen='entire prior student incl presence/stable/CD',
        selection='unchanged event-balance gates and score against original parent; initial accepted candidate retained if no gain',
        test_images_read=0,production_qualified=False))
    # Real GPU update: protected outputs and weights must remain untouched.
    items=[(pools[('sn7',key)][0],key,e.SEED+j) for j,key in enumerate(('new','dem'))]
    batch=b.to_device(e.recovery.materialize(dataset,items));model.train()
    with torch.no_grad(),torch.autocast('cuda'):before=model(batch['a'],batch['b'])
    result=update(model,opt,scaler,batch)
    with torch.no_grad(),torch.autocast('cuda'):after=model(batch['a'],batch['b'])
    protected=['cd','stable','presence1','presence2']
    assert all(torch.equal(before[k],after[k]) for k in protected)
    assert not torch.equal(before['new'],after['new']) or not torch.equal(before['dem'],after['dem'])
    assert all(p.grad is None for p in model.student.parameters())
    b.SAVE(folder/'SMOKE.json',dict(protected_outputs_exactly_equal=True,direction_updated=True,result=result))
    # Probe update is discarded so both arms start from exactly zero residuals.
    del model,opt,scaler,batch,before,after;e.recovery.release();b.old.seed_all(e.SEED)
    model=load_model(kind);opt=torch.optim.AdamW(model.adapter.parameters(),lr=1e-4,weight_decay=1e-4);scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    history=[];updates=0;stale=0;retries=0
    for epoch in range(1,9):
        if time.time()>=stop:break
        model.train();plan=e.sampling_plan(pools,256,2000+epoch)
        try:
            for step in range(128):
                batch=e.recovery.materialize(dataset,plan[step*2:step*2+2]);stats=update(model,opt,scaler,b.to_device(batch));del batch
                updates+=1;retries+=int(stats['fp32_retry'])
                if step%16==0:
                    e.status('training_direction_adapter',arm=kind,round=epoch,step=step+1,updates=updates,fp32_retries=retries)
                    print('STEP',kind,epoch,step+1,updates,flush=True)
        except l.TrainingWindowEnded:pass
        opt.zero_grad(set_to_none=True);e.recovery.release();e.status('validation_direction_adapter',arm=kind,round=epoch)
        metrics,complete,_=l.evaluate(model,monitor,min(stop+300,l.FINAL_STOP))
        selected=e.choose(metrics,ref) if complete else dict(eligible=False,score=-1e9)
        history.append(dict(epoch=epoch,updates=updates,validation=metrics,selection=selected,monitor_complete=complete))
        payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),epoch=epoch,updates=updates,rng=e.recovery.rng_state())
        torch.save(payload,folder/'last.tmp');(folder/'last.tmp').replace(folder/'last.pth');del payload
        improved=selected['eligible'] and selected['score']>best
        if improved:
            best=selected['score'];stale=0;torch.save(dict(model=model.state_dict(),epoch=epoch),folder/'best.pth')
        else:stale+=1
        b.SAVE(folder/'history.json',history);print('ROUND',kind,epoch,json.dumps(selected),flush=True)
        if stale>=6 or time.time()>=stop:break
    del opt,scaler;e.recovery.release();e.status('full_validation_direction_adapter',arm=kind)
    payload=torch.load(folder/'best.pth',map_location='cpu',weights_only=False);model.load_state_dict(payload['model']);epoch=payload['epoch'];del payload
    metrics,complete,_=l.evaluate(model,b.old.expand_validation(val),l.FINAL_STOP)
    b.SAVE(folder/'RESULTS.json',dict(selected_epoch=epoch,validation=metrics,validation_complete=complete,updates=updates,fp32_retries=retries,sha256=b.digest(folder/'best.pth')))
    e.status('arm_complete',arm=kind,validation_complete=complete)

if __name__=='__main__':
    try:main()
    except Exception:
        WORK.mkdir(parents=True,exist_ok=True);b.SAVE(WORK/'LAST_FAILURE.json',dict(traceback=traceback.format_exc()));raise
