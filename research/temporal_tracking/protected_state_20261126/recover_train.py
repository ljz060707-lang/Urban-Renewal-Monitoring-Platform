"""Recover complete rounds with a same-batch FP32 retry on AMP failure."""
from pathlib import Path
import argparse,importlib.util,json,os,shutil,time,traceback
import torch

spec=importlib.util.spec_from_file_location('bounded_long',Path(__file__).with_name('long_train.py'))
l=importlib.util.module_from_spec(spec);spec.loader.exec_module(l)
c,e,b=l.c,l.e,l.b
ROOT=l.ROOT
DEST=ROOT/'work/temporal_recovery_20261127_v1'


def finite_step(loss_function,optimizer,scaler,parameters):
    """No optimizer mutation unless both loss and unscaled gradient are finite."""
    parameters=list(parameters)
    for amp in (True,False):
        optimizer.zero_grad(set_to_none=True)
        loss,metadata=loss_function(amp)
        if torch.isfinite(loss):
            if amp:
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
            else:loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(parameters,5.)
            if torch.isfinite(norm):
                if amp:scaler.step(optimizer);scaler.update()
                else:optimizer.step()
                return dict(metadata,loss=float(loss.detach()),updated=True,fp32_retry=not amp)
            if amp:scaler.update()
        elif amp:
            # Initialize the scaler before its explicit reset; no gradient step.
            scaler.scale(loss)
            if scaler.is_enabled():scaler.update(new_scale=max(1.,scaler.get_scale()/2))
        if not amp:
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError('Same batch remains nonfinite in FP32; checkpoint retained')


def update(model,optimizer,scaler,data):
    adaptive=model.configure_stage();rng=e.recovery.rng_state()
    def loss_function(amp):
        e.recovery.restore_rng(rng)
        with torch.autocast('cuda',enabled=amp):
            out=model(data['a'],data['b']);base,_=b.old.loss_function(out,data,'factorized')
            extra=e.state_loss(out,data);anchor=c.anchor_loss(out,data)
            loss=base+.25*extra+2.*anchor
        return loss,dict(state_loss=float(extra.detach()),anchor=float(anchor.detach()),adaptive_direction_heads=adaptive)
    result=finite_step(loss_function,optimizer,scaler,model.parameters())
    model.update_count+=1
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['staged_anchored','isolated_state'],required=True);p.add_argument('--rounds',type=int,default=12);p.add_argument('--steps',type=int,default=256);p.add_argument('--hours',type=float,default=2);args=p.parse_args()
    arm=args.arm;folder=DEST/arm;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'RECOVERY.json').exists():raise FileExistsError('Do not overwrite existing recovery')
    l.WORK=DEST;e.WORK=DEST;b.WORK=DEST;c.WORK=DEST;c.ARM=arm
    stop=time.time()+args.hours*3600;l.ARM_STOP=stop;l.FINAL_STOP=stop+3600
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=True
    b.tensors=e.recovery.slim_tensors;b.load_model=c.load_model;b.set_training=c.set_training;e.recovery.wait_memory=l.wait_memory
    b.old.seed_all(e.SEED)
    rows=json.loads((b.OLD/'manifest.json').read_text(encoding='utf-8'));train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    monitor=b.old.expand_validation([r for r in val if r['dataset']!='sn7'],24)+b.old.expand_validation([r for r in val if r['dataset']=='sn7'])
    pools=e.pools_for(train);dataset=e.EventPairs(train,True)
    reference=json.loads((ROOT/'work/temporal_continuation_20261126_v7/PARENT_MONITOR.json').read_text(encoding='utf-8'))
    assert b.digest(b.PARENT)==b.PARENT_SHA and b.digest(b.OLD/'manifest.json')==b.MANIFEST_SHA
    e.status('initializing_recovery',arm=arm)
    l.wait_memory('initialize',reserve=3*1024**3)
    model=c.load_model();optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    resume=ROOT/'work/temporal_long_20261127_v1'/arm/'last.pth'
    source=resume if resume.exists() else l.SOURCE/arm/'best.pth'
    payload=torch.load(source,map_location='cpu',weights_only=False);model.load_state_dict(payload['model'])
    restored='optimizer' in payload
    if restored:
        optimizer.load_state_dict(payload['optimizer']);scaler.load_state_dict(payload['scaler']);model.update_count=payload['update_count'];e.recovery.restore_rng(payload['rng'])
        epoch_start=payload['epoch'];updates=payload['updates']
    else:
        model.update_count=payload['epoch']*128;epoch_start=0;updates=0
    del payload;e.recovery.release()
    best_source=ROOT/'work/temporal_long_20261127_v1'/arm/'best.pth'
    if not best_source.exists():best_source=l.SOURCE/arm/'best.pth'
    shutil.copy2(best_source,folder/'best.pth')
    metrics_file=ROOT/'work/temporal_long_20261127_v1'/arm/'initial_metrics.json'
    if metrics_file.exists():initial=json.loads(metrics_file.read_text(encoding='utf-8'))
    else:
        h=json.loads((l.SOURCE/arm/'history.json').read_text(encoding='utf-8'));initial=h[-1]['validation']
    best=e.choose(initial,reference)['score'];history=[];stale=0;retries=0
    b.SAVE(folder/'RECOVERY.json',dict(source=str(source),sha256=b.digest(source),optimizer_scaler_rng_restored=restored,start_epoch=epoch_start,initial_updates=updates,seed=e.SEED,
          partial_failed_round_discarded=True,batch_retry='same tensors and RNG; AMP then finite FP32',selection='unchanged original parent reference and gates',production_qualified=False))
    for offset in range(1,args.rounds+1):
        epoch=epoch_start+offset
        if time.time()>=stop:break
        c.set_training(model);plan=e.sampling_plan(pools,args.steps*2,1000+epoch);losses=[]
        try:
            for step in range(args.steps):
                batch=e.recovery.materialize(dataset,plan[step*2:step*2+2])
                result=update(model,optimizer,scaler,b.to_device(batch));del batch
                updates+=1;retries+=int(result['fp32_retry']);losses.append(result['loss'])
                if result['fp32_retry']:print('FP32_RETRY_SUCCEEDED',arm,epoch,step,flush=True)
                if step%16==0:
                    e.status('training',arm=arm,round=epoch,step=step+1,updates=updates,fp32_retries=retries)
                    print('STEP',arm,epoch,step+1,updates,flush=True)
        except l.TrainingWindowEnded:pass
        optimizer.zero_grad(set_to_none=True);e.recovery.release();e.status('validation',arm=arm,round=epoch)
        metrics,complete,_=l.evaluate(model,monitor,min(stop+300,l.FINAL_STOP))
        selection=e.choose(metrics,reference) if complete else dict(eligible=False,score=-1e9,rejection_reasons=['INCOMPLETE_MONITOR'])
        history.append(dict(epoch=epoch,updates=updates,steps=len(losses),monitor_complete=complete,validation=metrics,selection=selection,fp32_retries=retries))
        improved=selection['eligible'] and selection['score']>best
        l.save(folder,model,optimizer,scaler,history,epoch,updates,improved)
        if improved:best=selection['score'];stale=0
        else:stale+=1
        print('ROUND',arm,epoch,json.dumps(selection),flush=True)
        if time.time()>=stop or stale>=6:break
    del optimizer,scaler;e.recovery.release();e.status('full_validation',arm=arm)
    payload=torch.load(folder/'best.pth',map_location='cpu',weights_only=False);model.load_state_dict(payload['model']);best_epoch=payload['epoch'];del payload
    metrics,complete,_=l.evaluate(model,b.old.expand_validation(val),l.FINAL_STOP)
    b.SAVE(folder/'RESULTS.json',dict(selected_epoch=best_epoch,sha256=b.digest(folder/'best.pth'),validation=metrics,validation_complete=complete,updates=updates,fp32_retries=retries))
    b.SAVE(folder/'STATUS.json',dict(stage='complete' if complete else 'partial_validation',updates=updates,rounds=len(history),fp32_retries=retries))
    e.status('arm_complete',arm=arm,updates=updates,validation_complete=complete)


if __name__=='__main__':
    try:main()
    except Exception:
        if DEST.exists():b.SAVE(DEST/'WORKER_FAILURE.json',dict(pid=os.getpid(),traceback=traceback.format_exc()))
        raise
