"""Continue accepted state branches with a fixed Singapore-time deadline."""
from pathlib import Path
from datetime import datetime
import argparse, collections, importlib.util, json, os, shutil, threading, time, traceback
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('protected_continuation',Path(__file__).with_name('train.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
e,b=c.e,c.b
SOURCE=ROOT/'work/temporal_protected_state_20261126_v1'
WORK=ROOT/'work/temporal_long_20261127_v1'
ARM_STOP=float('inf')
FINAL_STOP=float('inf')
original_wait=e.recovery.wait_memory


class TrainingWindowEnded(Exception):pass


def wait_memory(stage,reserve=2*1024**3):
    # Never wait indefinitely beyond the assigned training window.
    while True:
        if time.time()>=ARM_STOP:raise TrainingWindowEnded(stage)
        commit,physical=e.recovery.headroom()
        if commit>=reserve and physical>=512*1024**2:return
        e.recovery.release()
        e.status('waiting_for_memory',arm=c.ARM,operation=stage,commit_headroom_bytes=commit,training_stop=ARM_STOP)
        time.sleep(2)


class TimedLoader:
    def __init__(self,loader,stop):self.loader=loader;self.stop=stop;self.completed=False;self.batches=0
    def __iter__(self):
        for batch in self.loader:
            if time.time()>=self.stop:return
            self.batches+=1;yield batch
        self.completed=True


def evaluate(model,rows,stop):
    loader=TimedLoader(DataLoader(b.Pairs(rows),batch_size=2,num_workers=0,pin_memory=False),stop)
    metrics=b.old.evaluate(model,loader,torch.device('cuda'),temporal=True)
    return metrics,loader.completed,loader.batches


def save(folder,model,optimizer,scaler,history,epoch,updates,best):
    payload=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                 history=history,epoch=epoch,updates=updates,update_count=model.update_count,rng=e.recovery.rng_state())
    torch.save(payload,folder/'last.tmp');(folder/'last.tmp').replace(folder/'last.pth')
    if best:
        torch.save(dict(model=model.state_dict(),epoch=epoch,updates=updates,metrics=history[-1]['validation']),folder/'best.tmp')
        (folder/'best.tmp').replace(folder/'best.pth')
    b.SAVE(folder/'history.json',history)


def train_arm(arm,train,pools,monitor,reference,args,stop):
    global ARM_STOP
    ARM_STOP=stop;c.ARM=arm
    b.old.seed_all(e.SEED)
    folder=WORK/arm;folder.mkdir()
    e.status('initializing',arm=arm)
    b.old.seed_all(e.SEED)
    wait_memory('load_model',reserve=3*1024**3)
    model=c.load_model()
    payload=torch.load(SOURCE/arm/'best.pth',map_location='cpu',weights_only=False)
    model.load_state_dict(payload['model']);initial_epoch=payload['epoch'];del payload
    # Fresh low-rate optimizer, explicitly not an optimizer-state resume.
    model.update_count=initial_epoch*128
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    shutil.copy2(SOURCE/arm/'best.pth',folder/'best.pth')
    h=json.loads((SOURCE/arm/'history.json').read_text(encoding='utf-8'))
    initial=next(r['validation'] for r in h if r['epoch']==initial_epoch)
    best=e.choose(initial,reference)['score'];b.SAVE(folder/'initial_metrics.json',initial)
    dataset=e.EventPairs(train,True);history=[];updates=0
    for epoch in range(1,args.rounds+1):
        if time.time()>=stop:break
        c.set_training(model);plan=e.sampling_plan(pools,args.steps*2,1000+epoch)
        losses=[];events=collections.Counter();n=0
        try:
            for step in range(args.steps):
                wait_memory('training_batch')
                batch=e.recovery.materialize(dataset,plan[step*2:step*2+2])
                for k in ('new','dem'):events[k]+=int(((batch[k]>0)&(batch['dv']>0)&(batch['valid']>0)).sum())
                stats=c.update(model,optimizer,scaler,b.to_device(batch),.25);del batch
                n+=1;updates+=int(stats['updated']);losses.append(stats['loss'])
                if step%16==0:
                    e.status('training',arm=arm,round=epoch,step=step+1,updates=updates,training_stop=stop,deadline=args.deadline)
                    print('STEP',arm,epoch,step+1,updates,flush=True)
        except TrainingWindowEnded:pass
        optimizer.zero_grad(set_to_none=True);e.recovery.release()
        # A complete monitor is required for selection. Partial metrics cannot win.
        e.status('monitor_validation',arm=arm,round=epoch,updates=updates)
        metrics,complete,batches=evaluate(model,monitor,min(stop+300,FINAL_STOP))
        selection=e.choose(metrics,reference) if complete else dict(eligible=False,score=-1e9,rejection_reasons=['INCOMPLETE_MONITOR'])
        history.append(dict(epoch=epoch,updates=updates,steps=n,loss=float(np.mean(losses)) if losses else None,valid_positive_pixels=dict(events),validation=metrics,monitor_complete=complete,selection=selection))
        is_best=complete and selection['eligible'] and selection['score']>best
        save(folder,model,optimizer,scaler,history,epoch,updates,is_best)
        if is_best:best=selection['score']
        print('ROUND',arm,epoch,json.dumps(selection),flush=True)
        if time.time()>=stop:break
    b.SAVE(folder/'STATUS.json',dict(stage='training_finished',rounds=len(history),updates=updates,best_score=best,initial_epoch=initial_epoch))
    del model,optimizer,scaler,dataset;e.recovery.release()


def main():
    global WORK,ARM_STOP,FINAL_STOP
    p=argparse.ArgumentParser();p.add_argument('--deadline',default='2026-11-27T10:00:00+08:00');p.add_argument('--rounds',type=int,default=96);p.add_argument('--steps',type=int,default=256);p.add_argument('--output',type=Path,default=WORK);args=p.parse_args()
    deadline=datetime.fromisoformat(args.deadline).timestamp();train_end=deadline-3600;FINAL_STOP=deadline-300
    if time.time()>=train_end:raise ValueError('Insufficient time before training cutoff')
    WORK=args.output.resolve();WORK.mkdir(parents=True,exist_ok=True)
    if (WORK/'PROTOCOL.json').exists():raise FileExistsError('Choose a new output version')
    e.WORK=WORK;b.WORK=WORK;c.WORK=WORK
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=True
    b.tensors=e.recovery.slim_tensors;b.load_model=c.load_model;b.set_training=c.set_training;e.recovery.wait_memory=wait_memory
    assert b.digest(b.PARENT)==b.PARENT_SHA and b.digest(b.OLD/'manifest.json')==b.MANIFEST_SHA
    rows=json.loads((b.OLD/'manifest.json').read_text(encoding='utf-8'));train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    monitor=b.old.expand_validation([r for r in val if r['dataset']!='sn7'],24)+b.old.expand_validation([r for r in val if r['dataset']=='sn7'])
    pools=e.pools_for(train);reference=json.loads((ROOT/'work/temporal_continuation_20261126_v7/PARENT_MONITOR.json').read_text(encoding='utf-8'))
    dependency=json.loads((SOURCE/'PROTOCOL.json').read_text(encoding='utf-8'))['source_hashes']
    files=[Path(__file__)]+[ROOT/f for f in dependency]
    for path in files:
        target=WORK/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    initial={arm:dict(path=str(SOURCE/arm/'best.pth'),sha256=b.digest(SOURCE/arm/'best.pth')) for arm in ('isolated_state','staged_anchored')}
    b.SAVE(WORK/'PROTOCOL.json',dict(deadline=args.deadline,training_end='2026-11-27T09:00:00+08:00',evaluation_end='2026-11-27T09:55:00+08:00',arms=initial,
        seed=e.SEED,source_hashes={str(x.relative_to(ROOT)):b.digest(x) for x in files},manifest_sha256=b.MANIFEST_SHA,
        optimizer='fresh AdamW lr1e-5 weight_decay1e-4; no optimizer resume',budget='two equal wall-clock windows, max96 rounds x256 batch2; not equal realized updates',
        selection='same original parent reference and event-balance gates; incomplete evaluation never selected',production_qualified=False,test_images_read=0))
    # A separate deadline guard exits the worker at09:58 if any native call hangs.
    def hard_stop():
        while time.time()<deadline-120:time.sleep(min(30,max(.1,deadline-120-time.time())))
        e.status('deadline_guard_stopped',note='09:58 cutoff; retain last complete checkpoint and metrics; incomplete work is not accepted')
        os._exit(3)
    threading.Thread(target=hard_stop,daemon=True).start()
    start=time.time();half=(train_end-start)/2
    train_arm('isolated_state',train,pools,monitor,reference,args,start+half)
    train_arm('staged_anchored',train,pools,monitor,reference,args,train_end)
    ARM_STOP=FINAL_STOP;e.status('full_validation');results={}
    for arm in ('isolated_state','staged_anchored'):
        c.ARM=arm;model=c.load_model();payload=torch.load(WORK/arm/'best.pth',map_location='cpu',weights_only=False);model.load_state_dict(payload['model']);epoch=payload['epoch'];del payload
        metrics,complete,batches=evaluate(model,b.old.expand_validation(val),FINAL_STOP)
        results[arm]=dict(selected_epoch=epoch,sha256=b.digest(WORK/arm/'best.pth'),validation=metrics,validation_complete=complete,batches=batches)
        b.SAVE(WORK/'RESULTS.json',results);del model;e.recovery.release()
    columns=['s2looking/cd','second/new','second/dem','sn7/stable','sn7/new','sn7/dem']
    body='<meta charset="utf-8"><h1>限时长训练结果</h1><p>截止北京时间/新加坡时间2026-11-27 10:00；完整验证状态逐组列出。内部验证内选，不是独立城市验收。</p><table border="1"><tr><th>组别</th><th>完整验证</th>'+''.join('<th>'+k+' F1</th>' for k in columns)+'</tr>'
    for arm,r in results.items():body+='<tr><td>'+arm+'</td><td>'+str(r['validation_complete'])+'</td>'+''.join('<td>%.4f</td>'%r['validation'].get(k,{}).get('f1',float('nan')) for k in columns)+'</tr>'
    (WORK/'report/训练报告.html').write_text(body+'</table><p>未读取Test，城市冻结模型未替换。检查点轮次跨运行不可直接当总训练轮数。</p>',encoding='utf-8')
    e.status('complete' if all(r['validation_complete'] for r in results.values()) else 'deadline_partial_validation',report=str(WORK/'report/训练报告.html'))


if __name__=='__main__':
    try:main()
    except Exception:
        e.status('failed',traceback=traceback.format_exc());raise
