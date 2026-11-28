"""Event-supervision ablation; sealed predecessors remain read-only."""
from pathlib import Path
import argparse, collections, importlib.util, json, os, random, shutil, time, traceback
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location('memory_recovery', ROOT/'research/temporal_tracking/continuation_20261126/recover.py')
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)
b = recovery.b
SEED = 20261127
WORK = ROOT/'work/temporal_event_balance_20261126_v2'


def balanced_bce(logits, target, valid):
    """Equal mass per observed class, never invent an absent positive class."""
    valid = valid.bool()
    positive = valid & (target == 1)
    negative = valid & (target == 0)
    terms = []
    if positive.any():
        terms.append(F.softplus(-logits.float()[positive]).mean())
    if negative.any():
        terms.append(F.softplus(logits.float()[negative]).mean())
    return torch.stack(terms).mean() if terms else logits.sum()*0


def state_loss(out, batch):
    # dv/sv carry source-specific annotation validity. Unknowns stay unknown.
    losses = [balanced_bce(out[k], batch[k], (batch['dv'] > 0) & (batch['valid'] > 0))
              for k in ('new', 'dem')]
    for key in ('presence1', 'presence2'):
        losses.append(balanced_bce(out[key], batch[key], (batch[key] != 255) & (batch['valid'] > 0)))
    return torch.stack(losses).mean()


def choose(metrics, reference):
    base = b.selection(metrics, reference)
    reasons = []
    if not base['eligible']:
        reasons.append('legacy_change_or_temporal_regression')
    for task in ('sn7/new', 'sn7/dem'):
        if metrics[task]['support'] == 0:
            reasons.append(task+':missing_validation_support')
        for metric in ('recall', 'f1'):
            if metrics[task][metric] < reference[task][metric]-.03:
                reasons.append(task+':'+metric+'_regression')
    event_f1 = sum(metrics[t]['f1'] for t in ('sn7/new', 'sn7/dem'))/2
    base.update(score=base['score']+.25*event_f1, eligible=not reasons,
                rejection_reasons=reasons, sn7_event_macro_f1=event_f1)
    return base


class EventPairs(b.Pairs):
    def __getitem__(self, item):
        index, target, sample_seed = item
        # Local seed defines identical crops/augmentations in both arms.
        state = random.getstate()
        random.seed(sample_seed)
        try:
            row = self.rows[index]
            a = b.load_arrays(row)
            h,w = a['cd'].shape
            a = {k:np.pad(v, ((0,max(0,512-h)),(0,max(0,512-w)))+(((0,0),) if v.ndim==3 else ()),
                         constant_values=255 if k in ('sem1','sem2','presence1','presence2') else 0)
                 for k,v in a.items()}
            valid = (a['valid'] > 0)
            if target in ('new','dem'):
                valid &= a['dv'] > 0
            elif target == 'stable':
                valid &= a['sv'] > 0
            yy,xx = np.where(valid & (a[target] > 0)) if target != 'ordinary' else ([],[])
            if len(yy):
                j=random.randrange(len(yy)); y=int(np.clip(yy[j]-128,0,a['cd'].shape[0]-256)); x=int(np.clip(xx[j]-128,0,a['cd'].shape[1]-256))
            else:
                y=random.randrange(a['cd'].shape[0]-255); x=random.randrange(a['cd'].shape[1]-255)
            a={k:v[y:y+256,x:x+256] for k,v in a.items()}
            rot=random.randrange(4); flip=random.random()<.5
            a={k:np.rot90(v,rot) for k,v in a.items()}
            if flip:a={k:np.flip(v,1) for k,v in a.items()}
            if random.random()<.5:
                for k,l in [('a','b'),('sem1','sem2'),('presence1','presence2'),('new','dem')]:a[k],a[l]=a[l],a[k]
            result=recovery.slim_tensors(a,row)
            for k in ('a','b'):result[k]=(result[k]*random.uniform(.85,1.15)+random.uniform(-.06,.06)).clamp(0,1)
            return result
        finally:
            random.setstate(state)


def pools_for(rows):
    pools=collections.defaultdict(list)
    for i,r in enumerate(rows):
        pools[(r['dataset'],'ordinary')].append(i)
        # Source-specific valid masks verified when sampling and in losses.
        for target in ('new','dem','stable'):
            if r['dataset']=='s2looking' and target!='ordinary':continue
            if r['dataset']=='bandon' and target in ('new','dem'):continue
            if r.get('target_counts',{}).get(target,0)>0:pools[(r['dataset'],target)].append(i)
    return pools


def sampling_plan(pools, count, round_number):
    rng=random.Random(SEED+round_number)
    plan=[]
    for _ in range(count):
        source=rng.choices(['sn7','second','bandon','s2looking'],[.4,.3,.15,.15])[0]
        targets=[t for t in ('new','dem','stable','ordinary') if pools.get((source,t))]
        target=rng.choice(targets)
        plan.append((rng.choice(pools[(source,target)]),target,rng.randrange(2**31)))
    return plan


def update(model, optimizer, scaler, data, weight):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda'):
        out=model(data['a'],data['b'])
        base,_=b.old.loss_function(out,data,'factorized')
        extra=state_loss(out,data)
        loss=base+weight*extra
    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
    scaler.scale(loss).backward();scaler.unscale_(optimizer)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
    if not torch.isfinite(norm):raise ValueError('Nonfinite gradient')
    previous=scaler.get_scale();scaler.step(optimizer);scaler.update()
    return dict(loss=float(loss.detach()),state_loss=float(extra.detach()),updated=scaler.get_scale()>=previous)


def status(stage, **kwargs):
    b.SAVE(WORK/'LIVE_STATUS.json',dict(stage=stage,pid=os.getpid(),updated=time.time(),**kwargs))
    folder=WORK/'report';folder.mkdir(exist_ok=True)
    details=json.dumps(kwargs,ensure_ascii=False,indent=2)
    import html
    (folder/'训练进度.html').write_text('<meta charset="utf-8"><meta http-equiv="refresh" content="30"><h1>事件监督对照训练</h1><p>'+stage+'</p><pre>'+html.escape(details)+'</pre><p>内部研究运行；完成指标以前不宣称精度提升。</p>',encoding='utf-8')


def train_arm(arm, weight, rows, pools, monitor, reference, args):
    folder=WORK/arm;folder.mkdir()
    b.old.seed_all(SEED)
    recovery.wait_memory('initialize',reserve=3*1024**3)
    model=b.load_model(); optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    torch.save(dict(model=model.state_dict(),epoch=0),folder/'best.pth')
    best=choose(reference,reference)['score']; history=[];updates=0
    dataset=EventPairs(rows,True)
    for epoch in range(1,args.rounds+1):
        b.set_training(model)
        plan=sampling_plan(pools,args.steps*2,epoch)
        losses=[];exposure=collections.Counter();positive_pixels=collections.Counter()
        for step in range(args.steps):
            items=plan[step*2:step*2+2]
            batch=recovery.materialize(dataset,items)
            for key in ('new','dem'):
                positive_pixels[key]+=int(((batch[key]>0)&(batch['dv']>0)&(batch['valid']>0)).sum())
            for i,_,_ in items:exposure[rows[i]['dataset']]+=1
            result=update(model,optimizer,scaler,b.to_device(batch),weight)
            updates+=int(result['updated']);losses.append(result['loss'])
            del batch
            if step%16==0:
                status('training',arm=arm,round=epoch,step=step+1,steps=args.steps,updates=updates)
                print('STEP',arm,epoch,step+1,updates,flush=True)
        recovery.release(); status('validation',arm=arm,round=epoch,updates=updates)
        metrics=b.evaluate(model,monitor); selection=choose(metrics,reference)
        record=dict(epoch=epoch,updates=updates,loss=float(np.mean(losses)),validation=metrics,selection=selection,source_exposure=dict(exposure),valid_positive_pixels=dict(positive_pixels))
        history.append(record)
        payload=dict(model=model.state_dict(),epoch=epoch,updates=updates,optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),history=history,rng=recovery.rng_state())
        recovery.save_checkpoint(folder,payload,selection['eligible'] and selection['score']>best)
        if selection['eligible']:best=max(best,selection['score'])
        b.SAVE(folder/'history.json',history)
        print('ROUND',arm,epoch,json.dumps(selection),flush=True)
    del model,optimizer,scaler,dataset;recovery.release()


def main():
    global WORK
    p=argparse.ArgumentParser();p.add_argument('--rounds',type=int,default=6);p.add_argument('--steps',type=int,default=128);p.add_argument('--output',type=Path,default=WORK);args=p.parse_args()
    WORK=args.output.resolve();WORK.mkdir(parents=True,exist_ok=True);b.WORK=WORK
    if (WORK/'PROTOCOL.json').exists():raise FileExistsError('Choose a new output version')
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=True
    b.tensors=recovery.slim_tensors
    assert b.digest(b.PARENT)==b.PARENT_SHA
    assert b.digest(b.OLD/'manifest.json')==b.MANIFEST_SHA
    status('preparing')
    rows=json.loads((b.OLD/'manifest.json').read_text(encoding='utf-8'))
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    monitor=b.old.expand_validation([r for r in val if r['dataset']!='sn7'],24)+b.old.expand_validation([r for r in val if r['dataset']=='sn7'])
    pools=pools_for(train)
    reference=json.loads((ROOT/'work/temporal_continuation_20261126_v7/PARENT_MONITOR.json').read_text(encoding='utf-8'))
    source=WORK/'source';source.mkdir()
    files=[Path(__file__),ROOT/'research/temporal_tracking/continuation_20261126/train.py',ROOT/'research/temporal_tracking/continuation_20261126/recover.py',ROOT/'research/temporal_tracking/overnight_20261125/train.py',ROOT/'src/urban_monitor/change/models/siamese_unet.py',ROOT/'src/urban_monitor/change/models/temporal_scan.py']
    hashes={}
    for path in files:
        target=source/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target);hashes[str(path.relative_to(ROOT))]=b.digest(path)
    b.SAVE(WORK/'PROTOCOL.json',dict(seed=SEED,args=vars(args)|{'output':str(WORK)},parent_sha256=b.PARENT_SHA,manifest_sha256=b.MANIFEST_SHA,source_hashes=hashes,
        arms={'event_sampling_control':0.,'event_balanced_state':.25},architecture='same factorized ResNet34',sampling='SN7 .4 SECOND .3 BANDON .15 S2Looking .15; equal available target pools; matched deterministic crops',
        selection='legacy gates plus SN7 new/dem recall and F1 regression <=3pp; fixed threshold .5',pool_sizes={str(k):len(v) for k,v in pools.items()},
        limitations=['source protocol directions except SN7 ordered source months','historical parent exposure','no fresh initialization or new multi-date architecture in this ablation','internal AOI evaluation is not independent city validation'],test_images_read=0,production_qualified=False))
    # Real masked event windows and a genuine optimizer update before long run.
    b.old.seed_all(SEED);model=b.load_model();opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5);scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    smoke_items=[(pools[('sn7',t)][0],t,SEED+j) for j,t in enumerate(('new','dem'))]
    batch=recovery.materialize(EventPairs(train,True),smoke_items)
    counts={k:int(((batch[k]>0)&(batch['dv']>0)).sum()) for k in ('new','dem')}
    before=model.base.demolition_head.weight.detach().clone();b.set_training(model)
    result=update(model,opt,scaler,b.to_device(batch),.25)
    assert result['updated'] and not torch.equal(before,model.base.demolition_head.weight)
    b.SAVE(WORK/'SMOKE.json',dict(result=result,valid_positive_pixels=counts,demolition_parameters_changed=True))
    del model,opt,scaler,batch,before;recovery.release()
    for arm,weight in [('event_sampling_control',0.),('event_balanced_state',.25)]:train_arm(arm,weight,train,pools,monitor,reference,args)
    status('full_validation')
    results={}
    for arm in ('event_sampling_control','event_balanced_state'):
        model=b.load_model();payload=torch.load(WORK/arm/'best.pth',map_location='cpu',weights_only=False);model.load_state_dict(payload['model']);epoch=payload['epoch'];del payload
        results[arm]=dict(selected_epoch=epoch,sha256=b.digest(WORK/arm/'best.pth'),validation=b.evaluate(model,b.old.expand_validation(val)))
        b.SAVE(WORK/'RESULTS.json',results);del model;recovery.release()
    columns=['second/new','second/dem','bandon/stable','sn7/stable','sn7/new','sn7/dem']
    body='<meta charset="utf-8"><h1>事件监督对照结果</h1><p>验证集用于内选；本轮未读取测试图像，没有独立城市精度结论。</p><table border="1"><tr><th>组别</th><th>入选轮次</th>'+''.join('<th>'+k+' F1</th>' for k in columns)+'</tr>'
    for arm,result in results.items():
        body+='<tr><td>'+arm+'</td><td>'+str(result['selected_epoch'])+'</td>'+''.join('<td>%.4f</td>'%result['validation'][k]['f1'] for k in columns)+'</tr>'
    body+='</table><p>轮次0表示保留父权重。固定0.5阈值；完整指标和有效分母见RESULTS.json。当前实验仅比较共同事件采样下的附加平衡监督，未执行全新初始化或多期架构实验。</p>'
    (WORK/'report/训练报告.html').write_text(body,encoding='utf-8')
    status('complete',results=str(WORK/'RESULTS.json'),report=str(WORK/'report/训练报告.html'),production_qualified=False)


if __name__=='__main__':
    try:main()
    except Exception:
        status('failed',traceback=traceback.format_exc())
        raise
