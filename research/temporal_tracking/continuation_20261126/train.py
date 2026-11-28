"""Matched continuation with quarantined direction labels and GT-only sequences.

Imports the immutable previous model definition; never modifies its run or cache.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import html
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
OLD = ROOT / 'work/temporal_20261125'
WORK = ROOT / 'work/temporal_continuation_20261126'
sys.path.insert(0, str(ROOT / 'research/temporal_tracking/overnight_20261125'))
# This file is also called train.py: explicitly load the frozen module by path.
import importlib.util
spec = importlib.util.spec_from_file_location('frozen_temporal_train', sys.path[0]+'/train.py')
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

SEED = 20261126
PARENT = OLD / 'extended/runs/factorized/best.pth'
PARENT_SHA = '0cd88ce67056f93af9a2ba2cc097fcee75c92e6509d011b0e0796d7af4eea82a'
MANIFEST_SHA = '550f691a7836938905610f992de46fa60f674f8cd6915db9e10cf1c8507a2ea2'
SAVE = old.save_json


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def load_arrays(row):
    with np.load(row['cache']) as z:
        a = {k: z[k] for k in ('a', 'b')+old.MASK_KEYS}
    a = old.effective_masks(row['dataset'], a)
    if row['dataset']=='bandon' and row['split']=='validation':
        with np.load(OLD/'bandon_validation_correction/labels'/(row['id']+'.npz')) as z:
            a.update({k: z[k] for k in ('cd', 'valid', 'dv', 'stable', 'sv')})
    if row['dataset']=='s2looking':
        # Author label directions have not been harmonized to chronological slots.
        # Keep their union CD supervision; provide no new/dem gradients or scores.
        a['dv'] = np.zeros_like(a['dv'])
    return a


def tensors(a, row):
    r = {k: torch.from_numpy(np.ascontiguousarray(a[k])).long() for k in old.MASK_KEYS}
    for k in ('a', 'b'):
        r[k] = torch.from_numpy(np.ascontiguousarray(a[k].transpose(2, 0, 1))).float()/255
    r.update(dataset=row['dataset'], id=row['id'], quadrant=row.get('quadrant', -1))
    return r


class Pairs(Dataset):
    def __init__(self, rows, training=False):
        self.rows, self.training = rows, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        a = load_arrays(row)
        h, w = a['cd'].shape
        if h<512 or w<512:
            a = {k: np.pad(v, ((0,512-h),(0,512-w))+(((0,0),) if v.ndim==3 else ()),
                          constant_values=255 if k in ('sem1','sem2','presence1','presence2') else 0)
                 for k, v in a.items()}
        if self.training:
            target = random.choice(('new','dem','stable','ordinary'))
            yy, xx = np.where((a.get(target, np.zeros((512,512)))>0)&(a['valid']>0))
            if len(yy) and random.random()<.7:
                j=random.randrange(len(yy));y=int(np.clip(yy[j]-128,0,256));x=int(np.clip(xx[j]-128,0,256))
            else:
                y=random.randrange(257);x=random.randrange(257)
        else:
            q=row['quadrant'];y=(q//2)*256;x=(q%2)*256
        a={k:v[y:y+256,x:x+256] for k,v in a.items()}
        if self.training:
            rot=random.randrange(4);flip=random.random()<.5
            a={k:np.rot90(v,rot) for k,v in a.items()}
            if flip:a={k:np.flip(v,1) for k,v in a.items()}
            if random.random()<.5:
                for k,l in [('a','b'),('sem1','sem2'),('presence1','presence2'),('new','dem')]:a[k],a[l]=a[l],a[k]
        result=tensors(a,row)
        if self.training:
            for k in ('a','b'):result[k]=(result[k]*random.uniform(.85,1.15)+random.uniform(-.06,.06)).clamp(0,1)
        return result


def chain_indices(rows, split):
    """All three-linked-interval candidates; split and source-month checks mandatory."""
    groups=collections.defaultdict(list)
    for row in rows:
        if row['dataset']!='sn7' or row['split']!=split:continue
        m=re.fullmatch(r'(.+)_(\d{4}_\d{2})_(\d{4}_\d{2})_(\d+)_(\d+)',row['id'])
        if not m:raise ValueError(row['id'])
        aoi,t1,t2,y,x=m.groups()
        assert t1<t2
        groups[(aoi,y,x)].append((t1,t2,row))
    result=[]
    for key, group in sorted(groups.items()):
        group=sorted(group)
        for i in range(len(group)-2):
            chain=group[i:i+3]
            if any(chain[j][1]!=chain[j+1][0] for j in (0,1)):continue
            # Read label fields only; no evaluation or test-source chain selection.
            masks=[]
            for _,_,r in chain:
                with np.load(r['cache']) as z:
                    masks.append((z['stable']>0)&(z['sv']>0)&(z['valid']>0))
            common=np.logical_and.reduce(masks)
            for q in range(4):
                y=(q//2)*256;x=(q%2)*256;mask=common[y:y+256,x:x+256]
                if mask.shape==(256,256) and mask.sum()>=64:
                    result.append(dict(rows=[r[2] for r in chain],quadrant=q,
                                       months=[chain[0][0]]+[r[1] for r in chain],
                                       persistent_pixels=int(mask.sum())))
    assert result, split
    return result


class Sequences(Dataset):
    def __init__(self, chains):self.chains=chains
    def __len__(self):return len(self.chains)
    def __getitem__(self, i):
        c=self.chains[i];q=c['quadrant'];y=(q//2)*256;x=(q%2)*256
        arrays=[{k:v[y:y+256,x:x+256] for k,v in load_arrays(r).items()} for r in c['rows']]
        for j in (0,1):
            if not np.array_equal(arrays[j]['b'],arrays[j+1]['a']):
                raise ValueError('Linked month RGB mismatch')
        mask=np.logical_and.reduce([(a['stable']>0)&(a['sv']>0)&(a['valid']>0) for a in arrays])
        assert mask.sum()==c['persistent_pixels']
        rot=random.randrange(4);flip=random.random()<.5
        def aug(a):
            a=np.rot90(a,rot)
            return np.flip(a,1) if flip else a
        mask=aug(mask)
        arrays=[{k:aug(v) for k,v in a.items()} for a in arrays]
        samples=[tensors(a,r) for a,r in zip(arrays,c['rows'])]
        batch={k:torch.stack([a[k] for a in samples]) for k in ('a','b')+old.MASK_KEYS}
        # One shared radiometric transform preserves equality at repeated dates.
        gain=random.uniform(.9,1.1);bias=random.uniform(-.03,.03)
        for k in ('a','b'):batch[k]=(batch[k]*gain+bias).clamp(0,1)
        batch['persistent']=torch.from_numpy(np.ascontiguousarray(mask)).bool()
        batch['dataset']=['sn7']*3
        return batch


def temporal_loss(out, mask):
    """Only GT-persistent building interiors; actual event pixels get zero gradient."""
    p=torch.cat([out['presence1'][:1],out['presence2']],0).float()
    if not bool(mask.any()):return p.sum()*0
    logits=p[:,mask]
    anchor=F.binary_cross_entropy_with_logits(logits,torch.ones_like(logits))
    prob=logits.sigmoid()
    variance=((prob-prob.mean(0,keepdim=True))**2).mean()
    return anchor+variance


def set_training(model):
    model.train()
    # Same fixed inherited BN buffers in both arms, with affine weights trainable.
    for m in model.modules():
        if isinstance(m,nn.modules.batchnorm._BatchNorm):m.eval()


def to_device(batch):
    return {k:v.cuda(non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


def step(model, optimizer, scaler, data, weight=0.):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda'):
        out=model(data['a'],data['b'])
        loss,pieces=old.loss_function(out,data,'factorized')
        temporal=temporal_loss(out,data['persistent']) if 'persistent' in data else loss*0
        loss=loss+weight*temporal
    if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
    scaler.scale(loss).backward();scaler.unscale_(optimizer)
    norm=nn.utils.clip_grad_norm_(model.parameters(),5.)
    before=scaler.get_scale();scaler.step(optimizer);scaler.update()
    updated=scaler.get_scale()>=before
    if updated and not torch.isfinite(norm):raise ValueError('Nonfinite gradient accepted by scaler')
    return dict(loss=float(loss.detach()),temporal=float(temporal.detach()),gradient=float(norm) if torch.isfinite(norm) else None,
                updated=updated,amp_scale=scaler.get_scale())


def load_model():
    model=old.StateModel('factorized').cuda()
    model.load_state_dict(torch.load(PARENT,map_location='cpu')['model'],strict=True)
    return model


def selection(metrics, reference):
    tasks=['second/cd','second/new','second/dem','s2looking/cd','bandon/cd','bandon/stable','sn7/stable']
    macro=sum(metrics[k]['f1'] for k in tasks)/len(tasks)
    flicker=metrics['sn7/temporal_presence_flicker']['false_positive_rate']
    missing=metrics['sn7/temporal_stable_missing']['false_positive_rate']
    # A change in either undesirable rate by >2pp blocks selection, as does a
    # >3pp drop in any of the fixed genuine-change tasks.
    gate=(flicker<=reference['sn7/temporal_presence_flicker']['false_positive_rate']+.02
          and missing<=reference['sn7/temporal_stable_missing']['false_positive_rate']+.02
          and all(metrics[k]['f1']>=reference[k]['f1']-.03 for k in tasks[:5]))
    return dict(score=macro-.25*flicker-.25*missing,macro_f1=macro,
                flicker=flicker,missing=missing,eligible=bool(gate))


def evaluate(model, rows):
    # Windows paging-file commit cannot currently support spawned Torch workers.
    loader=DataLoader(Pairs(rows),batch_size=2,num_workers=0,pin_memory=False)
    return old.evaluate(model,loader,torch.device('cuda'),temporal=True)


def prepare(args):
    WORK.mkdir(parents=True,exist_ok=True)
    if (WORK/'PROTOCOL.json').exists():
        raise FileExistsError('Existing run protocol; choose a new version rather than restarting')
    SAVE(WORK/'LIVE_STATUS.json',dict(stage='preparing_train_sequences',pid=os.getpid(),updated=time.time()))
    assert digest(PARENT)==PARENT_SHA
    assert digest(OLD/'manifest.json')==MANIFEST_SHA
    rows=json.loads((OLD/'manifest.json').read_text(encoding='utf-8'))
    train=[r for r in rows if r['split']=='train']
    val=[r for r in rows if r['split']=='validation']
    # All SN7 validation dates stay together, so flicker is measured on complete
    # chains. Other datasets use the previous deterministic hash-first24 monitor.
    monitor=old.expand_validation([r for r in val if r['dataset']!='sn7'],24)
    monitor+=old.expand_validation([r for r in val if r['dataset']=='sn7'])
    for r in val:
        if r['dataset']=='bandon':
            assert (OLD/'bandon_validation_correction/labels'/(r['id']+'.npz')).is_file()
    chains_path=WORK/'TRAIN_CHAINS.json'
    if chains_path.exists():chains=json.loads(chains_path.read_text(encoding='utf-8'))
    else:
        chains=chain_indices(rows,'train');SAVE(chains_path,chains)
    for c in chains:
        assert all(r['split']=='train' and r['dataset']=='sn7' for r in c['rows'])
    SAVE(WORK/'MONITOR_ROWS.json',monitor)
    protocol=dict(created=time.time(),seed=SEED,arguments=vars(args),parent=str(PARENT),parent_sha256=PARENT_SHA,
                  manifest_sha256=MANIFEST_SHA,git_head=os.popen('git rev-parse HEAD').read().strip(),
                  arms=['protocol_only','sequence_consistency'],sequence_weights=[0.,.5],
                  architecture='same factorized ResNet34; no official ChangeMamba reproduction',
                  data_policy='S2Looking CD union only; dv zero in train/val; BANDON val corrected labels; source arrays never changed',
                  chronology='SN7 ascending source-composite months; other directions source-protocol only; physical event qualification absent',
                  sequence_policy='3 linked train intervals /4 dates; common same-ID stable, sv and event-valid GT interiors; no persistence loss at event pixels',
                  train_counts=dict(collections.Counter(r['dataset'] for r in train)),train_chains=len(chains),
                  sampling=dict(second=.25,s2looking=.20,bandon=.25,sn7=.30),
                  optimizer='fresh AdamW lr=2e-5 weight_decay=1e-4, AMP clip5',bn='inherited running buffers fixed, affine trainable',
                  schedule='each arm12 rounds maximum;256 pair steps plus64 three-pair chain steps/round; chain batches identical in both arms',
                  monitor_windows=len(monitor),selection='mean7taskF1-.25*flicker-.25*missing; reject >2pp temporal-rate regression or >3pp change-task F1 regression against parent',
                  budget='maximum wall clock4h training; full validation/evaluation afterward; operational cap, not convergence claim',
                  evaluation_used_for_selection=False,test_images_read=0,production_qualified=False,
                  inherited_bias='parent came from mixed source directions and legacy monitor; this continuation does not erase prior exposure',
                  frozen_source_hashes={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),Path(__file__).with_name('README.md'),ROOT/'tests/test_temporal_continuation.py',Path(old.__file__),ROOT/'src/urban_monitor/change/models/siamese_unet.py',ROOT/'src/urban_monitor/change/models/temporal_scan.py']})
    SAVE(WORK/'PROTOCOL.json',protocol)
    shutil.copy2(OLD/'manifest.json',WORK/'manifest.json')
    shutil.copy2(PARENT,WORK/'initial_parent.pth')
    assert digest(WORK/'initial_parent.pth')==PARENT_SHA
    inherited=WORK/'inherited';inherited.mkdir(exist_ok=True)
    for name in ('PROTOCOL.json','SUPERVISION_DENOMINATOR_AUDIT.json','bandon_validation_correction/PREPARED.json',
                 'bandon_validation_correction/SOURCE_CROSSCHECK.json','bandon_validation_correction/labels_bundle.zip'):
        source=OLD/name;dest=inherited/name;dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest);assert digest(source)==digest(dest)
    return rows,train,monitor,chains,protocol


def smoke(train, chains):
    old.seed_all(SEED);model=load_model();set_training(model)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    before=model.presence.weight.detach().clone()
    bn={k:v.clone() for k,v in model.state_dict().items() if any(t in k for t in ('running_mean','running_var','num_batches_tracked'))}
    rows=[next(r for r in train if r['dataset']==ds) for ds in ('s2looking','bandon')]
    pair=next(iter(DataLoader(Pairs(rows,True),batch_size=2)))
    assert int(pair['dv'][0].sum())==0
    torch.cuda.reset_peak_memory_stats()
    def successful_step(data,weight=0.):
        attempts=[]
        for _ in range(12):
            result=step(model,optimizer,scaler,data,weight);attempts.append(result)
            if result['updated']:return result,attempts
        raise RuntimeError('AMP failed to find finite gradients after12 retries')
    a,pair_attempts=successful_step(to_device(pair))
    seq=Sequences(chains)[0]
    b,sequence_attempts=successful_step(to_device(seq),.5)
    assert a['updated'] and b['updated'] and not torch.equal(before,model.presence.weight)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in bn.items())
    receipt=dict(status='real_pair_and_four_month_gradient_checks_passed',pair=a,sequence=b,pair_attempts=pair_attempts,sequence_attempts=sequence_attempts,
                 gpu_peak_gb=torch.cuda.max_memory_allocated()/1e9,parent_unchanged=digest(PARENT)==PARENT_SHA,
                 bn_buffers_unchanged=True,source_test_images_read=0,accuracy_evidence=False)
    SAVE(WORK/'SMOKE.json',receipt);print('SMOKE',json.dumps(receipt),flush=True)
    del model,optimizer,scaler,pair,seq;torch.cuda.empty_cache()


def train_arm(arm, weight, train, monitor, chains, reference, stop_at, args):
    old.seed_all(SEED)
    folder=WORK/arm;folder.mkdir()
    model=load_model()
    SAVE(WORK/'LIVE_STATUS.json',dict(stage='checking_matched_initialization',arm=arm,pid=os.getpid(),updated=time.time()))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    frequency=collections.Counter(r['dataset'] for r in train)
    weights={'second':.25,'s2looking':.20,'bandon':.25,'sn7':.30}
    sampler=WeightedRandomSampler([weights[r['dataset']]/frequency[r['dataset']] for r in train],
                                  args.pair_steps*2,replacement=True,generator=torch.Generator().manual_seed(SEED))
    loader=DataLoader(Pairs(train,True),batch_size=2,sampler=sampler,num_workers=0,pin_memory=False)
    seq_loader=DataLoader(Sequences(chains),batch_size=None,
                         sampler=WeightedRandomSampler([1.]*len(chains),args.pair_steps//4,replacement=True,
                                                       generator=torch.Generator().manual_seed(SEED+1)),
                         num_workers=0,pin_memory=False)
    seed_metrics=evaluate(model,monitor)
    assert seed_metrics==reference, 'Matched arm initialization differs'
    SAVE(folder/'initial_metrics.json',seed_metrics)
    best=selection(reference,reference)['score'];history=[];updates=0;attempts=0
    torch.save(dict(model=model.state_dict(),variant='factorized',epoch=0,step=0,metrics=reference,arm=arm),folder/'best.pth')
    # Reset paired sampling/dropout after initialization evaluation in each arm.
    old.seed_all(SEED)
    for epoch in range(args.epochs):
        if time.time()>=stop_at:break
        set_training(model);seq_iterator=iter(seq_loader);sums=collections.Counter();n=0;t0=time.time()
        for i,batch in enumerate(loader):
            if time.time()>=stop_at:break
            stats=step(model,optimizer,scaler,to_device(batch));attempts+=1;updates+=int(stats['updated']);n+=1
            sums.update({k:stats[k] for k in ('loss','temporal','gradient') if stats[k] is not None})
            if attempts>=12 and updates==0:raise RuntimeError('No actual optimizer update in first12 attempts')
            if (i+1)%4==0:
                stats=step(model,optimizer,scaler,to_device(next(seq_iterator)),weight)
                attempts+=1;updates+=int(stats['updated']);sums['sequence_loss']+=stats['loss'];sums['sequence_temporal']+=stats['temporal']
            if (i+1)%16==0:
                SAVE(WORK/'LIVE_STATUS.json',dict(stage='training',arm=arm,epoch=epoch+1,pair_step=i+1,attempts=attempts,
                      updates=updates,loss=stats['loss'],updated=time.time(),production_qualified=False))
                print('STEP',arm,epoch+1,i+1,stats,flush=True)
        if not n:break
        metrics=evaluate(model,monitor);chosen=selection(metrics,reference)
        row=dict(epoch=epoch+1,attempts=attempts,updates=updates,train={k:v/n for k,v in sums.items()},
                 validation=metrics,selection=chosen,seconds=time.time()-t0)
        history.append(row);SAVE(folder/'history.json',history)
        payload=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                     variant='factorized',epoch=epoch+1,step=attempts,updates=updates,metrics=metrics,arm=arm,history=history)
        torch.save(payload,folder/'last.tmp');(folder/'last.tmp').replace(folder/'last.pth')
        if chosen['eligible'] and chosen['score']>best:
            best=chosen['score'];torch.save({k:v for k,v in payload.items() if k not in ('optimizer','scaler','history')},folder/'best.pth')
        print('EPOCH',arm,epoch+1,json.dumps(chosen),flush=True)
        SAVE(folder/'STATUS.json',dict(stage='training',epochs=len(history),attempts=attempts,updates=updates,best_score=best,updated=time.time()))
    SAVE(folder/'STATUS.json',dict(stage='training_finished',epochs=len(history),attempts=attempts,updates=updates,
                                  best_score=best,time_bounded=time.time()>=stop_at,updated=time.time()))
    del model,optimizer,scaler,loader,seq_loader;torch.cuda.empty_cache()


@torch.no_grad()
def gallery(results):
    from PIL import Image,ImageDraw,ImageFont
    selection=json.loads((OLD/'report/temporal_case/SELECTION.json').read_text(encoding='utf-8'))
    frames=[];masks=[];batches=[]
    for i,item in enumerate(selection['intervals']):
        r=item['row'];q=item['quadrant'];y=(q//2)*256;x=(q%2)*256
        a={k:v[y:y+256,x:x+256] for k,v in load_arrays(r).items()}
        if i==0:frames.append(a['a'])
        else:assert np.array_equal(frames[-1],a['a'])
        frames.append(a['b']);masks.append((a['stable']>0)&(a['sv']>0))
        t=tensors(a,r);batches.append(to_device({k:v[None] for k,v in t.items()}))
    mask=np.logical_and.reduce(masks);out=WORK/'report';out.mkdir(exist_ok=True)
    canvas=Image.new('RGB',(1200,120+4*275+60),'white');draw=ImageDraw.Draw(canvas)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',16)
    draw.text((10,5),'固定GT案例：四个来源合成月，约4米；仅案例，不代表总体准确率',font=font,fill='black')
    for i,month in enumerate(selection['source_months']):draw.text((160+260*i,40),month,font=font,fill='black')
    for i,frame in enumerate(frames):canvas.paste(Image.fromarray(frame).resize((250,250)),(150+260*i,85))
    draw.text((5,150),'原始影像',font=font,fill='black')
    receipts=[]
    for j,(label,result) in enumerate(results.items()):
        model=load_model();model.load_state_dict(torch.load(result['checkpoint'],map_location='cpu')['model'],strict=True);model.eval()
        probabilities=[]
        for i,batch in enumerate(batches):
            with torch.autocast('cuda'):pred=model(batch['a'],batch['b'])
            if i==0:probabilities.append(pred['presence1'][0].float().sigmoid().cpu().numpy())
            probabilities.append(pred['presence2'][0].float().sigmoid().cpu().numpy())
        probability=np.stack(probabilities);assert np.isfinite(probability).all()
        prediction=probability>=.5;missing=float((~prediction[:,mask]).mean());flicker=float((prediction[1:,mask]!=prediction[:-1,mask]).mean())
        top=85+(j+1)*275
        draw.text((3,top+40),label.replace('_','\n'),font=font,fill='black')
        draw.text((3,top+110),f'漏判 {missing:.1%}\n跳变 {flicker:.1%}',font=font,fill='black')
        for i,frame in enumerate(frames):
            panel=(np.repeat(frame.mean(2,keepdims=True),3,axis=2)*.5+90).astype('uint8')
            panel[mask&prediction[i]]=(35,180,95);panel[mask&~prediction[i]]=(235,65,70)
            canvas.paste(Image.fromarray(panel).resize((250,250)),(150+260*i,top))
        np.savez_compressed(out/(label+'_case.npz'),presence=probability,persistent_gt=mask)
        receipts.append(dict(model=label,missing=missing,flicker=flicker,persistent_pixels=int(mask.sum())))
        del model;torch.cuda.empty_cache()
    draw.text((5,canvas.height-35),'绿：持续建筑被识别存在；红：漏判；灰：不评价。沿用上轮GT预选窗口，没有按本轮效果挑选。',font=font,fill='black')
    canvas.save(out/'four_month_case.png');SAVE(out/'CASE.json',dict(source_selection=selection,models=receipts))


def report(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=WORK/'report';out.mkdir(exist_ok=True)
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    for arm in ('protocol_only','sequence_consistency'):
        history=json.loads((WORK/arm/'history.json').read_text(encoding='utf-8'))
        x=[r['epoch'] for r in history]
        for a,key in zip(ax,('score','flicker','missing')):a.plot(x,[r['selection'][key] for r in history],label=arm);a.set_title(key);a.set_xlabel('round');a.grid(alpha=.3)
    ax[0].legend();fig.tight_layout();fig.savefig(out/'training_curves.png',dpi=140);plt.close(fig)
    keys=['s2looking/cd','second/new','second/dem','bandon/cd','bandon/stable','sn7/stable','sn7/temporal_presence_flicker','sn7/temporal_stable_missing']
    body='<h1>时序续训：协议修正与四个月一致性对照</h1><p>研究续训；旧模型与上一轮报告未覆盖。S2Looking只监督是否变化，方向资格仍未认证。SN7为历史TRAIN来源分组，非独立城市测试。</p><p>两组来自相同父权重、学习率与样本预算；区别是GT持续建筑区域的四个月存在一致性损失权重为0或0.5。真实变化和无效区不施加该损失。选模同时约束漏判、跳变与变化检出。</p>'
    for split in ('validation','evaluation'):
        body+='<h2>'+split+'</h2><table><tr><th>指标</th>'+''.join('<th>'+x+'</th>' for x in results)+'</tr>'
        for k in keys:
            vals=[]
            for label,r in results.items():
                m=r[split].get(k);val='—' if m is None else f"{m['false_positive_rate'] if 'temporal_' in k else m['f1']:.4f}"
                vals.append('<td>'+val+'</td>')
            body+='<tr><td>'+k+'</td>'+''.join(vals)+'</tr>'
        body+='</table>'
    body+='<p>F1越大越好；temporal_presence_flicker是持续建筑跨期跳变率，temporal_stable_missing是持续建筑按日期漏判率，两者越低越好。均为像素口径。</p>'
    import base64
    for name in ('training_curves.png','four_month_case.png'):
        body+='<img style="max-width:100%" src="data:image/png;base64,'+base64.b64encode((out/name).read_bytes()).decode()+'">'
    body+='<p>如入选epoch=0，表示没有续训权重通过预定门槛，保留父权重。完整原始指标与训练记录见相邻JSON，不自动晋升城市模型。每组实际更新次数和是否触及时限见STATUS.json；若预算不等，不把差异全归于损失设计。</p>'
    (out/'训练报告.html').write_text('<!doctype html><meta charset="utf-8"><style>body{font:16px sans-serif;max-width:1300px;margin:40px auto;line-height:1.7}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:8px}</style>'+body,encoding='utf-8')
    SAVE(out/'RESULTS.json',results)


def finish(rows):
    results={}
    for label,path in [('parent',PARENT)]+[(a,WORK/a/'best.pth') for a in ('protocol_only','sequence_consistency')]:
        SAVE(WORK/'LIVE_STATUS.json',dict(stage='full_evaluation',model=label,updated=time.time()))
        model=load_model();payload=torch.load(path,map_location='cpu');model.load_state_dict(payload['model'],strict=True)
        result=dict(checkpoint=str(path),sha256=digest(path),selected_epoch=payload['epoch'])
        for split in ('validation','evaluation'):
            windows=old.expand_validation([r for r in rows if r['split']==split])
            result[split]=evaluate(model,windows)
            SAVE(WORK/(label+'_FULL_EVALUATION.json'),result)
        results[label]=result
        del model;torch.cuda.empty_cache()
    gallery(results);report(results)
    # One compact capsule avoids thousands of slow small-file F-drive writes.
    archive_base=WORK.parent/(WORK.name+'_complete')
    capsule=Path(shutil.make_archive(str(archive_base),'zip',WORK))
    asset=Path('F:/亚米遥感系统/05_训练记录与模型/按模块管理/06_变化识别/TEMPORAL_CONTINUATION_20261126')
    asset.mkdir(parents=True,exist_ok=True)
    target=asset/capsule.name;shutil.copy2(capsule,target)
    assert digest(capsule)==digest(target)
    SAVE(WORK/'ARCHIVE.json',dict(path=str(target),sha256=digest(target),verified=True))
    delivered=Path('F:/亚米遥感系统/06_验收与审阅/时序续训_20261126')
    delivered.mkdir(parents=True,exist_ok=True)
    for name in ('训练报告.html','RESULTS.json','training_curves.png','four_month_case.png'):
        shutil.copy2(WORK/'report'/name,delivered/name)
        assert digest(WORK/'report'/name)==digest(delivered/name)
    SAVE(WORK/'LIVE_STATUS.json',dict(stage='complete',report=str(WORK/'report/训练报告.html'),archive=str(target),updated=time.time(),production_qualified=False))


def main():
    global WORK
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=12);p.add_argument('--pair-steps',type=int,default=256)
    p.add_argument('--hours',type=float,default=4);p.add_argument('--output',default=str(WORK));args=p.parse_args()
    WORK=Path(args.output).resolve()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=True
    rows,train,monitor,chains,protocol=prepare(args)
    # Snapshot executable dependencies without editing the sealed earlier version.
    snap=WORK/'source';snap.mkdir()
    for name in protocol['frozen_source_hashes']:
        target=snap/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    smoke(train,chains)
    SAVE(WORK/'LIVE_STATUS.json',dict(stage='parent_monitor_evaluation',pid=os.getpid(),updated=time.time()))
    parent=load_model();reference=evaluate(parent,monitor);del parent;torch.cuda.empty_cache()
    assert reference['bandon/cd']['support']>0
    assert reference['sn7/temporal_stable_groups'] if 'sn7/temporal_stable_groups' in reference else reference['temporal_stable_groups']>0
    SAVE(WORK/'PARENT_MONITOR.json',reference)
    # Reserve half the training cap per arm to keep time truncation symmetric.
    start=time.time()
    train_arm('protocol_only',0.,train,monitor,chains,reference,start+args.hours*1800,args)
    train_arm('sequence_consistency',.5,train,monitor,chains,reference,time.time()+args.hours*1800,args)
    finish(rows)


if __name__=='__main__':
    def awake():
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        stopped.wait()
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    stopped=threading.Event();thread=threading.Thread(target=awake,daemon=True);thread.start()
    try:main()
    except Exception:
        SAVE(WORK/'LIVE_STATUS.json',dict(stage='failed',error=traceback.format_exc(),updated=time.time()))
        raise
    finally:stopped.set();thread.join(timeout=2)
