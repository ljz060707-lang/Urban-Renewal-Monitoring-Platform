"""Controlled overnight training on corrected, explicitly masked public supervision."""
from pathlib import Path
import argparse, collections, hashlib, json, math, random, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.models import ResNet34_Weights
from urban_monitor.change.models.siamese_unet import MultiTaskSiameseUNet

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work/temporal_20261125'
SEED=20261125
MASK_KEYS=('cd','valid','dv','new','dem','sem1','sem2','stable','sv','presence1','presence2')

def effective_masks(dataset,arrays):
    if dataset=='bandon':
        # Provided no-change GT rules out BOTH directions. Changed pixels have
        # no directional annotation and remain excluded, even if roof masks move.
        arrays['dv']=((arrays['valid']>0)&(arrays['cd']==0)).astype('uint8')
    return arrays

def save_json(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    import os
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    for attempt in range(50):
        try:tmp.replace(p);break
        except PermissionError:
            if attempt==49:raise
            time.sleep(.1)

def seed_all(seed=SEED):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)

class Pairs(Dataset):
    def __init__(self,rows,training=False):self.rows=rows;self.training=training
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        with np.load(row['cache']) as z:arr={k:z[k] for k in ('a','b')+MASK_KEYS}
        arr=effective_masks(row['dataset'],arr)
        h,w=arr['a'].shape[:2]
        if h<512 or w<512:
            for k,v in arr.items():
                padding=((0,512-h),(0,512-w))+(((0,0),) if v.ndim==3 else ())
                arr[k]=np.pad(v,padding,constant_values=255 if k in ('sem1','sem2','presence1','presence2') else 0)
        h,w=arr['a'].shape[:2];side=256
        if self.training:
            # Event-centred and ordinary crops; no validation-dependent sampling.
            target=random.choice(('new','dem','stable','ordinary'))
            ys,xs=np.where((arr.get(target,np.zeros((h,w)))>0)&(arr['valid']>0))
            if len(ys) and random.random()<.7:
                j=random.randrange(len(ys));y=int(np.clip(ys[j]-side//2,0,h-side));x=int(np.clip(xs[j]-side//2,0,w-side))
            else:y=random.randrange(h-side+1);x=random.randrange(w-side+1)
        else:
            # Evaluation dataset expands every native512 patch into all 256 windows.
            q=row.get('quadrant',0);y=(q//2)*256;x=(q%2)*256
        arr={k:v[y:y+side,x:x+side] for k,v in arr.items()}
        if self.training:
            rot=random.randrange(4)
            arr={k:np.rot90(v,rot) for k,v in arr.items()}
            if random.random()<.5:arr={k:np.flip(v,axis=1) for k,v in arr.items()}
            if random.random()<.5:
                for a,b in [('a','b'),('sem1','sem2'),('presence1','presence2'),('new','dem')]:arr[a],arr[b]=arr[b],arr[a]
        result={k:torch.from_numpy(np.ascontiguousarray(v)).long() for k,v in arr.items() if k not in ('a','b')}
        for key in ('a','b'):
            v=torch.from_numpy(np.ascontiguousarray(arr[key].transpose(2,0,1))).float()/255
            if self.training:v=(v*random.uniform(.85,1.15)+random.uniform(-.06,.06)).clamp(0,1)
            result[key]=v
        result['dataset']=row['dataset'];result['id']=row['id'];result['quadrant']=row.get('quadrant',-1);return result

class SemanticFPN(nn.Module):
    def __init__(self):
        super().__init__();self.project=nn.ModuleList([nn.Conv2d(c,32,1) for c in (64,64,128,256,512)])
        self.refine=nn.Sequential(nn.Conv2d(32,32,3,padding=1),nn.GroupNorm(8,32),nn.ReLU(),nn.Conv2d(32,32,3,padding=1),nn.ReLU())
    def forward(self,features,size):
        shape=features[0].shape[-2:]
        x=sum(F.interpolate(layer(f),size=shape,mode='bilinear',align_corners=False) for layer,f in zip(self.project,features))
        return F.interpolate(self.refine(x),size=size,mode='bilinear',align_corners=False)

class StateModel(nn.Module):
    def __init__(self,variant='baseline',pretrained=False):
        super().__init__();self.variant=variant
        self.base=MultiTaskSiameseUNet(semantic_classes=7,dropout=.1,
             temporal_fusion='interleaved_scan' if variant=='factorized_scan' else 'difference')
        if pretrained:
            import ssl,certifi,urllib.request
            url=ResNet34_Weights.DEFAULT.url
            p=Path(torch.hub.get_dir())/'checkpoints'/url.rsplit('/',1)[-1]
            if not p.exists():
                p.parent.mkdir(parents=True,exist_ok=True)
                for attempt in range(3):
                    with urllib.request.urlopen(url+'?overnight='+str(attempt),context=ssl.create_default_context(cafile=certifi.where()),timeout=90) as response,p.with_suffix('.tmp').open('wb') as handle:
                        import shutil
                        shutil.copyfileobj(response,handle)
                    checksum=hashlib.sha256(p.with_suffix('.tmp').read_bytes()).hexdigest()
                    print('ImageNet download',attempt,p.with_suffix('.tmp').stat().st_size,checksum,flush=True)
                    if checksum.startswith('b627a593'):
                        p.with_suffix('.tmp').replace(p);break
                if not p.exists():raise ValueError('ImageNet weight checksum mismatch after retries')
            state=torch.load(p,map_location='cpu')
            mapped={}
            for k,v in state.items():
                if k.startswith('conv1.'):k='stem.0.'+k[6:]
                elif k.startswith('bn1.'):k='stem.1.'+k[4:]
                if not k.startswith('fc.'):mapped[k]=v
            self.base.load_state_dict(mapped,strict=False)
        self.stable=nn.Conv2d(32,1,1)
        self.presence=nn.Conv2d(32,1,1)
        self.presence2=nn.Conv2d(32,1,1) if variant=='baseline' else None
        if variant!='baseline':
            # Added scan parameters must not shift initialization of the shared
            # semantic branch in the factorized-vs-scan ablation.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(SEED+1)
                self.single=SemanticFPN();self.semantic=nn.Conv2d(32,7,1)
        for p in self.base.uncertainty_head.parameters():p.requires_grad=False
        if variant!='baseline':
            for head in (self.base.semantic_t1_head,self.base.semantic_t2_head):
                for p in head.parameters():p.requires_grad=False
    def forward(self,a,b):
        mean=a.new_tensor([.485,.456,.406])[None,:,None,None];std=a.new_tensor([.229,.224,.225])[None,:,None,None]
        a=(a-mean)/std;b=(b-mean)/std
        m=self.base;f1=m._encode(a);f2=m._encode(b);f=m._fuse(f1,f2)
        if m.temporal_fusion=='interleaved_scan':
            for level,scan in enumerate(m.temporal_scans,start=2):f[level]=scan(f1[level],f2[level])
        x=m.bottleneck(f[4]);x=m.dec4(x,f[3]);x=m.dec3(x,f[2]);x=m.dec2(x,f[1]);x=m.dec1(x,f[0]);x=m.full(x)
        x=F.interpolate(x,size=a.shape[-2:],mode='bilinear',align_corners=False)
        out=dict(cd=m.binary_change_head(x)[:,0],new=m.new_building_head(x)[:,0],dem=m.demolition_head(x)[:,0],stable=self.stable(x)[:,0])
        if self.variant=='baseline':
            out.update(sem1=m.semantic_t1_head(x),sem2=m.semantic_t2_head(x),presence1=self.presence(x)[:,0],presence2=self.presence2(x)[:,0])
        else:
            u=self.single(f1,a.shape[-2:]);v=self.single(f2,b.shape[-2:])
            out.update(sem1=self.semantic(u),sem2=self.semantic(v),presence1=self.presence(u)[:,0],presence2=self.presence(v)[:,0])
        return out

def binary_loss(logits,target,valid,pos_weight=2.):
    valid=valid.float();target=target.float();den=valid.sum()
    if not bool(den):return logits.sum()*0
    bce=(F.binary_cross_entropy_with_logits(logits.float(),target,reduction='none',pos_weight=torch.tensor(pos_weight,device=logits.device))*valid).sum()/den
    p=logits.float().sigmoid()*valid;t=target*valid
    dice=1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
    return bce+dice

def loss_function(out,batch,variant):
    pieces={}
    for key,mask in [('cd','valid'),('new','dv'),('dem','dv'),('stable','sv')]:
        pieces[key]=binary_loss(out[key],batch[key],batch[mask])
    for key in ('sem1','sem2'):
        valid=batch[key]!=255
        pieces[key]=F.cross_entropy(out[key].float(),batch[key],ignore_index=255,reduction='sum')/valid.sum().clamp_min(1)
    for key in ('presence1','presence2'):
        valid=batch[key]!=255
        # Changed-region SECOND semantics can supervise presence where supplied.
        sem=batch['sem1' if key.endswith('1') else 'sem2']
        target=torch.where(valid,batch[key],(sem==5).long());valid=valid|(sem!=255)
        pieces[key]=binary_loss(out[key],target,valid)
    total=pieces['cd']+pieces['new']+pieces['dem']+pieces['stable']+.25*(pieces['sem1']+pieces['sem2'])+.35*(pieces['presence1']+pieces['presence2'])
    if variant!='baseline':
        valid=(batch['presence1']!=255)&(batch['presence2']!=255)&(batch['sv']>0)&(batch['dv']>0)
        p1=out['presence1'].float().sigmoid();p2=out['presence2'].float().sigmoid()
        targets={'new':(1-p1)*p2,'dem':p1*(1-p2),'stable':p1*p2}
        consistency=sum(((out[k].float().sigmoid()-v)**2*valid).sum()/valid.sum().clamp_min(1) for k,v in targets.items())
        exclusivity=(out['new'].float().sigmoid()*out['dem'].float().sigmoid()*batch['dv']).mean()
        pieces['consistency']=consistency;pieces['exclusivity']=exclusivity
        total=total+.3*consistency+.1*exclusivity
    return total,pieces

def expand_validation(rows,limit_per_dataset=None):
    selected=[]
    for dataset in sorted(set(r['dataset'] for r in rows)):
        group=sorted([r for r in rows if r['dataset']==dataset],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
        if limit_per_dataset:group=group[:limit_per_dataset]
        for r in group:
            with np.load(r['cache']) as z:h,w=z['cd'].shape
            for q in range(4):
                if (q//2)*256<h and(q%2)*256<w:selected.append({**r,'quadrant':q})
    return selected

def scores(c):
    tp,fp,fn,tn=map(int,c);return dict(tp=tp,fp=fp,fn=fn,tn=tn,
        precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),iou=tp/max(tp+fp+fn,1),
        false_positive_rate=fp/max(fp+tn,1),support=tp+fn,pixels=tp+fp+fn+tn)

def temporal_stability_counts(observations):
    """Aggregate only >=3 linked intervals of GT-persistent building pixels."""
    flips=np.zeros(4,np.int64);missing=np.zeros(4,np.int64);groups=0
    for records in observations.values():
        records=sorted(records,key=lambda r:r[0]);chains=[];chain=[]
        for r in records:
            if chain and chain[-1][1]!=r[0]:
                chains.append(chain);chain=[]
            chain.append(r)
        if chain:chains.append(chain)
        for chain in chains:
            if len(chain)<3:continue
            valid=np.logical_and.reduce([r[4] for r in chain])
            if not valid.any():continue
            frames=[chain[0][2]]+[r[3] for r in chain]
            predictions=np.stack([p[valid] for p in frames])
            f=int((predictions[1:]!=predictions[:-1]).sum());n=int(predictions[1:].size)
            absent=int((~predictions).sum());alln=int(predictions.size)
            flips+=np.array([0,f,0,n-f]);missing+=np.array([0,absent,0,alln-absent]);groups+=1
    return flips,missing,groups

@torch.no_grad()
def evaluate(model,loader,device,max_batches=None,temporal=False):
    model.eval();counts=collections.defaultdict(lambda:np.zeros(4,np.int64));total=0.;n=0
    sequences=collections.defaultdict(list)
    for i,batch in enumerate(loader):
        if max_batches is not None and i>=max_batches:break
        data={k:v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
        with torch.autocast('cuda',enabled=device.type=='cuda'):
            out=model(data['a'],data['b']);loss,_=loss_function(out,data,model.variant)
        total+=float(loss);n+=1
        if temporal:
            import re
            for j,ds in enumerate(batch['dataset']):
                if ds!='sn7':continue
                match=re.fullmatch(r'(.+)_(\d{4}_\d{2})_(\d{4}_\d{2})_(\d+)_(\d+)',batch['id'][j])
                if not match:raise ValueError('SN7 record is missing ordered source months')
                aoi,t1,t2,y,x=match.groups();key=(aoi,y,x,int(batch['quadrant'][j]))
                p1=(out['presence1'][j].float().sigmoid()>=.5).cpu().numpy()
                p2=(out['presence2'][j].float().sigmoid()>=.5).cpu().numpy()
                valid=((data['stable'][j]>0)&(data['sv'][j]>0)).cpu().numpy()
                sequences[key].append((t1,t2,p1,p2,valid))
        for key,mask in [('cd','valid'),('new','dv'),('dem','dv'),('stable','sv')]:
            p=out[key].float().sigmoid()>=.5;t=data[key]>0;v=data[mask]>0
            for j,ds in enumerate(batch['dataset']):
                counts[ds+'/'+key]+=np.array([int((p[j]&t[j]&v[j]).sum()),int((p[j]&~t[j]&v[j]).sum()),int((~p[j]&t[j]&v[j]).sum()),int((~p[j]&~t[j]&v[j]).sum())])
        # Stable is specifically stable buildings, not all unchanged background.
        p=(out['new'].float().sigmoid()>=.5)|(out['dem'].float().sigmoid()>=.5)
        for j,ds in enumerate(batch['dataset']):
            v=(data['stable'][j]>0)&(data['sv'][j]>0)
            counts[ds+'/stable_event_false_alarm']+=np.array([0,int((p[j]&v).sum()),0,int((~p[j]&v).sum())])
    if temporal:
        flips,missing,groups=temporal_stability_counts(sequences)
        counts['sn7/temporal_presence_flicker']=flips;counts['sn7/temporal_stable_missing']=missing
    metrics={k:scores(v) for k,v in counts.items()};metrics['loss']=total/max(n,1)
    if temporal:metrics['temporal_stable_groups']=groups
    # Equal task weighting, avoiding domination by easy unchanged pixels.
    terms=[m['f1'] for k,m in metrics.items() if isinstance(m,dict) and m['support']>0 and k.split('/')[-1] in('cd','new','dem','stable')]
    metrics['selection_macro_f1']=sum(terms)/max(len(terms),1)
    return metrics

def data_loaders(rows,batch=4,workers=2):
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    freq=collections.Counter(r['dataset'] for r in train);ds_weight={'second':.25,'s2looking':.35,'sn7':.15,'bandon':.25}
    weights=[ds_weight[r['dataset']]/freq[r['dataset']] for r in train]
    generator=torch.Generator().manual_seed(SEED)
    sampler=WeightedRandomSampler(weights,num_samples=2048,replacement=True,generator=generator)
    loader=DataLoader(Pairs(train,True),batch_size=batch,sampler=sampler,num_workers=workers,pin_memory=True,persistent_workers=workers>0)
    monitor=expand_validation(val,24)
    vloader=DataLoader(Pairs(monitor),batch_size=batch,shuffle=False,num_workers=workers,pin_memory=True,persistent_workers=workers>0)
    return loader,vloader,dict(train_counts=dict(freq),validation_full_patches=len(val),monitor_windows=len(monitor),sampling=ds_weight)

def train_variant(variant,args,initial):
    seed_all();folder=WORK/'runs'/variant;folder.mkdir(parents=True,exist_ok=True)
    save_json(folder/'EXECUTION.json',dict(arguments=vars(args),created=time.time(),torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
        optimizer='AdamW',learning_rate=1e-4,weight_decay=1e-4,gradient_clip=5,amp=True,seed=SEED,
        manifest_sha256=hashlib.sha256((WORK/'manifest.json').read_bytes()).hexdigest(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}))
    rows=json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))
    loader,vloader,summary=data_loaders(rows,args.batch,args.workers)
    device=torch.device('cuda');model=StateModel(variant).to(device)
    payload=torch.load(initial,map_location='cpu');missing,unexpected=model.load_state_dict(payload,strict=False)
    save_json(folder/'INITIALIZATION.json',dict(source=str(initial),sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),missing=missing,unexpected=unexpected,**summary))
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler();history=[];step=0;best=-1;start=time.time();epoch_start=0
    resume=folder/'last.pth'
    if resume.exists():
        p=torch.load(resume,map_location='cpu');model.load_state_dict(p['model']);optimizer.load_state_dict(p['optimizer']);scaler.load_state_dict(p['scaler'])
        history=p['history'];step=p['step'];best=p['best'];epoch_start=p['epoch']+1
    # Model construction consumes a different number of random draws by variant.
    # Reset before loader workers start so crops, reversal and dropout are paired.
    seed_all()
    initial_metrics=evaluate(model,vloader,device)
    save_json(folder/'initial_metrics.json',initial_metrics)
    for epoch in range(epoch_start,args.epochs):
        if time.time()>args.stop_at:break
        model.train();running=collections.defaultdict(float);batches=0;t0=time.time()
        for batch in loader:
            if time.time()>args.stop_at:break
            data={k:v.to(device,non_blocking=True) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                out=model(data['a'],data['b']);loss,pieces=loss_function(out,data,variant)
            if not torch.isfinite(loss):raise RuntimeError('Non-finite loss; refusing to report a successful run')
            scaler.scale(loss).backward();scaler.unscale_(optimizer);grad=nn.utils.clip_grad_norm_(model.parameters(),5.)
            scaler.step(optimizer);scaler.update();step+=1;batches+=1
            running['loss']+=float(loss.detach());running['gradient_norm']+=float(grad)
            for k,v in pieces.items():running[k]+=float(v.detach())
            if step%25==0:
                progress=dict(variant=variant,epoch=epoch+1,step=step,loss=float(loss),seconds=time.time()-start,updated=time.time(),gpu_allocated_gb=torch.cuda.memory_allocated()/1e9)
                save_json(WORK/'LIVE_STATUS.json',progress);print(json.dumps(progress),flush=True)
        if not batches:break
        metrics=evaluate(model,vloader,device)
        row=dict(epoch=epoch+1,step=step,train={k:v/batches for k,v in running.items()},validation=metrics,seconds=time.time()-t0,elapsed=time.time()-start)
        history.append(row);save_json(folder/'history.json',history)
        score=metrics['selection_macro_f1'];is_best=score>best;best=max(best,score)
        checkpoint=dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),epoch=epoch,step=step,best=best,history=history,variant=variant)
        torch.save(checkpoint,folder/'last.tmp');(folder/'last.tmp').replace(folder/'last.pth')
        if is_best:torch.save(dict(model=model.state_dict(),variant=variant,epoch=epoch+1,step=step,metrics=metrics),folder/'best.pth')
        print('EPOCH',variant,epoch+1,'macroF1',score,'seconds',row['seconds'],flush=True)
        save_json(folder/'RUN_STATUS.json',dict(status='training',epoch=epoch+1,step=step,best=best,updated=time.time()))
    save_json(folder/'RUN_STATUS.json',dict(status='trained',epochs=len(history),step=step,best=best,updated=time.time(),time_bounded=time.time()>args.stop_at))
    return folder

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variant',default='baseline');parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--batch',type=int,default=4);parser.add_argument('--workers',type=int,default=2);parser.add_argument('--stop-at',type=float,default=time.time()+3600*2)
    parser.add_argument('--initialize',action='store_true');parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True;torch.backends.cuda.matmul.allow_tf32=True
    initial=WORK/'initial.pth'
    if args.initialize or not initial.exists():
        seed_all();m=StateModel('baseline',pretrained=True);torch.save(m.state_dict(),initial)
        save_json(WORK/'INITIAL_WEIGHTS.json',dict(path=str(initial),sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),source='torchvision ResNet34 ImageNet1K V1 encoder; all change heads seeded20261125',torch=torch.__version__,gpu=torch.cuda.get_device_name(0)))
    if args.initialize and not args.smoke:return
    if args.smoke:
        p=next((WORK/'cache/second/train').glob('*.npz'))
        row=dict(cache=str(p),dataset='second',id=p.stem)
        batch=next(iter(DataLoader(Pairs([row]*args.batch,True),batch_size=args.batch)))
        receipt=[]
        for variant in ('baseline','factorized','factorized_scan'):
            seed_all();m=StateModel(variant).cuda();m.load_state_dict(torch.load(initial),strict=False)
            b={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
            opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=1e-4);scaler=torch.cuda.amp.GradScaler()
            torch.cuda.reset_peak_memory_stats();t0=time.time()
            for step in range(3):
                opt.zero_grad(set_to_none=True)
                with torch.autocast('cuda'):o=m(b['a'],b['b']);loss,pieces=loss_function(o,b,variant)
                scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            torch.cuda.synchronize()
            rec=dict(variant=variant,loss=float(loss),seconds_per_step=(time.time()-t0)/3,batch=args.batch,
                     peak_gb=torch.cuda.max_memory_allocated()/1e9,optimizer_steps=3,finite=bool(torch.isfinite(loss)))
            receipt.append(rec);print(rec,flush=True);del m,o,loss,opt,scaler;torch.cuda.empty_cache()
        save_json(WORK/'GPU_SMOKE.json',dict(real_second_pair=str(p),results=receipt,accuracy_evidence=False))
        return
    if (WORK/'initial_second.pth').exists():initial=WORK/'initial_second.pth'
    if (WORK/'initial_joint.pth').exists():initial=WORK/'initial_joint.pth'
    train_variant(args.variant,args,initial)

if __name__=='__main__':main()
