"""Matched frozen/private trainable single-date FPN with presence supervision."""
from pathlib import Path
import argparse,collections,copy,importlib.util,json,random,re,shutil,time,traceback
import numpy as np
import torch
from torch.nn import functional as F

spec=importlib.util.spec_from_file_location('paired',Path(__file__).with_name('train_reversal.py'))
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
r,m=p.r,p.m
PREP=m.ROOT/'work/temporal_sn7_1024_preparation_20261128_v1/WINDOWS.json'
HEAD_SOURCE=m.ROOT/'work/temporal_reversal_20261128_v1/reverse_pairs/last.pth'


class PresenceFeatures(r.j.JointStateModel):
    def __init__(self,student,arm):
        super().__init__(student,'ordered_single');self.feature_arm=arm
        assert arm in ('frozen_fpn','trainable_fpn')
        self.private_single=copy.deepcopy(student.single)
        self.private_presence=copy.deepcopy(student.presence)
        for param in self.private_single.parameters():param.requires_grad=arm=='trainable_fpn'
        for param in self.private_presence.parameters():param.requires_grad=True
        checkpoint=torch.load(HEAD_SOURCE,map_location='cpu',weights_only=False)
        assert checkpoint['updates']==500
        self.head.load_state_dict(checkpoint['head']);self.train()

    def forward(self,first,second):
        paired=self.training and torch.is_grad_enabled()
        if paired:first,second=torch.cat([first,second]),torch.cat([second,first])
        with torch.no_grad():
            mean=first.new_tensor([.485,.456,.406])[None,:,None,None];std=first.new_tensor([.229,.224,.225])[None,:,None,None]
            base=self.student.base
            f1=base._encode((first-mean)/std);f2=base._encode((second-mean)/std)
            f=base._fuse(f1,f2);x=base.bottleneck(f[4])
            for name,level in [('dec4',3),('dec3',2),('dec2',1),('dec1',0)]:x=getattr(base,name)(x,f[level])
            x=F.interpolate(base.full(x),size=first.shape[-2:],mode='bilinear',align_corners=False)
        self.private_single.eval()
        u=self.private_single(f1,first.shape[-2:]);v=self.private_single(f2,first.shape[-2:])
        out=r.j.outputs(self.head(torch.cat([x,u,v,(u-v).abs()],dim=1)))
        out.update(presence1=self.private_presence(u)[:,0].float(),presence2=self.private_presence(v)[:,0].float(),paired=paired)
        return out


def objective(out,data,weights):
    if out['paired']:data=p.paired_data(data,True)
    state=r.j.objective(out,data,weights)
    presence=[]
    for key in ('presence1','presence2'):
        valid=(data['valid']>0)&((data[key]==0)|(data[key]==1))
        presence.append(m.b.old.binary_loss(out[key],(data[key]==1).float(),valid))
    return state+.5*torch.stack(presence).mean()


@torch.no_grad()
def evaluate(model,loader,work,label,temporal=False):
    model.eval();counts=collections.defaultdict(lambda:np.zeros(4,np.int64));sequences=collections.defaultdict(list)
    for i,batch in enumerate(loader):
        data=m.b.to_device(batch)
        with torch.autocast('cuda'):out=model(data['a'],data['b'])
        for task,mask in [('new','dv'),('dem','dv'),('stable','sv'),('presence1','valid'),('presence2','valid')]:
            pred=out[task].float().sigmoid()>=.5;target=data[task]==1;valid=data[mask]>0
            if task.startswith('presence'):valid=valid&((data[task]==0)|(data[task]==1))
            for k,identity in enumerate(batch['id']):
                c=np.array([int((pred[k]&target[k]&valid[k]).sum()),int((pred[k]&~target[k]&valid[k]).sum()),
                    int((~pred[k]&target[k]&valid[k]).sum()),int((~pred[k]&~target[k]&valid[k]).sum())])
                for key in ('sn7/'+task,'aoi/'+identity.rsplit('_',6)[0]+'/'+task):counts[key]+=c
        event=(out['new'].float().sigmoid()>=.5)|(out['dem'].float().sigmoid()>=.5)
        stable=(data['stable']>0)&(data['sv']>0)
        counts['sn7/stable_event_false_alarm']+=np.array([0,int((event&stable).sum()),0,int((~event&stable).sum())])
        if temporal:
            for k,identity in enumerate(batch['id']):
                match=re.fullmatch(r'(.+)_(\d{4}_\d{2})_(\d{4}_\d{2})_(\d+)_(\d+)',identity)
                assert match
                aoi,t1,t2,y,x=match.groups();key=(aoi,y,x,int(batch['quadrant'][k]))
                sequences[key].append((t1,t2,(out['presence1'][k].float().sigmoid()>=.5).cpu().numpy(),
                    (out['presence2'][k].float().sigmoid()>=.5).cpu().numpy(),stable[k].cpu().numpy()))
        if (i+1)%64==0:m.status(work,'evaluating_presence_features',evaluation=label,batches=i+1,total_batches=len(loader))
    if temporal:
        flips,missing,groups=m.b.old.temporal_stability_counts(sequences)
        counts['sn7/temporal_presence_flicker']=flips;counts['sn7/temporal_stable_missing']=missing
    return dict(metrics={k:m.b.old.scores(v) for k,v in counts.items()},temporal_groups=groups if temporal else None)


def train(work,arm,samples,val,weights,steps):
    folder=work/arm;folder.mkdir();m.b.old.seed_all(m.SEED)
    model=PresenceFeatures(m.load_parent(),arm).cuda()
    original=m.tensor_digest(model.student);single_initial=m.tensor_digest(model.private_single)
    head_initial={k:v.detach().clone() for k,v in model.head.state_dict().items()}
    params=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4);scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    order=[];rng=random.Random(m.SEED)
    while len(order)<steps*2:
        part=list(range(len(samples)));rng.shuffle(part);order.extend(part)
    train_loader=torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0);history=[];retries=0
    for step in range(steps+1):
        if time.time()>=r.CUTOFF:raise TimeoutError('08:30 cutoff; last checkpoint retained')
        if step:
            model.train();data=m.b.to_device(torch.utils.data.default_collate([samples[n] for n in order[(step-1)*2:step*2]]))
            def forward(amp):
                with torch.autocast('cuda',enabled=amp):loss=objective(model(data['a'],data['b']),data,weights)
                return loss,{}
            result=m.a.r.finite_step(forward,opt,scaler,params);retries+=int(result['fp32_retry'])
            if step==1:
                assert all(v.grad is None for v in model.student.parameters())
                single_grad=sum(float(v.grad.abs().sum()) for v in model.private_single.parameters() if v.grad is not None)
                assert (single_grad>0)==(arm=='trainable_fpn')
                assert model.private_presence.weight.grad is not None
                head_delta=max(float((v-head_initial[k]).abs().max()) for k,v in model.head.state_dict().items());assert head_delta>0
                m.save(folder/'SMOKE.json',dict(real_update=True,head_max_change=head_delta,private_fpn_gradient_l1=single_grad,
                    original_gradients_absent=True,private_fpn_changed=m.tensor_digest(model.private_single)!=single_initial))
                del head_initial
            if step%25==0 or step==1:
                m.status(work,'training_presence_features',arm=arm,updates=step,target_updates=steps,loss=result['loss'],fp32_retries=retries)
                print('UPDATE',arm,step,result['loss'],flush=True)
            del data
        if step%250==0 or step==steps:
            opt.zero_grad(set_to_none=True)
            row=dict(updates=step,train=evaluate(model,train_loader,work,arm+'_train'),
                validation=evaluate(model,val,work,arm+'_validation',temporal=True),fp32_retries=retries)
            history.append(row);m.save(folder/'history.json',history)
            torch.save(dict(head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),
                arm=arm,updates=step,optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),
                class_weights=weights.cpu(),parent_sha256=m.a.PARENT_SHA),folder/'last.tmp')
            (folder/'last.tmp').replace(folder/'last.pth')
    assert m.tensor_digest(model.student)==original
    if arm=='frozen_fpn':assert m.tensor_digest(model.private_single)==single_initial
    m.save(folder/'RESULTS.json',dict(complete=True,updates=steps,original_student_unchanged=True,final=history[-1],production_qualified=False))
    del model,opt,scaler,params;m.e.recovery.release()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    work=m.ROOT/'work'/('temporal_presence_features_smoke_20261128_v1' if args.smoke else 'temporal_presence_features_20261128_v1')
    work.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        if time.time()>=r.CUTOFF-1800:raise RuntimeError('Insufficient time before cutoff')
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA and m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        if not args.smoke:assert json.loads((m.ROOT/'work/temporal_presence_features_smoke_20261128_v1/STATUS.json').read_text('utf8'))['stage']=='complete'
        records=json.loads(PREP.read_text('utf8'))
        for v in records:
            assert v['row']['dataset']=='sn7' and v['row']['split']=='train'
            assert m.b.digest(v['row']['cache'])==v['receipt']['cache_sha256']
        samples=r.x.FixedWindows([(v['row'],v['receipt']) for v in (records[:4] if args.smoke else records)])
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        vals=m.b.old.expand_validation([v for v in rows if v['dataset']=='sn7' and v['split']=='validation'])
        if args.smoke:vals=vals[:4]
        val=torch.utils.data.DataLoader(m.b.Pairs(vals),batch_size=2,num_workers=0)
        weights=torch.load(HEAD_SOURCE,map_location='cpu',weights_only=False)['class_weights'].cuda();steps=2 if args.smoke else 1000
        m.save(work/'PROTOCOL.json',dict(arms=['frozen_fpn','trainable_fpn'],updates_per_arm=steps,train_windows=len(samples),
            validation_windows=len(vals),seed=m.SEED,base_batch=2,paired_views=4,lr=1e-4,optimizer='fresh AdamW for both arms; not continuation',
            head_source_sha256=m.b.digest(HEAD_SOURCE),parent_sha256=m.a.PARENT_SHA,windows_sha256=m.b.digest(PREP),
            variable='private single-date FPN requires_grad only; both arms train private presence head and warm four-state head',
            loss='unchanged joint state loss +0.5 mean(single-date BCE(pos_weight2)+Dice)',
            presence_mask='original valid and presence GT in{0,1}; unknown excluded',
            temporal_evaluation='original linked stable GT chains; no claim from stable-head F1 alone',
            test_images_read=0,evaluation_images_read=0,promotion_allowed=False,cutoff_unix=r.CUTOFF))
        names=json.loads((m.ROOT/'work/temporal_reversal_1024_20261128_v1/SOURCE_RECEIPT.json').read_text('utf8'))
        paths={m.ROOT/name for name in names}|{Path(__file__)};receipt={}
        for path in paths:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dst);receipt[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',receipt)
        parent=m.load_parent();m.save(work/'PARENT.json',evaluate(parent,val,work,'parent',temporal=True))
        del parent;m.e.recovery.release()
        for arm in ('frozen_fpn','trainable_fpn'):train(work,arm,samples,val,weights,steps)
        m.status(work,'complete',updates_per_arm=steps,production_qualified=False)
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
