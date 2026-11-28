"""Matched private ResNet layer4 probe; original encoder/decoder remain frozen."""
import argparse,copy,json,random,shutil,time,traceback
from pathlib import Path
import torch
from torch.nn import functional as F
import train_brightness as p

t,m=p.t,p.m
SOURCE=m.ROOT/'work/temporal_brightness_20261128_v1/trainable_fpn/last.pth'


class PrivateEncoder(t.PresenceFeatures):
    def __init__(self,trainable):
        super().__init__(m.load_parent(),'trainable_fpn')
        self.private_layer4=copy.deepcopy(self.student.base.layer4)
        for param in self.private_layer4.parameters():param.requires_grad=trainable
        ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
        for module,key in [(self.head,'head'),(self.private_single,'single'),(self.private_presence,'presence')]:module.load_state_dict(ck[key])
        self.weights=ck['class_weights'].cuda()

    def forward(self,first,second):
        paired=self.training and torch.is_grad_enabled()
        if paired:first,second=torch.cat([first,second]),torch.cat([second,first])
        with torch.no_grad():
            mean=first.new_tensor([.485,.456,.406])[None,:,None,None];std=first.new_tensor([.229,.224,.225])[None,:,None,None]
            base=self.student.base;f1=base._encode((first-mean)/std);f2=base._encode((second-mean)/std)
            fused=base._fuse(f1,f2);x=base.bottleneck(fused[4])
            for name,level in [('dec4',3),('dec3',2),('dec2',1),('dec1',0)]:x=getattr(base,name)(x,fused[level])
            x=F.interpolate(base.full(x),size=first.shape[-2:],mode='bilinear',align_corners=False)
        # Freeze BN running statistics in both arms, but allow affine/conv gradients.
        self.private_layer4.eval();self.private_single.eval()
        f1=list(f1);f2=list(f2)
        f1[4]=self.private_layer4(f1[3]);f2[4]=self.private_layer4(f2[3])
        u=self.private_single(f1,first.shape[-2:]);v=self.private_single(f2,second.shape[-2:])
        out=t.r.j.outputs(self.head(torch.cat([x,u,v,(u-v).abs()],dim=1)))
        out.update(presence1=self.private_presence(u)[:,0].float(),presence2=self.private_presence(v)[:,0].float(),paired=paired)
        return out


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--deadline-unix',type=float,required=True);args=parser.parse_args()
    work=m.ROOT/'work'/('temporal_private_encoder_smoke_20261128_v1' if args.smoke else 'temporal_private_encoder_probe_20261128_v1')
    work.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        assert time.time()<args.deadline_unix-600
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        source_sha=m.b.digest(SOURCE);records=json.loads(t.PREP.read_text('utf8'));selected=[]
        for aoi in sorted({v['receipt']['aoi'] for v in records}):
            group=[v for v in records if v['receipt']['aoi']==aoi]
            first=max(group,key=lambda v:v['receipt']['valid_event_pixels']['new'])
            second=max([v for v in group if v is not first],key=lambda v:v['receipt']['valid_event_pixels']['dem'])
            selected.extend([first,second])
        assert len(selected)==64
        for v in selected:
            assert v['row']['split']=='train' and m.b.digest(v['row']['cache'])==v['receipt']['cache_sha256']
        samples=t.r.x.FixedWindows([(v['row'],v['receipt']) for v in selected])
        steps=2 if args.smoke else 500
        m.save(work/'PROTOCOL.json',dict(steps_per_arm=steps,train_windows=64,selection='per TRAIN AOI largest valid new and distinct largest valid dem; not manually certified',source_sha256=source_sha,
            variable='private single-date layer4 requires_grad only',optimizer='fresh AdamW both arms lr1e-4 wd1e-4',augmentation='none both arms',loss='original brightness-stage objective without augmentation or consistency/reweighting',bn_running_statistics='frozen both arms',test_images_read=0,production_qualified=False,deadline=args.deadline_unix))
        m.save(work/'WINDOWS.json',selected)
        receipt=json.loads((SOURCE.parents[1]/'SOURCE_RECEIPT.json').read_text('utf8'))
        for name,digest in receipt.items():assert m.b.digest(m.ROOT/name)==digest
        paths={m.ROOT/name for name in receipt}|{Path(__file__),m.ROOT/'src/urban_monitor/change/models/siamese_unet.py'}
        hashes={}
        for path in paths:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        if not args.smoke:assert json.loads((m.ROOT/'work/temporal_private_encoder_smoke_20261128_v1/RESULTS.json').read_text('utf8'))['passed']
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));valrows=m.b.old.expand_validation([v for v in rows if v['dataset']=='sn7' and v['split']=='validation'])
        val=torch.utils.data.DataLoader(m.b.Pairs(valrows),batch_size=2,num_workers=0);train=torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0)
        initial_outputs=None;initial_metrics=None;proofs=[]
        for arm,trainable in [('frozen',False),('trainable',True)]:
            folder=work/arm;folder.mkdir();torch.manual_seed(m.SEED);torch.cuda.manual_seed_all(m.SEED)
            model=PrivateEncoder(trainable).cuda();frozen=m.tensor_digest(model.student);layer_before=m.tensor_digest(model.private_layer4)
            buffers={k:v.clone() for k,v in model.private_layer4.named_buffers()}
            model.eval()
            with torch.no_grad():
                data=m.b.to_device(torch.utils.data.default_collate([samples[0],samples[1]]))
                with torch.autocast('cuda'):out=model(data['a'],data['b'])
                now={k:v.cpu() for k,v in out.items() if torch.is_tensor(v)}
                if initial_outputs is None:initial_outputs=now
                else:
                    for k in now:torch.testing.assert_close(now[k],initial_outputs[k],rtol=0,atol=0)
            params=[v for v in model.parameters() if v.requires_grad]
            opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4);scaler=torch.cuda.amp.GradScaler(init_scale=512.)
            order=[];rng=random.Random(m.SEED)
            while len(order)<steps*2:
                part=list(range(len(samples)));rng.shuffle(part);order.extend(part)
            history=[];retries=0
            for step in range(steps+1):
                if time.time()>args.deadline_unix:raise TimeoutError('Probe deadline')
                if step:
                    model.train();data=m.b.to_device(torch.utils.data.default_collate([samples[n] for n in order[(step-1)*2:step*2]]))
                    def forward(amp):
                        with torch.autocast('cuda',enabled=amp):loss=p.objective(model(data['a'],data['b']),data,model.weights)
                        return loss,{}
                    result=m.a.r.finite_step(forward,opt,scaler,params);retries+=int(result['fp32_retry'])
                    if step==1:
                        grad=sum(float(v.grad.abs().sum()) for v in model.private_layer4.parameters() if v.grad is not None)
                        assert (grad>0)==trainable
                        assert all(v.grad is None for v in model.student.parameters())
                        proofs.append(dict(arm=arm,layer4_gradient_l1=grad,trainable_parameters=sum(v.numel() for v in params)))
                    if step%25==0 or step==1:m.status(work,'training',arm=arm,updates=step,target_updates=steps);print('UPDATE',arm,step,result['loss'],flush=True)
                if not args.smoke and (step%100==0 or step==steps):
                    row=dict(step=step,train=t.evaluate(model,train,work,'train'),validation=t.evaluate(model,val,work,'validation',temporal=True));history.append(row);m.save(folder/'history.json',history)
                    if step==0:
                        if initial_metrics is None:initial_metrics=row
                        else:assert row==initial_metrics
                    torch.save(dict(head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),layer4=model.private_layer4.state_dict(),updates=step,arm=arm,class_weights=model.weights.cpu(),source_sha256=source_sha,optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),parent_sha256=m.a.PARENT_SHA),folder/'last.tmp')
                    (folder/'last.tmp').replace(folder/'last.pth')
            assert m.tensor_digest(model.student)==frozen
            assert (m.tensor_digest(model.private_layer4)!=layer_before)==trainable
            assert all(torch.equal(v,buffers[k]) for k,v in model.private_layer4.named_buffers())
            m.save(folder/'RESULTS.json',dict(complete=True,fp32_retries=retries,final=history[-1] if history else None,original_parent_unchanged=True,bn_buffers_unchanged=True))
            del model,opt,scaler,params,data,out;m.e.recovery.release()
        assert m.b.digest(SOURCE)==source_sha
        m.save(work/'RESULTS.json',dict(passed=True,initial_outputs_identical=True,proofs=proofs,source_unchanged=True,production_qualified=False));m.status(work,'complete')
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
