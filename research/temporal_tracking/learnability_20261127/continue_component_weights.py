"""Matched continuation with bounded TRAIN component-size event CE weights only."""
from pathlib import Path
import argparse,importlib.util,json,random,shutil,time,traceback
import torch

spec=importlib.util.spec_from_file_location('paired',Path(__file__).with_name('train_brightness.py'))
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
r,m=p.t.r,p.m
t=p.t
SOURCE=m.ROOT/'work/temporal_brightness_20261128_v1'
CHECKPOINT=SOURCE/'trainable_fpn/last.pth'
TARGET=5000

spec=importlib.util.spec_from_file_location("regional",Path(__file__).with_name("component_event_weights.py"))
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)


def order_for(steps,size):
    rng=random.Random(m.SEED);order=[]
    while len(order)<steps*2:
        part=list(range(size));rng.shuffle(part);order.extend(part)
    return order[:steps*2]


def restore():
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    assert ck['updates']==1000 and ck['arm']=='trainable_fpn' and ck['parent_sha256']==m.a.PARENT_SHA
    model=t.PresenceFeatures(m.load_parent(),'trainable_fpn').cuda();model.head.load_state_dict(ck['head'])
    model.private_single.load_state_dict(ck['single']);model.private_presence.load_state_dict(ck['presence'])
    for module,key in [(model.private_single,'single'),(model.private_presence,'presence')]:
        for name,value in module.state_dict().items():torch.testing.assert_close(value.cpu(),ck[key][name],rtol=0,atol=0)
    for name,value in model.head.state_dict().items():torch.testing.assert_close(value.cpu(),ck['head'][name],rtol=0,atol=0)
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1e-4,weight_decay=1e-4);opt.load_state_dict(ck['optimizer'])
    scaler=torch.cuda.amp.GradScaler(init_scale=512.);scaler.load_state_dict(ck['scaler'])
    assert all(float(state['step'])==1000 for state in opt.state.values())
    assert all(group['lr']==1e-4 for group in opt.param_groups)
    m.e.recovery.restore_rng(ck['rng'])
    return model,opt,scaler,ck['class_weights'].cuda()


def update(model,opt,scaler,weights,samples,order,step):
    if time.time()>=r.CUTOFF:raise TimeoutError('Configured training deadline reached')
    model.train();data=m.b.to_device(torch.utils.data.default_collate([samples[n] for n in order[(step-1)*2:step*2]]))
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):loss=p.objective(model(data['a'],data['b']),data,weights)
        return loss,{}
    return m.a.r.finite_step(forward,opt,scaler,[v for v in model.parameters() if v.requires_grad])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--deadline-unix',type=float,required=True)
    parser.add_argument('--run-version',default='v1')
    args=parser.parse_args()
    if not args.run_version.isalnum():raise ValueError('run-version must be alphanumeric')
    r.CUTOFF=args.deadline_unix
    work=m.ROOT/'work'/('temporal_component_weight_'+('smoke_' if args.smoke else '')+'20261128_'+args.run_version)
    work.mkdir(exist_ok=False)
    try:
        if time.time()>=r.CUTOFF-1800:raise RuntimeError('Insufficient time before cutoff')
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        assert m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        original_sha=m.b.digest(CHECKPOINT)
        records=json.loads(t.PREP.read_text('utf8'))
        for v in records:
            assert v['row']['split']=='train' and v['row']['dataset']=='sn7'
            assert m.b.digest(v['row']['cache'])==v['receipt']['cache_sha256']
        samples=r.x.FixedWindows([(v['row'],v['receipt']) for v in records])
        m.save(work/'LOSS_CHECK.json',g.check())
        factors,weight_receipt=g.build(records,samples,t.r.j.targets)
        m.save(work/'COMPONENT_WEIGHTS.json',dict(factors=factors,**weight_receipt))
        p.objective=g.wrap(p.objective,t.p.paired_data,t.r.j.targets,factors)
        samples=r.x.FixedWindows([(v['row'],v['receipt']) for v in records]);order=order_for(TARGET,len(samples))
        assert order[:2000]==order_for(1000,len(samples))
        calls=p.install_augmentation();calls[0]=1000
        receipt=json.loads((SOURCE/'SOURCE_RECEIPT.json').read_text('utf8'))
        for name,digest in receipt.items():assert m.b.digest(m.ROOT/name)==digest, 'Source drift: '+name
        m.save(work/'PROTOCOL.json',dict(source_checkpoint=str(CHECKPOINT),source_sha256=original_sha,
            resume_updates=1000,target_updates=TARGET,source_prefix_order_reproduced=True,next_indices=order[2000:2002],
            intervention='component-size CE positive event factors0.5..2 with TRAIN paired aggregate mass conserved; all other protocol unchanged',same_optimizer_lr=1e-4,restore=['private FPN','presence head','brightness batch counter','head','AdamW moments and steps','AMP scaler','RNG','deterministic data order'],
            validation_interval=250,train_windows=1024,original_parent_frozen=True,production_qualified=False,
            test_images_read=0,evaluation_images_read=0,cutoff_unix=r.CUTOFF))
        if args.smoke:
            states=[];details=[]
            for repeat in range(2):
                calls[0]=1000
                model,opt,scaler,weights=restore();before={k:v.detach().clone() for k,v in model.head.state_dict().items()}
                frozen=m.tensor_digest(model.student);result=update(model,opt,scaler,weights,samples,order,1001)
                assert m.tensor_digest(model.student)==frozen
                assert all(value.grad is None for value in model.student.parameters())
                delta=max(float((v-before[k]).abs().max()) for k,v in model.head.state_dict().items());assert delta>0
                states.append({k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('student.')})
                details.append(dict(repeat=repeat,loss=result['loss'],max_parameter_change=delta,fp32_retry=result['fp32_retry']))
                del model,opt,scaler,weights,before;m.e.recovery.release()
            max_difference=max(float((states[0][k]-states[1][k]).abs().max()) for k in states[0])
            assert max_difference<=1e-6
            m.save(work/'RESUME_CHECK.json',dict(passed=True,repeat_next_update_max_difference=max_difference,details=details,
                source_unchanged=m.b.digest(CHECKPOINT)==original_sha))
            m.status(work,'complete',smoke=True);return
        check=m.ROOT/'work'/('temporal_component_weight_smoke_20261128_'+args.run_version)/'RESUME_CHECK.json'
        assert json.loads(check.read_text('utf8'))['passed']
        paths={m.ROOT/name for name in receipt}|{Path(__file__),Path(g.__file__)};hashes={}
        for path in paths:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        model,opt,scaler,weights=restore();frozen=m.tensor_digest(model.student)
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        valrows=m.b.old.expand_validation([v for v in rows if v['split']=='validation' and v['dataset']=='sn7'])
        val=torch.utils.data.DataLoader(m.b.Pairs(valrows),batch_size=2,num_workers=0)
        train_loader=torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0)
        initial=t.evaluate(model,val,work,'resume1000_validation',temporal=True)
        old=json.loads((SOURCE/'trainable_fpn/RESULTS.json').read_text('utf8'))['final']['validation']
        assert initial['metrics']==old['metrics'],'Restored validation counts mismatch'
        m.save(work/'INITIAL_REPLAY.json',dict(matches_source=True,validation=initial))
        # DataLoader evaluation allocates a seed even with no workers. Restore
        # the source RNG again so the first continuation update starts exactly.
        saved_rng=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)['rng']
        m.e.recovery.restore_rng(saved_rng);del saved_rng
        history=[];retries=0
        for step in range(1001,TARGET+1):
            result=update(model,opt,scaler,weights,samples,order,step);retries+=int(result['fp32_retry'])
            if step%25==0 or step==1001:
                m.status(work,'training_component_weight_continuation',updates=step,target_updates=TARGET,loss=result['loss'],fp32_retries=retries)
                print('UPDATE',step,result['loss'],flush=True)
            if step%250==0 or step==TARGET:
                opt.zero_grad(set_to_none=True)
                row=dict(updates=step,train=t.evaluate(model,train_loader,work,'train'),validation=t.evaluate(model,val,work,'validation',temporal=True),fp32_retries=retries)
                history.append(row);m.save(work/'history.json',history)
                torch.save(dict(head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),augmentation_batches=calls[0],component_event_factors=factors,arm='trainable_fpn',updates=step,parent_sha256=m.a.PARENT_SHA,
                    optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),class_weights=weights.cpu()),work/'last.tmp')
                (work/'last.tmp').replace(work/'last.pth')
                shutil.copy2(work/'last.pth',work/f'step_{step}.pth')
        assert m.tensor_digest(model.student)==frozen and m.b.digest(CHECKPOINT)==original_sha
        assert calls[0]==TARGET
        m.save(work/'RESULTS.json',dict(complete=True,updates=TARGET,additional_updates=4000,original_student_unchanged=True,
            source_checkpoint_unchanged=True,final=history[-1],production_qualified=False))
        m.status(work,'complete',updates=TARGET,production_qualified=False)
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
