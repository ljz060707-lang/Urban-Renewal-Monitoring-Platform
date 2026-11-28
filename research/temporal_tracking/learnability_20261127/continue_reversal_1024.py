"""Expanded TRAIN pool continuation with unchanged paired loss and lower LR."""
from pathlib import Path
import argparse,importlib.util,json,random,shutil,time,traceback
import torch

spec=importlib.util.spec_from_file_location('paired',Path(__file__).with_name('train_reversal.py'))
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
r,m=p.r,p.m
SOURCE=m.ROOT/'work/temporal_reversal_20261128_v1'
CHECKPOINT=SOURCE/'reverse_pairs/last.pth'
TARGET=2500
r.PREP=m.ROOT/'work/temporal_sn7_1024_preparation_20261128_v1/WINDOWS.json'


def order_for(steps,size):
    rng=random.Random(m.SEED);order=[]
    while len(order)<steps*2:
        part=list(range(size));rng.shuffle(part);order.extend(part)
    return order[:steps*2]


def restore():
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    assert ck['updates']==500 and ck['arm']=='reverse_pairs' and ck['parent_sha256']==m.a.PARENT_SHA
    model=p.PairedModel(m.load_parent(),'reverse_pairs').cuda();model.head.load_state_dict(ck['head'])
    for name,value in model.head.state_dict().items():torch.testing.assert_close(value.cpu(),ck['head'][name],rtol=0,atol=0)
    opt=torch.optim.AdamW(model.head.parameters(),lr=3e-4,weight_decay=1e-4);opt.load_state_dict(ck['optimizer'])
    scaler=torch.cuda.amp.GradScaler(init_scale=512.);scaler.load_state_dict(ck['scaler'])
    assert all(float(state['step'])==500 for state in opt.state.values())
    assert all(group['lr']==3e-4 for group in opt.param_groups)
    for group in opt.param_groups:group['lr']=1e-4
    m.e.recovery.restore_rng(ck['rng'])
    return model,opt,scaler,ck['class_weights'].cuda()


def update(model,opt,scaler,weights,samples,order,step):
    if time.time()>=r.CUTOFF:raise TimeoutError('08:30 cutoff')
    model.train();data=m.b.to_device(torch.utils.data.default_collate([samples[n] for n in order[(step-1)*2:step*2]]))
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):loss=p.paired_objective(model(data['a'],data['b']),data,weights)
        return loss,{}
    return m.a.r.finite_step(forward,opt,scaler,list(model.head.parameters()))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    work=m.ROOT/'work'/('temporal_reversal_1024_smoke_20261128_v1' if args.smoke else 'temporal_reversal_1024_20261128_v1')
    work.mkdir(exist_ok=False)
    try:
        if time.time()>=r.CUTOFF-1800:raise RuntimeError('Insufficient time before cutoff')
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        assert m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        original_sha=m.b.digest(CHECKPOINT)
        records=json.loads(r.PREP.read_text('utf8'))
        for v in records:
            assert v['row']['split']=='train' and v['row']['dataset']=='sn7'
            assert m.b.digest(v['row']['cache'])==v['receipt']['cache_sha256']
        assert len(records)==1024
        samples=r.x.FixedWindows([(v['row'],v['receipt']) for v in records])
        order=[-1]*1000+order_for(TARGET-500,len(samples))
        receipt=json.loads((SOURCE/'SOURCE_RECEIPT.json').read_text('utf8'))
        for name,digest in receipt.items():assert m.b.digest(m.ROOT/name)==digest, 'Source drift: '+name
        m.save(work/'PROTOCOL.json',dict(source_checkpoint=str(CHECKPOINT),source_sha256=original_sha,
            resume_updates=500,target_updates=TARGET,source_prefix_order_reproduced=False,new_pool_order_starts_at501=True,next_indices=order[1000:1002],training_windows_sha256=m.b.digest(r.PREP),
            source_optimizer_lr=3e-4,continuation_lr=1e-4,intervention="relative to low-LR control, expand TRAIN pool256 to1024; original500 state and loss weights retained, new deterministic sample sequence starts501",restore=['head','AdamW moments and steps','AMP scaler','RNG','deterministic data order'],
            validation_interval=250,train_windows=1024,original_parent_frozen=True,production_qualified=False,
            test_images_read=0,evaluation_images_read=0,cutoff_unix=r.CUTOFF))
        if args.smoke:
            states=[];details=[]
            for repeat in range(2):
                model,opt,scaler,weights=restore();before={k:v.detach().clone() for k,v in model.head.state_dict().items()}
                frozen=m.tensor_digest(model.student);result=update(model,opt,scaler,weights,samples,order,501)
                assert m.tensor_digest(model.student)==frozen
                assert all(value.grad is None for value in model.student.parameters())
                delta=max(float((v-before[k]).abs().max()) for k,v in model.head.state_dict().items());assert delta>0
                states.append({k:v.detach().cpu().clone() for k,v in model.head.state_dict().items()})
                details.append(dict(repeat=repeat,loss=result['loss'],max_parameter_change=delta,fp32_retry=result['fp32_retry']))
                del model,opt,scaler,weights,before;m.e.recovery.release()
            max_difference=max(float((states[0][k]-states[1][k]).abs().max()) for k in states[0])
            assert max_difference<=1e-6
            m.save(work/'RESUME_CHECK.json',dict(passed=True,repeat_next_update_max_difference=max_difference,details=details,
                source_unchanged=m.b.digest(CHECKPOINT)==original_sha))
            m.status(work,'complete',smoke=True);return
        check=m.ROOT/'work/temporal_reversal_1024_smoke_20261128_v1/RESUME_CHECK.json'
        assert json.loads(check.read_text('utf8'))['passed']
        paths={m.ROOT/name for name in receipt}|{Path(__file__),Path(__file__).with_name('prepare_sn7_1024.py')};hashes={}
        for path in paths:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        model,opt,scaler,weights=restore();frozen=m.tensor_digest(model.student)
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        valrows=m.b.old.expand_validation([v for v in rows if v['split']=='validation' and v['dataset']=='sn7'])
        val=torch.utils.data.DataLoader(m.b.Pairs(valrows),batch_size=2,num_workers=0)
        train_loader=torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0)
        initial=r.evaluate(model,val,work,'resume500_validation')
        old=json.loads((SOURCE/'reverse_pairs/RESULTS.json').read_text('utf8'))['final']['validation']
        assert initial['metrics']==old['metrics'],'Restored validation counts mismatch'
        m.save(work/'INITIAL_REPLAY.json',dict(matches_source=True,validation=initial))
        # DataLoader evaluation allocates a seed even with no workers. Restore
        # the source RNG again so the first continuation update starts exactly.
        saved_rng=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)['rng']
        m.e.recovery.restore_rng(saved_rng);del saved_rng
        history=[];retries=0
        for step in range(501,TARGET+1):
            result=update(model,opt,scaler,weights,samples,order,step);retries+=int(result['fp32_retry'])
            if step%25==0 or step==501:
                m.status(work,'training_reversal_continuation',updates=step,target_updates=TARGET,loss=result['loss'],fp32_retries=retries)
                print('UPDATE',step,result['loss'],flush=True)
            if step%250==0 or step==TARGET:
                opt.zero_grad(set_to_none=True)
                row=dict(updates=step,train=r.evaluate(model,train_loader,work,'train'),validation=r.evaluate(model,val,work,'validation'),fp32_retries=retries)
                history.append(row);m.save(work/'history.json',history)
                torch.save(dict(head=model.head.state_dict(),arm='reverse_pairs',updates=step,parent_sha256=m.a.PARENT_SHA,
                    optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),class_weights=weights.cpu()),work/'last.tmp')
                (work/'last.tmp').replace(work/'last.pth')
                shutil.copy2(work/'last.pth',work/f'step_{step}.pth')
        assert m.tensor_digest(model.student)==frozen and m.b.digest(CHECKPOINT)==original_sha
        m.save(work/'RESULTS.json',dict(complete=True,updates=TARGET,additional_updates=2000,original_student_unchanged=True,
            source_checkpoint_unchanged=True,final=history[-1],production_qualified=False))
        m.status(work,'complete',updates=TARGET,production_qualified=False)
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
