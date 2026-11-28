"""Matched500-to2000 continuation with exact optimizer/RNG/order restoration."""
import argparse,json,os,random,shutil,time,traceback
from pathlib import Path
import torch
import probe_private_encoder_full as e
import deterministic_fpn as det

t,m=e.t,e.m
SOURCE=m.ROOT/'work/temporal_private_encoder_full_probe_20261128_v1'
TARGET=2000


def order_for(steps,n):
    rng=random.Random(m.SEED);order=[]
    while len(order)<steps*2:
        part=list(range(n));rng.shuffle(part);order.extend(part)
    return order[:steps*2]


def restore(arm):
    ck=torch.load(SOURCE/arm/'last.pth',map_location='cpu',weights_only=False)
    assert ck['updates']==500 and ck['arm']==arm and ck['parent_sha256']==m.a.PARENT_SHA
    model=e.PrivateEncoder(arm=='trainable').cuda()
    det.install(model.private_single)
    for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:
        module.load_state_dict(ck[key])
        for name,v in module.state_dict().items():torch.testing.assert_close(v.cpu(),ck[key][name],rtol=0,atol=0)
    model.weights=ck['class_weights'].cuda()
    opt=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=1e-4,weight_decay=1e-4);opt.load_state_dict(ck['optimizer'])
    assert all(float(s['step'])==500 for s in opt.state.values())
    assert all(g['lr']==1e-4 for g in opt.param_groups)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.);scaler.load_state_dict(ck['scaler'])
    m.e.recovery.restore_rng(ck['rng'])
    return model,opt,scaler


def update(model,opt,scaler,samples,order,step,deadline):
    if time.time()>deadline:raise TimeoutError('Continuation deadline reached')
    model.train();data=m.b.to_device(torch.utils.data.default_collate([samples[n] for n in order[(step-1)*2:step*2]]))
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):loss=e.p.objective(model(data['a'],data['b']),data,model.weights)
        return loss,{}
    return m.a.r.finite_step(forward,opt,scaler,[v for v in model.parameters() if v.requires_grad])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--deadline-unix',type=float,required=True);parser.add_argument('--run-version',default='v2');args=parser.parse_args()
    assert args.run_version.isalnum()
    work=m.ROOT/'work'/('temporal_private_encoder_continue_'+('smoke_' if args.smoke else '')+'20261128_'+args.run_version)
    work.mkdir(exist_ok=False)
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        m.save(work/'INTERPOLATION_CHECK.json',det.check())
        assert time.time()<args.deadline_unix-600 and m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        assert json.loads((SOURCE/'MATCHED_AUDIT.json').read_text('utf8'))['passed']
        records=json.loads((SOURCE/'WINDOWS.json').read_text('utf8'));assert records==json.loads(t.PREP.read_text('utf8'))
        for v in records:assert v['row']['split']=='train' and m.b.digest(v['row']['cache'])==v['receipt']['cache_sha256']
        samples=t.r.x.FixedWindows([(v['row'],v['receipt']) for v in records]);order=order_for(TARGET,len(samples));assert order[:1000]==order_for(500,len(samples))
        sources={arm:m.b.digest(SOURCE/arm/'last.pth') for arm in ('frozen','trainable')}
        receipt=json.loads((SOURCE/'SOURCE_RECEIPT.json').read_text('utf8'))
        for name,digest in receipt.items():assert m.b.digest(m.ROOT/name)==digest
        paths={m.ROOT/name for name in receipt}|{Path(__file__),Path(det.__file__)};hashes={}
        for path in paths:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        m.save(work/'PROTOCOL.json',dict(source_checkpoint_sha256=sources,start_step=500,target_step=TARGET,arms=['frozen','trainable'],train_windows=len(samples),paired_batch=4,
            unchanged='loss,lr,weight_decay,no augmentation,BN statistics,frozen original student',deterministic_algorithms=True,cublas_workspace_config=':4096:8',
            numerical_change='Both arms: private FPN native bilinear forward with deterministic FP32 matrix-transpose backward; matmul TF32 disabled. Not a bitwise continuation of old nondeterministic backward.',
            restore=['parameters','optimizer','AMP','RNG','sample order'],source_prefix_order_reproduced=True,next_indices=order[1000:1002],validation_interval=250,deadline=args.deadline_unix,production_qualified=False))
        if args.smoke:
            proofs=[]
            for arm in ('frozen','trainable'):
                states=[];details=[]
                for repeat in range(2):
                    model,opt,scaler=restore(arm);original=m.tensor_digest(model.student);before={k:v.clone() for k,v in model.head.state_dict().items()}
                    bn={k:v.clone() for k,v in model.private_layer4.named_buffers()}
                    result=update(model,opt,scaler,samples,order,501,args.deadline_unix)
                    assert m.tensor_digest(model.student)==original and all(v.grad is None for v in model.student.parameters())
                    assert all(torch.equal(v,bn[k]) for k,v in model.private_layer4.named_buffers())
                    delta=max(float((v-before[k]).abs().max()) for k,v in model.head.state_dict().items());assert delta>0
                    grad=sum(float(v.grad.abs().sum()) for v in model.private_layer4.parameters() if v.grad is not None);assert (grad>0)==(arm=='trainable')
                    states.append({k:v.cpu().clone() for k,v in model.state_dict().items() if not k.startswith('student.')})
                    details.append(dict(repeat=repeat,loss=result['loss'],head_change=delta,layer4_gradient_l1=grad,fp32_retry=result['fp32_retry']))
                    del model,opt,scaler,before,bn;m.e.recovery.release()
                differences={k:float((states[0][k]-states[1][k]).abs().max()) for k in states[0]}
                difference=max(differences.values())
                m.save(work/(arm+'_REPEAT_CHECK.json'),dict(max_difference=difference,largest_differences=sorted(differences.items(),key=lambda x:x[1],reverse=True)[:10],details=details))
                assert difference<=1e-6
                proofs.append(dict(arm=arm,max_difference=difference,details=details));del states
            assert all(m.b.digest(SOURCE/a/'last.pth')==s for a,s in sources.items())
            m.save(work/'RESUME_CHECK.json',dict(passed=True,proofs=proofs,source_unchanged=True));m.status(work,'complete');return
        assert json.loads((m.ROOT/'work'/('temporal_private_encoder_continue_smoke_20261128_'+args.run_version)/'RESUME_CHECK.json').read_text('utf8'))['passed']
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));valrows=m.b.old.expand_validation([v for v in rows if v['dataset']=='sn7' and v['split']=='validation'])
        train=torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0);val=torch.utils.data.DataLoader(m.b.Pairs(valrows),batch_size=2,num_workers=0)
        for arm in ('frozen','trainable'):
            folder=work/arm;folder.mkdir();model,opt,scaler=restore(arm);original=m.tensor_digest(model.student);layer4=m.tensor_digest(model.private_layer4)
            bn={k:v.clone() for k,v in model.private_layer4.named_buffers()}
            row=dict(step=500,train=t.evaluate(model,train,work,arm+'_initial_train'),validation=t.evaluate(model,val,work,arm+'_initial_validation',temporal=True))
            expected=json.loads((SOURCE/arm/'RESULTS.json').read_text('utf8'))['final'];assert row==expected
            m.save(folder/'INITIAL_REPLAY.json',dict(matches_source=True));history=[row];m.save(folder/'history.json',history)
            ck=torch.load(SOURCE/arm/'last.pth',map_location='cpu',weights_only=False);m.e.recovery.restore_rng(ck['rng']);del ck
            retries=0
            for step in range(501,TARGET+1):
                result=update(model,opt,scaler,samples,order,step,args.deadline_unix);retries+=int(result['fp32_retry'])
                if step%25==0 or step==501:m.status(work,'training',arm=arm,updates=step,target_updates=TARGET,fp32_retries=retries);print('UPDATE',arm,step,result['loss'],flush=True)
                if step%250==0:
                    opt.zero_grad(set_to_none=True)
                    row=dict(step=step,train=t.evaluate(model,train,work,arm+'_train'),validation=t.evaluate(model,val,work,arm+'_validation',temporal=True));history.append(row);m.save(folder/'history.json',history)
                    torch.save(dict(head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),layer4=model.private_layer4.state_dict(),updates=step,arm=arm,class_weights=model.weights.cpu(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),parent_sha256=m.a.PARENT_SHA),folder/'last.tmp')
                    (folder/'last.tmp').replace(folder/'last.pth');shutil.copy2(folder/'last.pth',folder/f'step_{step}.pth')
            assert m.tensor_digest(model.student)==original
            if arm=='frozen':assert m.tensor_digest(model.private_layer4)==layer4
            assert all(torch.equal(v,bn[k]) for k,v in model.private_layer4.named_buffers())
            m.save(folder/'RESULTS.json',dict(complete=True,final=history[-1],fp32_retries=retries,original_parent_unchanged=True,bn_buffers_unchanged=True))
            del model,opt,scaler,bn;m.e.recovery.release()
        assert all(m.b.digest(SOURCE/a/'last.pth')==s for a,s in sources.items())
        m.save(work/'RESULTS.json',dict(complete=True,updates_per_arm=TARGET,source_unchanged=True,production_qualified=False));m.status(work,'complete')
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
