"""Matched synchronous translation with identical supervised central pixels."""
import argparse
import json
import os
import shutil
import time
import traceback
from pathlib import Path
import torch
from torch.nn import functional as F
import train_bandon_without_joint as prior

base,e,t,m=prior.base,prior.e,prior.t,prior.m
SOURCE=m.ROOT/'work/temporal_bandon_without_joint_20261128_v1'
START,END=3500,4000
OFFSETS=[(0,1),(1,0),(1,1),(-1,0),(0,-1),(4,4),(-4,-4)]


def restore():
    model,opt,scaler=base.restore()
    ck=torch.load(SOURCE/'last.pth',map_location='cpu',weights_only=False)
    assert ck['updates']==START and ck['parent_sha256']==m.a.PARENT_SHA
    for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
    model.weights=ck['class_weights'].cuda();opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler'])
    assert all(float(v['step'])==START for v in opt.state.values())
    m.e.recovery.restore_rng(ck['rng']);return model,opt,scaler


def shifted_inputs(data,offset):
    dy,dx=offset
    inputs={k:F.pad(data[k],(4,4,4,4),mode='reflect')[...,4+dy:260+dy,4+dx:260+dx] for k in ['a','b']}
    for k in inputs:
        assert torch.equal(inputs[k][...,16-dy:240-dy,16-dx:240-dx],data[k][...,16:240,16:240])
    core={k:(v[...,16:240,16:240] if torch.is_tensor(v) and v.ndim>=3 else v) for k,v in data.items()}
    return inputs,core


def update(model,opt,scaler,datasets,orders,step,arm,forced_offset=None):
    index=2*(step-START-1)
    def batch(name):return m.b.to_device(torch.utils.data.default_collate([datasets[name][i] for i in orders[name][index:index+2]]))
    sn7,second,bandon=batch('sn7'),batch('second'),batch('bandon')
    offset=forced_offset if forced_offset is not None else ((0,0) if arm=='core_control' else OFFSETS[(step-START-1)%len(OFFSETS)])
    inputs,core=shifted_inputs(sn7,offset);dy,dx=offset
    model.train()
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):
            a=e.p.objective(model(sn7['a'],sn7['b']),sn7,model.weights)
            out=model(second['a'],second['b'])
            b=prior.partial.objective(dict(out,paired=False),t.p.paired_data(second,True))
            c=prior.bandon_objective(model(bandon['a'],bandon['b']),bandon,model.weights)
            extra=model(inputs['a'],inputs['b'])
            extra={k:(v[...,16-dy:240-dy,16-dx:240-dx] if torch.is_tensor(v) and v.ndim>=3 else v) for k,v in extra.items()}
            core_loss=e.p.objective(extra,core,model.weights)
            total=a+.5*b+.5*c+.5*core_loss
        return total,dict(sn7_loss=float(a.detach()),second_loss=float(b.detach()),bandon_loss=float(c.detach()),core_loss=float(core_loss.detach()),dy=dy,dx=dx)
    return m.a.r.finite_step(forward,opt,scaler,[p for p in model.parameters() if p.requires_grad])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['core_control','translated_core'],required=True);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    work=m.ROOT/'work'/('temporal_translation_core_'+('smoke_' if args.smoke else '')+'20261128_v1')/args.arm
    work.mkdir(parents=True,exist_ok=False);base.safe_json.install(m)
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
        m.b.tensors=m.e.recovery.slim_tensors
        source_hash=m.b.digest(SOURCE/'last.pth');assert source_hash=='398140802cc42ff9677a92c1d7f62472e60b36e322ee0168f081790fd0798be6'
        assert json.loads((m.ROOT/'work/temporal_bandon_without_joint_pipeline_20261128_v1/RESULTS.json').read_text('utf8'))['complete']
        assert json.loads((m.ROOT/'work/temporal_triplet_model_signal_20261128_v1/RESULTS.json').read_text('utf8'))['complete']
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));byid={r['id']:r for r in rows if r['dataset']=='second'}
        sn7=json.loads(t.PREP.read_text('utf8'));bandon=json.loads((SOURCE/'BANDON_WINDOWS.json').read_text('utf8'));second=json.loads((SOURCE/'SECOND_WINDOWS.json').read_text('utf8'))
        records={'sn7':[(v['row'],v['receipt']) for v in sn7],'second':[(byid[v['id']],v) for v in second],'bandon':[(v['row'],v['receipt']) for v in bandon]}
        seen={}
        for items in records.values():
            for row,receipt in items:
                assert row['split']=='train'
                if row['cache'] not in seen:seen[row['cache']]=m.b.digest(row['cache'])
                assert seen[row['cache']]==receipt['cache_sha256']
        datasets={k:t.r.x.FixedWindows(v) for k,v in records.items()}
        orders={'sn7':base.c.order_for(END,len(datasets['sn7']))[START*2:]}
        for k in ['second','bandon']:orders[k]=base.c.order_for(END-2000,len(datasets[k]))[(START-2000)*2:]
        assert all(len(v)==1000 for v in orders.values())
        comparison=json.loads((m.ROOT/'work/temporal_triplet_marginal_20261128_v2/control/EXPOSURES.json').read_text('utf8'))
        assert all(orders[k]==comparison[k][:1000] for k in orders)
        m.save(work/'EXPOSURES.json',orders);m.save(work/'CACHE_SHA256.json',seen)
        hashes=json.loads((SOURCE/'SOURCE_RECEIPT.json').read_text('utf8'))
        for name,value in hashes.items():assert m.b.digest(m.ROOT/name)==value
        for path in [m.ROOT/k for k in hashes]+[Path(__file__),Path(prior.__file__)]:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        m.save(work/'PROTOCOL.json',dict(arm=args.arm,start=START,end=END,source_sha256=source_hash,core_supervision_coefficient=.5,offsets=OFFSETS,triplet_supervision_coefficient=0.,consistency_coefficient=0.,base_objective='SN7 +0.5 SECONDpartial +0.5 BANDONpresence/stable',comparison='Same500 updates and original source exposures; both arms extra SN7 forward with identical central224 GT; only synchronous input translation differs.',test_images_read=0,production_qualified=False))
        if args.smoke:
            states=[];results=[];torch.cuda.reset_peak_memory_stats()
            example=m.b.to_device(torch.utils.data.default_collate([datasets['sn7'][j] for j in orders['sn7'][:2]]))
            for offset in [(0,0)]+OFFSETS:shifted_inputs(example,offset)
            del example
            for repeat in range(2):
                model,opt,scaler=restore();parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4)
                results.append(update(model,opt,scaler,datasets,orders,START+1,args.arm))
                assert m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer
                states.append({k:v.cpu().clone() for k,v in model.state_dict().items() if not k.startswith('student.')})
                del model,opt,scaler;m.e.recovery.release()
            difference=max(float((states[0][k]-states[1][k]).abs().max()) for k in states[0]);assert difference==0
            reference=json.loads((m.ROOT/'work/temporal_triplet_marginal_smoke_20261128_v2/control/RESULTS.json').read_text('utf8'))['updates'][0]
            assert all(results[0][k]==reference[k] for k in ['sn7_loss','second_loss','bandon_loss'])
            zero_difference=0.
            if args.arm=='translated_core':
                model,opt,scaler=restore()
                zero=update(model,opt,scaler,datasets,orders,START+1,args.arm,forced_offset=(0,0))
                control_path=work.parent/'core_control'
                original=torch.load(control_path/'updated_state.pth',map_location='cpu',weights_only=False)
                zero_difference=max(float((v.cpu()-original[k]).abs().max()) for k,v in model.state_dict().items() if not k.startswith('student.'))
                assert zero_difference==0
                assert zero==json.loads((control_path/'RESULTS.json').read_text('utf8'))['updates'][0]
                assert max(float((states[0][k]-original[k]).abs().max()) for k in original)>0
                del model,opt,scaler;m.e.recovery.release()
            assert all(not r['fp32_retry'] for r in results)
            torch.save(states[0],work/'updated_state.pth')
            m.save(work/'RESULTS.json',dict(passed=True,updates=results,duplicate_update_max_difference=difference,zero_shift_max_difference=zero_difference,all_offsets_same_central_pixels=True,frozen_unchanged=True,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved()))
            m.status(work,'complete');return
        assert json.loads((m.ROOT/'work/temporal_translation_core_smoke_20261128_v1'/args.arm/'RESULTS.json').read_text('utf8'))['passed']
        loaders={name:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==name and r['split']=='validation'])),batch_size=2,num_workers=0) for name in ['sn7','second']}
        model,opt,scaler=restore();parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4)
        initial=dict(sn7=t.evaluate(model,loaders['sn7'],work,'initial',temporal=True),second=prior.second_eval(model,loaders['second'],work,'initial'))
        expected=json.loads((SOURCE/'RESULTS.json').read_text('utf8'))['final'];assert all(initial[k]==expected[k] for k in initial)
        m.save(work/'INITIAL_REPLAY.json',dict(passed=True,**initial))
        ck=torch.load(SOURCE/'last.pth',map_location='cpu',weights_only=False);m.e.recovery.restore_rng(ck['rng']);del ck
        history=[];deadline=time.time()+10800
        for step in range(START+1,END+1):
            if time.time()>deadline:raise TimeoutError('Bounded translation probe deadline')
            result=update(model,opt,scaler,datasets,orders,step,args.arm)
            if step%25==0:m.status(work,'training',updates=step,target_updates=END);print('UPDATE',step,result,flush=True)
            if step%500==0:
                opt.zero_grad(set_to_none=True)
                torch.save(dict(head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),layer4=model.private_layer4.state_dict(),updates=step,class_weights=model.weights.cpu(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),parent_sha256=m.a.PARENT_SHA,arm=args.arm),work/f'step_{step}.pth')
                shutil.copy2(work/f'step_{step}.pth',work/'last.pth')
                history.append(dict(step=step,sn7=t.evaluate(model,loaders['sn7'],work,str(step),temporal=True),second=prior.second_eval(model,loaders['second'],work,str(step))))
                m.save(work/'history.json',history)
        assert m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer and m.b.digest(SOURCE/'last.pth')==source_hash
        m.save(work/'RESULTS.json',dict(complete=True,final=history[-1],arm=args.arm,source_unchanged=True,checkpoint_replay_pending=True,bandon_endpoint_pending=True,production_qualified=False));m.status(work,'complete')
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
