"""Fixed 500-update native-detail ablation with restored baseline optimizer."""
import argparse
import json
import os
from pathlib import Path
import shutil
import time
import traceback
import torch
import native_detail_probe as n

z,e,t,m=n.z,n.e,n.t,n.m


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--deadline-unix',type=float,required=True);args=parser.parse_args()
    work=m.ROOT/'work/temporal_native_detail_20261128_v1';work.mkdir(exist_ok=False)
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.enabled=False;torch.set_num_threads(2);m.b.tensors=m.e.recovery.slim_tensors
        assert time.time()<args.deadline_unix-600
        assert json.loads((m.ROOT/'work/temporal_native_detail_smoke_20261128_v1/RESULTS.json').read_text('utf8'))['passed']
        source=z.SOURCE/'frozen/last.pth';source_hash=m.b.digest(source)
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        prior=json.loads((m.ROOT/'work/temporal_event_zoom_20261128_v1/SOURCE_RECEIPT.json').read_text('utf8'));hashes={}
        for name,digest in prior.items():assert m.b.digest(m.ROOT/name)==digest
        for path in {m.ROOT/k for k in prior}|{Path(__file__),Path(n.__file__)}:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        records=json.loads(t.PREP.read_text('utf8'));assert len(records)==1024
        for r in records:assert r['row']['split']=='train' and m.b.digest(r['row']['cache'])==r['receipt']['cache_sha256']
        samples=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records]);order=z.c.order_for(2500,len(samples))
        train=torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0)
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));vs=m.b.old.expand_validation([r for r in rows if r['dataset']=='sn7' and r['split']=='validation'])
        val=torch.utils.data.DataLoader(m.b.Pairs(vs),batch_size=2,num_workers=0)
        expected=json.loads((z.SOURCE/'frozen/RESULTS.json').read_text('utf8'))['final']
        m.save(work/'PROTOCOL.json',dict(source_checkpoint=str(source),source_sha256=source_hash,start=2000,end=2500,steps_per_arm=500,
            arms=['control','detail'],change='Shared native-resolution RGB Conv3x3/GN/ReLU twice then zero-initialized Conv1x1 to32, added to single-date features; no augmentation.',
            optimizer='Existing head/FPN/presence AdamW states restored at2000; new detail parameters have fresh AdamW group at same lr1e-4 wd1e-4.',
            frozen='original student and private layer4',evaluation='Original native-scale TRAIN1024 and internal validation896; fixed .5; no best checkpoint selection',deadline=args.deadline_unix,production_qualified=False))
        for arm in ['control','detail']:
            folder=work/arm;folder.mkdir();model,opt,scaler=n.restore(arm=='detail');core=model.core
            parent=m.tensor_digest(core.student);layer=m.tensor_digest(core.private_layer4)
            row=dict(step=2000,train=t.evaluate(model,train,work,arm+'_initial_train'),validation=t.evaluate(model,val,work,arm+'_initial_validation',temporal=True));assert row==expected
            m.save(folder/'INITIAL_REPLAY.json',dict(matches_source=True));history=[row];m.save(folder/'history.json',history)
            ck=torch.load(source,map_location='cpu',weights_only=False);m.e.recovery.restore_rng(ck['rng']);del ck
            retries=0
            for step in range(2001,2501):
                if time.time()>args.deadline_unix:raise TimeoutError('Native detail deadline reached')
                data=m.b.to_device(torch.utils.data.default_collate([samples[i] for i in order[(step-1)*2:step*2]]));model.train()
                def forward(amp):
                    with torch.autocast('cuda',enabled=amp):loss=e.p.objective(model(data['a'],data['b']),data,core.weights)
                    return loss,{}
                result=m.a.r.finite_step(forward,opt,scaler,[p for p in model.parameters() if p.requires_grad]);retries+=int(result['fp32_retry'])
                if step%25==0:m.status(work,'training',arm=arm,updates=step,target_updates=2500,fp32_retries=retries);print('UPDATE',arm,step,result['loss'],flush=True)
                if step%250==0:
                    opt.zero_grad(set_to_none=True)
                    row=dict(step=step,train=t.evaluate(model,train,work,arm+'_train'),validation=t.evaluate(model,val,work,arm+'_validation',temporal=True));history.append(row);m.save(folder/'history.json',history)
                    torch.save(dict(head=core.head.state_dict(),single=core.private_single.state_dict(),presence=core.private_presence.state_dict(),layer4=core.private_layer4.state_dict(),detail=model.detail.state_dict(),updates=step,arm=arm,class_weights=core.weights.cpu(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),parent_sha256=m.a.PARENT_SHA),folder/f'step_{step}.pth')
                    shutil.copy2(folder/f'step_{step}.pth',folder/'last.pth')
            assert m.tensor_digest(core.student)==parent and m.tensor_digest(core.private_layer4)==layer
            m.save(folder/'RESULTS.json',dict(complete=True,final=history[-1],fp32_retries=retries,original_parent_unchanged=True,private_layer4_unchanged=True))
            del model,core,opt,scaler;m.e.recovery.release()
        assert m.b.digest(source)==source_hash
        m.save(work/'RESULTS.json',dict(complete=True,source_unchanged=True,production_qualified=False));m.status(work,'complete')
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
