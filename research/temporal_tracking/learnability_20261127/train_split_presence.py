"""Matched original three-source continuation; no added triplet supervision."""
import argparse
import json
import os
import shutil
import time
import traceback
from pathlib import Path
import torch
import train_bandon_without_joint as prior
import split_presence_probe as probe

base,e,t,m=prior.base,prior.e,prior.t,prior.m
SOURCE=m.ROOT/'work/temporal_bandon_without_joint_20261128_v1'
START,END=3500,4000


def restore():
    model,opt,scaler=base.restore()
    ck=torch.load(SOURCE/'last.pth',map_location='cpu',weights_only=False)
    assert ck['updates']==START and ck['parent_sha256']==m.a.PARENT_SHA
    for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
    model.weights=ck['class_weights'].cuda();opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler'])
    assert all(float(v['step'])==START for v in opt.state.values())
    m.e.recovery.restore_rng(ck['rng']);return model,opt,scaler


def update(model,opt,scaler,datasets,orders,step,arm):
    offset=2*(step-START-1)
    def batch(name):return m.b.to_device(torch.utils.data.default_collate([datasets[name][i] for i in orders[name][offset:offset+2]]))
    sn7,second,bandon=batch('sn7'),batch('second'),batch('bandon')
    model.train()
    def forward(amp):
        with torch.autocast('cuda',enabled=amp):
            a=e.p.objective(model(sn7['a'],sn7['b']),sn7,model.weights)
            out=model(second['a'],second['b'])
            b=prior.partial.objective(dict(out,paired=False),t.p.paired_data(second,True))
            c=prior.bandon_objective(model(bandon['a'],bandon['b']),bandon,model.weights)
            total=a+.5*b+.5*c
        return total,dict(sn7_loss=float(a.detach()),second_loss=float(b.detach()),bandon_loss=float(c.detach()))
    return m.a.r.finite_step(forward,opt,scaler,[p for p in model.parameters() if p.requires_grad])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['control','split'],required=True);args=parser.parse_args()
    work=m.ROOT/'work'/'temporal_split_presence_20261128_v1'/args.arm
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
        for path in [m.ROOT/k for k in hashes]+[Path(__file__),Path(prior.__file__),Path(probe.__file__),Path(probe.run.__file__)]:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);hashes[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',hashes)
        m.save(work/'PROTOCOL.json',dict(arm=args.arm,start=START,end=END,source_sha256=source_hash,split_enabled=args.arm=='split',triplet_supervision_coefficient=0.,consistency_coefficient=0.,base_objective='SN7 +0.5 SECONDpartial +0.5 BANDONpresence/stable',comparison='Matched500 updates; Separate native-presence FPN cloned from inherited shared FPN with cloned Adam moments; original source orders and losses unchanged. Extra parameters and compute, not equal capacity.',test_images_read=0,production_qualified=False))
        assert json.loads((m.ROOT/'work/temporal_split_presence_smoke_20261128_v1/RESULTS.json').read_text('utf8'))['passed']
        assert json.loads((m.ROOT/'work/temporal_split_presence_roundtrip_20261128_v1/RESULTS.json').read_text('utf8'))['passed']
        loaders={name:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==name and r['split']=='validation'])),batch_size=2,num_workers=0) for name in ['sn7','second']}
        model,opt,scaler=probe.restore(args.arm=='split');parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4)
        initial=dict(sn7=t.evaluate(model,loaders['sn7'],work,'initial',temporal=True),second=prior.second_eval(model,loaders['second'],work,'initial'))
        expected=json.loads((SOURCE/'RESULTS.json').read_text('utf8'))['final'];assert all(initial[k]==expected[k] for k in initial)
        m.save(work/'INITIAL_REPLAY.json',dict(passed=True,**initial))
        ck=torch.load(SOURCE/'last.pth',map_location='cpu',weights_only=False);m.e.recovery.restore_rng(ck['rng']);del ck
        history=[];deadline=time.time()+10800
        for step in range(START+1,END+1):
            if time.time()>deadline:raise TimeoutError('Bounded split presence training deadline')
            result=update(model,opt,scaler,datasets,orders,step,args.arm)
            if step%25==0:m.status(work,'training',updates=step,target_updates=END);print('UPDATE',step,result,flush=True)
            if step%500==0:
                opt.zero_grad(set_to_none=True)
                torch.save(dict(presence_single=model.presence_single.state_dict(),head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),layer4=model.private_layer4.state_dict(),updates=step,class_weights=model.weights.cpu(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),parent_sha256=m.a.PARENT_SHA,arm=args.arm),work/f'step_{step}.pth')
                shutil.copy2(work/f'step_{step}.pth',work/'last.pth')
                history.append(dict(step=step,sn7=t.evaluate(model,loaders['sn7'],work,str(step),temporal=True),second=prior.second_eval(model,loaders['second'],work,str(step))))
                m.save(work/'history.json',history)
        assert m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer and m.b.digest(SOURCE/'last.pth')==source_hash
        m.save(work/'RESULTS.json',dict(complete=True,final=history[-1],arm=args.arm,source_unchanged=True,checkpoint_replay_pending=True,bandon_endpoint_pending=True,production_qualified=False));m.status(work,'complete')
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
