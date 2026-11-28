"""Matched 4000-to4500 head/adapter learning with immutable feature providers."""
import argparse,json,shutil,time,traceback
from pathlib import Path
import torch
import native_feature_transfer as run
m,t=run.m,run.t
ROOT=m.ROOT/'work/temporal_native_feature_transfer_20261128_v1'

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['control','native'],required=True);args=parser.parse_args()
    out=ROOT/args.arm;out.mkdir(parents=True,exist_ok=False);run.prior.base.safe_json.install(m)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;m.b.tensors=m.e.recovery.slim_tensors
        smoke=json.loads((m.ROOT/'work/temporal_native_feature_transfer_smoke_20261128_v1/RESULTS.json').read_text('utf8'));assert smoke['passed']
        sources={'source_sha256':m.b.digest(run.SOURCE),'auxiliary_sha256':m.b.digest(run.AUX)}
        assert all(sources[k]==smoke[k] for k in sources)
        records,datasets,orders=run.data();hashes={}
        oldorders=json.loads((m.ROOT/'work/temporal_duration_control_20261128_v1/control/EXPOSURES.json').read_text('utf8'))
        assert all(orders[k]==oldorders[k][1000:2000] for k in orders)
        for items in records.values():
            for row,receipt in items:
                assert row['split']=='train'
                if row['cache'] not in hashes:hashes[row['cache']]=m.b.digest(row['cache'])
                assert hashes[row['cache']]==receipt['cache_sha256']
        m.save(out/'CACHE_SHA256.json',hashes);m.save(out/'EXPOSURES.json',orders)
        files=json.loads((run.SOURCE.parent/'SOURCE_RECEIPT.json').read_text('utf8'))
        for name,sha in files.items():assert m.b.digest(m.ROOT/name)==sha
        for path in [m.ROOT/k for k in files]+[Path(__file__),Path(run.__file__)]:
            rel=path.relative_to(m.ROOT);dst=out/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dst);files[str(rel)]=m.b.digest(path)
        m.save(out/'SOURCE_RECEIPT.json',files)
        m.save(out/'PROTOCOL.json',dict(arm=args.arm,start=4000,end=4500,**sources,main_source=str(run.SOURCE),auxiliary_source=str(run.AUX),trainable='Original event head with inherited Adam moments; shared zero-initialized32-to32 1x1 adapter with fresh moments',frozen='Original parent, layer4, event FPN, native FPN, original presence classifier',intervention='Adapter input original event features in control; separately trained native features in treatment. Both compute both feature sets. Original native-presence outputs untouched.',objective='Original SN7 +0.5 SECONDpartial +0.5 BANDONpresence/stable; frozen presence terms retained but have no parameter gradient',selection='Original continued three-source schedules; no changed GT, thresholds, sample weighting or validation-derived selection',production_qualified=False))
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        loaders={k:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==k and r['split']=='validation'])),batch_size=2,num_workers=0) for k in ['sn7','second']}
        model,opt,scaler=run.restore(args.arm=='native');frozen=run.frozen_digests(model)
        initial=dict(sn7=t.evaluate(model,loaders['sn7'],out,'initial',temporal=True),second=run.prior.prior.second_eval(model,loaders['second'],out,'initial'))
        expected=json.loads((run.SOURCE.parent/'RESULTS.json').read_text('utf8'))['final']
        assert all(initial[k]==expected[k] for k in initial)
        m.save(out/'INITIAL_REPLAY.json',dict(passed=True,**initial))
        ck=torch.load(run.SOURCE,map_location='cpu',weights_only=False);m.e.recovery.restore_rng(ck['rng']);del ck
        history=[];deadline=time.time()+10800
        for step in range(4001,4501):
            if time.time()>deadline:raise TimeoutError('Bounded feature-transfer training deadline')
            result=run.update(model,opt,scaler,datasets,orders,step)
            if step%25==0:m.status(out,'training',updates=step,target_updates=4500);print('UPDATE',step,result,flush=True)
            if step==4500:
                opt.zero_grad(set_to_none=True)
                torch.save(dict(head=model.head.state_dict(),adapter=model.adapter.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state(),class_weights=model.weights.cpu(),updates=step,arm=args.arm,parent_sha256=m.a.PARENT_SHA,**sources),out/'step_4500.pth')
                shutil.copy2(out/'step_4500.pth',out/'last.pth')
                history.append(dict(step=step,sn7=t.evaluate(model,loaders['sn7'],out,str(step),temporal=True),second=run.prior.prior.second_eval(model,loaders['second'],out,str(step))))
                m.save(out/'history.json',history)
        assert run.frozen_digests(model)==frozen
        assert m.b.digest(run.SOURCE)==sources['source_sha256'] and m.b.digest(run.AUX)==sources['auxiliary_sha256']
        # Native-presence predictions and derived time-series diagnostics must stay exact.
        for k,v in initial['sn7']['metrics'].items():
            if 'presence1' in k or 'presence2' in k or k.endswith(('temporal_stable_missing','temporal_presence_flicker')):assert history[-1]['sn7']['metrics'][k]==v
        m.save(out/'RESULTS.json',dict(complete=True,final=history[-1],frozen_unchanged=True,native_presence_metrics_exact=True,checkpoint_replay_pending=True,production_qualified=False));m.status(out,'complete')
    except Exception:
        m.save(out/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(out,'failed');raise

if __name__=='__main__':main()
