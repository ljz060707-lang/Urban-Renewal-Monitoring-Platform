"""Independent reconstruction of trained head/adapters with pinned frozen sources."""
import json
import torch
import train_native_feature_transfer as train
run,m,t=train.run,train.m,train.t
OUT=m.ROOT/'work/temporal_native_feature_transfer_audit_20261128_v1'

@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False);run.prior.base.safe_json.install(m)
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;m.b.tensors=m.e.recovery.slim_tensors
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
    loaders={k:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==k and r['split']=='validation'])),batch_size=2,num_workers=0) for k in ['sn7','second']}
    checks={};orders=None;initial=None
    for arm in ['control','native']:
        folder=train.ROOT/arm;r=json.loads((folder/'RESULTS.json').read_text('utf8'));assert r['complete'] and r['native_presence_metrics_exact']
        exposure=json.loads((folder/'EXPOSURES.json').read_text('utf8'));start=json.loads((folder/'INITIAL_REPLAY.json').read_text('utf8'))
        if orders is None:orders,initial=exposure,start
        else:assert orders==exposure and initial==start
        for name,sha in json.loads((folder/'SOURCE_RECEIPT.json').read_text('utf8')).items():assert m.b.digest(m.ROOT/name)==sha==m.b.digest(folder/'source'/name)
        for path,sha in json.loads((folder/'CACHE_SHA256.json').read_text('utf8')).items():assert m.b.digest(path)==sha
        model,opt,scaler=run.restore(arm=='native');del opt,scaler
        frozen=run.frozen_digests(model);path=folder/'last.pth';sha=m.b.digest(path)
        assert sha==m.b.digest(folder/'step_4500.pth')
        ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['updates']==4500 and ck['arm']==arm and ck['parent_sha256']==m.a.PARENT_SHA
        assert ck['source_sha256']==m.b.digest(run.SOURCE) and ck['auxiliary_sha256']==m.b.digest(run.AUX)
        for group,expected in zip(ck['optimizer']['param_groups'],[4500,500]):
            assert all(float(ck['optimizer']['state'][p]['step'])==expected for p in group['params'])
        assert len(ck['optimizer']['param_groups'])==2
        model.head.load_state_dict(ck['head']);model.adapter.load_state_dict(ck['adapter']);model.weights=ck['class_weights'].cuda();del ck
        assert t.evaluate(model,loaders['sn7'],OUT,arm,temporal=True)==r['final']['sn7']
        assert run.prior.prior.second_eval(model,loaders['second'],OUT,arm)==r['final']['second']
        assert run.frozen_digests(model)==frozen and m.b.digest(path)==sha
        checks[arm]=sha;m.save(OUT/'REPLAY_PROGRESS.json',checks)
        del model;m.e.recovery.release()
    m.save(OUT/'RESULTS.json',dict(complete=True,both_endpoint_replays_exact=True,matched_exposures=True,frozen_sources_unchanged=True,native_presence_metrics_exact=True,checkpoint_sha256=checks,production_qualified=False));m.status(OUT,'complete')

if __name__=='__main__':main()
