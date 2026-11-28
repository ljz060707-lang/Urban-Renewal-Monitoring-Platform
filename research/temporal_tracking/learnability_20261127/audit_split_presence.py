"""Replay all matched triplet checkpoints and check frozen/source invariants."""
import json
import torch
import train_split_presence as run

m,t=run.m,run.t
OUT=m.ROOT/'work/temporal_split_presence_audit_20261128_v1'


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
    m.b.tensors=m.e.recovery.slim_tensors
    root=m.ROOT/'work/temporal_split_presence_20261128_v1'
    reference=m.ROOT/'work/temporal_triplet_marginal_20261128_v2/control'
    assert json.loads((root/'control/INITIAL_REPLAY.json').read_text('utf8'))==json.loads((reference/'INITIAL_REPLAY.json').read_text('utf8'))
    exposure=json.loads((root/'control/EXPOSURES.json').read_text('utf8'));other=json.loads((reference/'EXPOSURES.json').read_text('utf8'))
    assert set(exposure)=={'sn7','second','bandon'} and all(v==other[k][:1000] for k,v in exposure.items())
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
    loaders={name:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==name and r['split']=='validation'])),batch_size=2,num_workers=0) for name in ['sn7','second']}
    source=torch.load(run.SOURCE/'last.pth',map_location='cpu',weights_only=False)
    checks={}
    for arm in ['control','split']:
        model,opt,scaler=run.probe.restore(arm=='split');del opt,scaler
        folder=root/arm
        assert json.loads((folder/'INITIAL_REPLAY.json').read_text('utf8'))==json.loads((reference/'INITIAL_REPLAY.json').read_text('utf8'))
        assert json.loads((folder/'EXPOSURES.json').read_text('utf8'))==exposure
        result=json.loads((folder/'RESULTS.json').read_text('utf8'));assert result['complete']
        protocol=json.loads((folder/'PROTOCOL.json').read_text('utf8'));assert m.b.digest(run.SOURCE/'last.pth')==protocol['source_sha256']
        for name,value in json.loads((folder/'SOURCE_RECEIPT.json').read_text('utf8')).items():assert m.b.digest(m.ROOT/name)==value and m.b.digest(folder/'source'/name)==value
        for cache,value in json.loads((folder/'CACHE_SHA256.json').read_text('utf8')).items():assert m.b.digest(cache)==value
        history=json.loads((folder/'history.json').read_text('utf8'));assert [v['step'] for v in history]==[4000] and history[-1]==result['final']
        checks[arm]={}
        for item in history:
            step=item['step'];path=folder/f'step_{step}.pth';ck=torch.load(path,map_location='cpu',weights_only=False)
            assert ck['updates']==step and ck['parent_sha256']==m.a.PARENT_SHA
            for group_index,group in enumerate(ck['optimizer']['param_groups']):
                expected_step=step
                assert all(float(ck['optimizer']['state'][pid]['step'])==expected_step for pid in group['params'] if pid in ck['optimizer']['state'])
            model.presence_single.load_state_dict(ck['presence_single'])
            if arm=='control':
                for name,value in source['single'].items():torch.testing.assert_close(value,ck['presence_single'][name],rtol=0,atol=0)
            else:assert any(not torch.equal(value,ck['presence_single'][name]) for name,value in source['single'].items())
            for name,value in source['layer4'].items():torch.testing.assert_close(value,ck['layer4'][name],rtol=0,atol=0)
            for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
            model.weights=ck['class_weights'].cuda();del ck
            assert t.evaluate(model,loaders['sn7'],OUT,arm+str(step),temporal=True)==item['sn7']
            assert run.prior.second_eval(model,loaders['second'],OUT,arm+str(step))==item['second']
            checks[arm][str(step)]=m.b.digest(path);m.save(OUT/'REPLAY_PROGRESS.json',checks)
        assert checks[arm]['4000']==m.b.digest(folder/'last.pth')
        del model; m.e.recovery.release()
    assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
    m.save(OUT/'RESULTS.json',dict(complete=True,both_endpoint_replays_exact=True,matched_exposures=True,cache_unchanged=True,checkpoint_sha256=checks,production_qualified=False));m.status(OUT,'complete')


if __name__=='__main__':main()
