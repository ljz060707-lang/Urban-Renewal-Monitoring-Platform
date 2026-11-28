"""Replay equal-budget subset/full coverage checkpoints and verify exposures."""
import json
import shutil
import traceback
import torch
import train_second_coverage as run

m,t,base=run.m,run.t,run.base
OUT=m.ROOT/'work/temporal_second_coverage_audit_20261128_v1'


@torch.no_grad()
def main():
    coordinator=m.ROOT/'work/temporal_second_coverage_comparison_20261128_v1'
    assert json.loads((coordinator/'RESULTS.json').read_text('utf8'))['complete']
    OUT.mkdir(exist_ok=False);base.safe_json.install(m)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        m.b.tensors=m.e.recovery.slim_tensors
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        trainids={r['id'] for r in rows if r['dataset']=='second' and r['split']=='train'}
        loaders={name:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==name and r['split']=='validation'])),batch_size=2,num_workers=0) for name in ['sn7','second']}
        source=base.SOURCE/'frozen/last.pth';original=torch.load(source,map_location='cpu',weights_only=False)
        model,opt,scaler=base.restore();del opt,scaler
        checkpoints={};finals={};initials={};receipts={};orders={};protocols={}
        for arm,count in [('subset',256),('expanded',2668)]:
            folder=m.ROOT/f'work/temporal_second_coverage_{arm}_20261128_v1'
            result=json.loads((folder/'RESULTS.json').read_text('utf8'));assert result['complete']
            protocol=json.loads((folder/'PROTOCOL.json').read_text('utf8'));protocols[arm]=protocol
            assert m.b.digest(source)==protocol['source_sha256'] and protocol['end']==3500
            for name,digest in json.loads((folder/'SOURCE_RECEIPT.json').read_text('utf8')).items():
                assert m.b.digest(m.ROOT/name)==digest and m.b.digest(folder/'source'/name)==digest
            receipts[arm]=json.loads((folder/'SECOND_WINDOWS.json').read_text('utf8'))
            assert len(receipts[arm])==count and len({r['id'] for r in receipts[arm]})==count
            assert {r['id'] for r in receipts[arm]}.issubset(trainids)
            for r in receipts[arm]:assert r['split']=='train' and m.b.digest(r['cache'])==r['cache_sha256']
            if arm=='expanded':assert {r['id'] for r in receipts[arm]}==trainids
            orders[arm]=json.loads((folder/'EXPOSURES.json').read_text('utf8'))
            assert orders[arm]['sn7']==base.c.order_for(3500,1024)[4000:7000]
            assert orders[arm]['second']==base.c.order_for(1500,count)
            assert len(orders[arm]['second'])==3000 and len(set(orders[arm]['second']))==count
            initials[arm]=json.loads((folder/'INITIAL_REPLAY.json').read_text('utf8'));assert initials[arm]['passed']
            history=json.loads((folder/'history.json').read_text('utf8'));assert [r['step'] for r in history]==[2500,3000,3500]
            assert result['final']==history[-1];checkpoints[arm]={}
            if arm=='subset':
                assert json.loads((folder/'PREFIX_REPLAY.json').read_text('utf8'))['passed']
                assert history[0]==json.loads((m.ROOT/'work/temporal_second_joint_20261128_v2/RESULTS.json').read_text('utf8'))['final']
            for item in history:
                step=item['step'];path=folder/f'step_{step}.pth';ck=torch.load(path,map_location='cpu',weights_only=False)
                assert ck['updates']==step and ck['parent_sha256']==m.a.PARENT_SHA
                assert all(float(v['step'])==step for v in ck['optimizer']['state'].values())
                for k,v in original['layer4'].items():torch.testing.assert_close(v,ck['layer4'][k],rtol=0,atol=0)
                for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
                del ck
                label=arm+'_'+str(step)
                sn7=t.evaluate(model,loaders['sn7'],OUT,label,temporal=True)
                second=run.second_eval(model,loaders['second'],OUT,label)
                assert sn7==item['sn7'] and second==item['second']
                checkpoints[arm][str(step)]=m.b.digest(path)
                m.save(OUT/'REPLAY_PROGRESS.json',checkpoints)
            assert m.b.digest(folder/'last.pth')==checkpoints[arm]['3500'];finals[arm]=history[-1]
        assert initials['subset']==initials['expanded']
        assert orders['subset']['sn7']==orders['expanded']['sn7']
        expanded={r['id']:r for r in receipts['expanded']}
        assert all(expanded[r['id']]==r for r in receipts['subset'])
        assert protocols['subset']['source_sha256']==protocols['expanded']['source_sha256']
        for key,value in finals['subset']['sn7']['metrics'].items():
            other=finals['expanded']['sn7']['metrics'][key];assert value['support']==other['support'] and value['pixels']==other['pixels']
        for key,value in finals['subset']['second'].items():
            other=finals['expanded']['second'][key];assert value['support']==other['support'] and value['pixels']==other['pixels']
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        m.save(OUT/'RESULTS.json',dict(complete=True,all_six_checkpoint_validation_replays_exact=True,
            checkpoint_sha256=checkpoints,matched_initialization_and_sn7_exposure=True,original256_receipts_preserved=True,
            full_train_source_pair_coverage=True,source_unchanged=True,finals=finals,production_qualified=False,
            scope='Equal1500-update arms; full internal SN7/SECOND validation. Expanded coverage is source-pair coverage, not full pixels or independent locations.'))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
