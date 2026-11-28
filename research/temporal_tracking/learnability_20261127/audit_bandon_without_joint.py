"""Audit added BANDON supervision against the verified full-SECOND control."""
import json
import shutil
import traceback
import torch
import train_bandon_without_joint as run

m,t,base=run.m,run.t,run.base
SOURCE=m.ROOT/'work/temporal_bandon_without_joint_20261128_v1'
CONTROL=m.ROOT/'work/temporal_bandon_joint_20261128_v1'
OUT=m.ROOT/'work/temporal_bandon_without_joint_audit_20261128_v1'


@torch.no_grad()
def main():
    result=json.loads((SOURCE/'RESULTS.json').read_text('utf8'));assert result['complete']
    assert json.loads((m.ROOT/'work/temporal_second_coverage_audit_20261128_v1/RESULTS.json').read_text('utf8'))['all_six_checkpoint_validation_replays_exact']
    OUT.mkdir(exist_ok=False);base.safe_json.install(m)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        m.b.tensors=m.e.recovery.slim_tensors
        protocol=json.loads((SOURCE/'PROTOCOL.json').read_text('utf8'))
        original=base.SOURCE/'frozen/last.pth';assert m.b.digest(original)==protocol['source_sha256']
        for name,digest in json.loads((SOURCE/'SOURCE_RECEIPT.json').read_text('utf8')).items():
            assert m.b.digest(m.ROOT/name)==digest and m.b.digest(SOURCE/'source'/name)==digest
        for name in ['INITIAL_REPLAY.json','SECOND_WINDOWS.json']:
            assert json.loads((SOURCE/name).read_text('utf8'))==json.loads((CONTROL/name).read_text('utf8'))
        exposure=json.loads((SOURCE/'EXPOSURES.json').read_text('utf8'));other=json.loads((CONTROL/'EXPOSURES.json').read_text('utf8'))
        for dataset in ['sn7','second']:assert exposure[dataset]==other[dataset]
        assert exposure['bandon']==base.c.order_for(1500,1689)
        assert len(exposure['bandon'])==3000 and len(set(exposure['bandon']))==1689
        records=json.loads((SOURCE/'BANDON_WINDOWS.json').read_text('utf8'))
        prepared=m.ROOT/'work/temporal_bandon_fixed_preparation_20261128_v1'
        assert records==json.loads((prepared/'WINDOWS.json').read_text('utf8'))
        prep=json.loads((prepared/'RESULTS.json').read_text('utf8'))
        assert prep['loader_sha256']==m.b.digest(m.b.__file__) and prep['mask_rule_sha256']==m.b.digest(m.b.old.__file__)
        for item in records:
            row,r=item['row'],item['receipt'];assert row['split']=='train' and row['dataset']=='bandon'
            assert m.b.digest(row['cache'])==r['cache_sha256']
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        loaders={name:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==name and r['split']=='validation'])),batch_size=2,num_workers=0) for name in ['sn7','second']}
        history=json.loads((SOURCE/'history.json').read_text('utf8'));assert [r['step'] for r in history]==[2500,3000,3500]
        assert result['final']==history[-1]
        controls={r['step']:r for r in json.loads((CONTROL/'history.json').read_text('utf8'))}
        original_ck=torch.load(original,map_location='cpu',weights_only=False)
        model,opt,scaler=base.restore();del opt,scaler
        checks={}
        for item in history:
            step=item['step'];path=SOURCE/f'step_{step}.pth';ck=torch.load(path,map_location='cpu',weights_only=False)
            assert ck['updates']==step and ck['parent_sha256']==m.a.PARENT_SHA
            assert all(float(v['step'])==step for v in ck['optimizer']['state'].values())
            for k,v in original_ck['layer4'].items():torch.testing.assert_close(v,ck['layer4'][k],rtol=0,atol=0)
            for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
            del ck
            sn7=t.evaluate(model,loaders['sn7'],OUT,str(step),temporal=True)
            second=run.second_eval(model,loaders['second'],OUT,str(step))
            assert sn7==item['sn7'] and second==item['second']
            for key,value in sn7['metrics'].items():
                reference=controls[step]['sn7']['metrics'][key];assert value['support']==reference['support'] and value['pixels']==reference['pixels']
            for key,value in second.items():
                reference=controls[step]['second'][key];assert value['support']==reference['support'] and value['pixels']==reference['pixels']
            checks[str(step)]=m.b.digest(path);m.save(OUT/'REPLAY_PROGRESS.json',checks)
        assert checks['3500']==m.b.digest(SOURCE/'last.pth') and m.b.digest(original)==protocol['source_sha256']
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        m.save(OUT/'RESULTS.json',dict(complete=True,all_three_sn7_second_replays_exact=True,checkpoint_sha256=checks,
            matched_initialization_and_original_source_exposure=True,bandon_full_source_pair_coverage=True,effective_mask_rules_preserved=True,
            optimizer_steps_verified=True,source_unchanged=True,production_qualified=False,
            bandon_full_validation_requires='work/temporal_bandon_without_joint_roof_20261128_v1/RESULTS.json',
            scope='Checkpoint verification and full internal SN7/SECOND replay only; BANDON endpoint evaluation is separate.'))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
