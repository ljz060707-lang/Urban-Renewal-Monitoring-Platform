"""Two off-diagonal checkpoint compositions to localize cross-source tradeoffs."""
import json
import shutil
import traceback
import torch
import train_second_joint_unweighted as run

m,t,base=run.m,run.t,run.base
JOINT=m.ROOT/'work/temporal_second_joint_20261128_v2'
OUT=m.ROOT/'work/temporal_cross_source_blocks_20261128_v1'


@torch.no_grad()
def main():
    assert json.loads((m.ROOT/'work/temporal_second_joint_audit_20261128_v2/RESULTS.json').read_text('utf8'))['full_validation_replay_exact']
    OUT.mkdir(exist_ok=False);base.safe_json.install(m)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        m.b.tensors=m.e.recovery.slim_tensors
        paths={'control':run.CONTROL/'last.pth','joint':JOINT/'last.pth'}
        hashes={k:m.b.digest(p) for k,p in paths.items()}
        checkpoints={k:torch.load(p,map_location='cpu',weights_only=False) for k,p in paths.items()}
        for ck in checkpoints.values():assert ck['updates']==2500 and ck['parent_sha256']==m.a.PARENT_SHA
        for k,v in checkpoints['control']['layer4'].items():torch.testing.assert_close(v,checkpoints['joint']['layer4'][k],rtol=0,atol=0)
        combinations=[('control','joint'),('joint','control')]
        m.save(OUT/'PROTOCOL.json',dict(checkpoint_sha256=hashes,combinations=[dict(head=h,feature_stack=f) for h,f in combinations],
            feature_stack='private_single FPN plus native presence head; private layer4 identical and frozen',
            evaluation='Full existing internal SN7 and SECOND validation, threshold0.5, no fitting or threshold search',
            updates=0,production_qualified=False,
            scope='Diagnostic checkpoint compositions; can expose block sensitivity, not prove a training remedy or independent generalization. No source-based routing.'))
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        loaders={name:torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation([r for r in rows if r['dataset']==name and r['split']=='validation'])),batch_size=2,num_workers=0) for name in ['sn7','second']}
        existing=json.loads((JOINT/'RESULTS.json').read_text('utf8'))
        results={'control_head_control_features':dict(sn7=existing['control_sn7'],second=existing['control_second']),
                 'joint_head_joint_features':dict(sn7=existing['final']['sn7'],second=existing['final']['second'])}
        model,opt,scaler=base.restore();del opt,scaler
        parent=m.tensor_digest(model.student)
        for head,features in combinations:
            label=head+'_head_'+features+'_features'
            for module,key,source in [(model.head,'head',head),(model.private_single,'single',features),(model.private_presence,'presence',features),(model.private_layer4,'layer4',features)]:module.load_state_dict(checkpoints[source][key])
            before=m.tensor_digest(model)
            sn7=t.evaluate(model,loaders['sn7'],OUT,label,temporal=True)
            second=run.second_eval(model,loaders['second'],OUT,label)
            assert m.tensor_digest(model)==before and m.tensor_digest(model.student)==parent
            reference=results[features+'_head_'+features+'_features']['sn7']['metrics']
            for key in ['sn7/presence1','sn7/presence2','sn7/temporal_stable_missing','sn7/temporal_presence_flicker']:
                assert sn7['metrics'][key]==reference[key]
            for task in ['new','dem']:
                assert second[task]['support']==existing['control_second'][task]['support']
            results[label]=dict(sn7=sn7,second=second)
            m.save(OUT/'COMPOSITIONS.json',results)
        assert all(m.b.digest(p)==hashes[k] for k,p in paths.items())
        m.save(OUT/'RESULTS.json',dict(complete=True,compositions=results,checkpoint_sha256=hashes,source_unchanged=True,
            presence_invariant_to_joint_head=True,optimizer_updates=0,production_qualified=False,
            limitation='Hybrid weights were not co-trained. A favorable composition does not demonstrate that freezing or splitting these blocks will improve training.'))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
