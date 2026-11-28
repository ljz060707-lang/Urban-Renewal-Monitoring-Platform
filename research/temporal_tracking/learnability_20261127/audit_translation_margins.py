"""Same-GT-pixel logit margins and shift perturbations; descriptive decomposition."""
import json
import shutil
import numpy as np
import torch
import train_translation_core as train
from audit_train_translation import OFFSETS

m=train.m
OUT=m.ROOT/'work/temporal_translation_margin_audit_20261128_v1'
SPECS={
    'source':('temporal_bandon_without_joint_20261128_v1','temporal_train_translation_20261128_v1'),
    'control':('temporal_translation_core_20261128_v1/core_control','temporal_translation_endpoint_core_control_20261128_v1'),
    'translated':('temporal_translation_core_20261128_v1/translated_core','temporal_translation_endpoint_translated_core_20261128_v1'),
}


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False);train.base.safe_json.install(m);shutil.copy2(__file__,OUT/'source.py')
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
    records=json.loads(train.t.PREP.read_text('utf8'))
    selected=json.loads((m.ROOT/'work/temporal_train_context_phase_20261128_v1/RESULTS.json').read_text('utf8'))['rows']
    model,opt,scaler=train.restore();del opt,scaler
    scores={};receipts={};regions=[]
    for arm,(folder,expected_dir) in SPECS.items():
        path=m.ROOT/'work'/folder/'last.pth';digest=m.b.digest(path)
        expected=json.loads((m.ROOT/'work'/expected_dir/'RESULTS.json').read_text('utf8'));assert expected['complete']
        assert json.loads((m.ROOT/'work'/expected_dir/'PROTOCOL.json').read_text('utf8'))['checkpoint_sha256']==digest
        ck=torch.load(path,map_location='cpu',weights_only=False)
        for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
        del ck;model.eval();before=m.tensor_digest(model);parts=[];cursor=0
        for i,sel in enumerate(selected):
            r=records[sel['index']];row,receipt=r['row'],r['receipt'];assert row['split']=='train'
            cache_sha=m.b.digest(row['cache']);assert cache_sha==receipt['cache_sha256']
            arrays=m.b.load_arrays(row);y,x=receipt['y'],receipt['x']
            d=m.b.to_device(torch.utils.data.default_collate([m.e.recovery.slim_tensors({k:v[y:y+256,x:x+256] for k,v in arrays.items()},row)]))
            mask=(d['dem'][...,16:240,16:240]>0)&(d['dv'][...,16:240,16:240]>0)
            values=[]
            for dy,dx in OFFSETS:
                inputs,_=train.shifted_inputs(d,(dy,dx))
                with torch.autocast('cuda'):out=model(inputs['a'],inputs['b'])
                logits=out['dem'].float()[...,16-dy:240-dy,16-dx:240-dx][mask]
                assert torch.isfinite(logits).all()
                assert torch.equal(logits>=0,logits.sigmoid()>=.5)
                values.append(logits.cpu().numpy())
            parts.append(np.stack(values))
            size=int(mask.sum())
            if arm=='source':regions.append(dict(aoi=receipt['aoi'],start=cursor,end=cursor+size))
            else:assert regions[i]==dict(aoi=receipt['aoi'],start=cursor,end=cursor+size)
            cursor+=size
            assert m.b.digest(row['cache'])==cache_sha
            m.status(OUT,'margin_audit',arm=arm,completed=i+1,total=len(selected))
        z=np.concatenate(parts,axis=1);scores[arm]=z;receipts[arm]=digest
        for i,(dy,dx) in enumerate(OFFSETS):
            key=f'{dy},{dx}/dem'
            assert int((z[i]>=0).sum())==expected['metrics'][key]['tp']
            assert z.shape[1]==expected['metrics'][key]['support']
            assert int(((z[i]>=0)!=(z[0]>=0)).sum())==expected['changes'][key+'/positive']['prediction_flip_pixels']
        assert m.tensor_digest(model)==before and m.b.digest(path)==digest
    np.savez_compressed(OUT/'positive_logits.npz',**scores)
    summaries={};counterfactual=[]
    for arm,z in scores.items():
        summaries[arm]=dict(pixels=z.shape[1],base_margin_quantiles=np.quantile(z[0],[0,.1,.25,.5,.75,.9,1]).tolist(),near_zero_fraction=float((np.abs(z[0])<=1).mean()),
            shifts=[dict(offset=offset,mean_absolute_logit_delta=float(np.abs(z[i]-z[0]).mean()),flip_rate=float(((z[i]>=0)!=(z[0]>=0)).mean()),
                region_flips=[dict(aoi=v['aoi'],pixels=v['end']-v['start'],flips=int(((z[i,v['start']:v['end']]>=0)!=(z[0,v['start']:v['end']]>=0)).sum())) for v in regions]) for i,offset in enumerate(OFFSETS)])
        if arm=='source':continue
        for i,offset in enumerate(OFFSETS):
            source=scores['source'];candidate_delta=z[i]-z[0];source_delta=source[i]-source[0]
            counterfactual.append(dict(arm=arm,offset=offset,
                source_margin_candidate_delta_flip=float((((source[0]+candidate_delta)>=0)!=(source[0]>=0)).mean()),
                candidate_margin_source_delta_flip=float((((z[0]+source_delta)>=0)!=(z[0]>=0)).mean())))
    m.save(OUT/'RESULTS.json',dict(complete=True,checkpoint_sha256=receipts,all_positive_counts_and_flips_exact=True,summaries=summaries,hybrid_score_diagnostics=counterfactual,
        scope='Same demolition-GT pixels in32 enriched TRAIN crops. Hybrid score combinations are algebraic diagnostics, not real model outputs, causal effects or deployment results. No threshold fitting or weight updates.',production_qualified=False))
    m.status(OUT,'complete')


if __name__=='__main__':main()
