"""Compare immutable cached masks to the established runtime loader."""
import collections
import json
import shutil
import numpy as np
import train_second_joint as run

m=run.m
OUT=m.ROOT/'work/temporal_effective_source_masks_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False)
    selection=json.loads((m.ROOT/'work/temporal_source_coverage_20261128_v1/SELECTION.json').read_text('utf8'))
    rows={(r['dataset'],r['id']):r for r in json.loads((m.b.OLD/'manifest.json').read_text('utf8')) if r['split']=='train'}
    results=[];totals=collections.defaultdict(collections.Counter)
    for selected in selection:
        row=rows[(selected['dataset'],selected['id'])];before=m.b.digest(row['cache'])
        with np.load(row['cache']) as raw:raw_dv=raw['dv'].copy()
        a=m.b.load_arrays(row);v=a['valid']>0;dv=a['dv']>0;sv=a['sv']>0
        known=((a['presence1']==0)|(a['presence1']==1))&((a['presence2']==0)|(a['presence2']==1))
        if row['dataset']=='bandon':assert np.array_equal(dv,v&(a['cd']==0))
        if row['dataset']=='s2looking':assert not dv.any()
        count=dict(raw_direction_valid=int((raw_dv>0).sum()),effective_direction_valid=int((v&dv).sum()),
            effective_joint_valid=int((v&dv&sv&known).sum()),stable_valid=int((v&sv).sum()),
            stable_positive=int(((a['stable']==1)&v&sv).sum()),presence_both_known=int(known.sum()))
        assert m.b.digest(row['cache'])==before
        results.append(dict(dataset=row['dataset'],id=row['id'],cache_sha256=before,**count));totals[row['dataset']].update(count)
    m.save(OUT/'RESULTS.json',dict(complete=True,train_samples_per_source=8,totals=dict(totals),records=results,
        loader=str(m.b.__file__),loader_sha256=m.b.digest(m.b.__file__),effective_mask_sha256=m.b.digest(m.b.old.__file__),
        cache_unchanged=True,optimizer_updates=0,
        interpretation='BANDON raw dv0 is intentionally overlaid at runtime with provided unchanged negatives; S2Looking raw directions are quarantined at runtime. Raw cache counts alone must not define future supervision.',
        limitation='32 deterministic TRAIN cache samples, not full-population audit or model performance. Future fixed-window loaders must preserve these effective masks.'))
    shutil.copy2(__file__,OUT/'source.py');print(json.dumps(dict(totals)))


if __name__=='__main__':main()
