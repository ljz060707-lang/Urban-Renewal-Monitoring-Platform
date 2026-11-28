"""Replay deterministic TRAIN BANDON cached masks from immutable source labels."""
import json
import shutil
import traceback
from pathlib import Path
import numpy as np
from PIL import Image
import train_second_joint_unweighted as run
import prepare_bandon as preparation

m=run.m
OUT=m.ROOT/'work/temporal_bandon_source_labels_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        selected=[r for r in json.loads((m.ROOT/'work/temporal_source_coverage_20261128_v1/SELECTION.json').read_text('utf8')) if r['dataset']=='bandon']
        rows={r['id']:r for r in json.loads((m.b.OLD/'manifest.json').read_text('utf8')) if r['dataset']=='bandon' and r['split']=='train'}
        m.save(OUT/'PROTOCOL.json',dict(samples=len(selected),selection='Same8 deterministic TRAIN caches chosen before this source audit; no error/label-based selection',
            source_replay='Provided TRAIN binary CD plus single-date roof/facade labels; compare actual loader effective masks',
            expected_rules='Roof class1; facade class2 is not roof; source255 ignored; no directional GT inferred from roof displacements',
            validation_or_test_images_read=0,optimizer_updates=0,production_qualified=False))
        details=[]
        for item in selected:
            row=rows[item['id']];before=m.b.digest(row['cache']);arrays=m.b.load_arrays(row)
            c,s1,s2=[np.array(Image.open(p)) for p in row['sources'][2:5]]
            assert set(np.unique(c)).issubset({0,1,255})
            assert set(np.unique(s1)).issubset({0,1,2,255}) and set(np.unique(s2)).issubset({0,1,2,255})
            expected=preparation.masks(s1,s2,c);y,x=map(int,row['id'].rsplit('_',2)[-2:]);h,w=arrays['cd'].shape
            mismatches={k:int(np.count_nonzero(arrays[k]!=v[y:y+h,x:x+w])) for k,v in expected.items()}
            valid=arrays['valid']>0;dv=arrays['dv']>0;sv=arrays['sv']>0
            changed=arrays['cd']==1;p1=arrays['presence1'];p2=arrays['presence2'];known=(p1!=255)&(p2!=255)
            joint=valid&dv&sv&known
            assert not (dv&changed).any()
            assert not ((p1!=p2)&joint).any()
            assert m.b.digest(row['cache'])==before
            details.append(dict(id=row['id'],cache_sha256=before,source_sha256={p:m.b.digest(p) for p in row['sources'][2:5]},
                source_values=dict(cd=np.unique(c).tolist(),first=np.unique(s1).tolist(),second=np.unique(s2).tolist()),
                mismatches=mismatches,joint_valid=int(joint.sum()),joint_new_dem_pixels=int(((p1!=p2)&joint).sum()),
                stable_positive=int(((arrays['stable']==1)&valid&sv).sum())))
            m.save(OUT/'CASES.json',details);assert not any(mismatches.values()),mismatches
        m.save(OUT/'RESULTS.json',dict(complete=True,source_replay_exact=True,samples=len(details),cache_unchanged=True,
            changed_pixels_excluded_from_direction=True,joint_has_only_no_event_states=True,
            limitations='8 TRAIN cache blocks only. Common visible roof overlap and provided unchanged CD do not establish individual building identity continuity. Does not prove that adding BANDON will improve SN7.',
            production_qualified=False))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete');print('BANDON TRAIN source mask replay passed',flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
