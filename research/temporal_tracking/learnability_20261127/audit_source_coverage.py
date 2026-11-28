"""Audit recent experiment coverage and deterministic TRAIN mask samples."""
import collections
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_source_coverage_20261128_v1'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=False)
    manifest=ROOT/'work/temporal_20261125/manifest.json'
    rows=json.loads(manifest.read_text('utf8'));train=[r for r in rows if r['split']=='train']
    sn7=json.loads((ROOT/'work/temporal_sn7_1024_preparation_20261128_v1/WINDOWS.json').read_text('utf8'))
    second=json.loads((ROOT/'work/temporal_second_joint_20261128_v4/SECOND_WINDOWS.json').read_text('utf8'))
    selected={'sn7':{v['row']['id'] for v in sn7},'second':{v['id'] for v in second}}
    coverage={};samples=[];selection=[]
    for dataset in sorted({r['dataset'] for r in train}):
        source=[r for r in train if r['dataset']==dataset];ids=selected.get(dataset,set())
        assert ids.issubset({r['id'] for r in source})
        chosen=[r for r in source if r['id'] in ids]
        pairs=lambda seq:{tuple(r['sources'][:2]) for r in seq}
        coverage[dataset]=dict(available_train_cache_records=len(source),available_source_image_pairs=len(pairs(source)),
            recent_selected_cache_records=len(chosen),recent_selected_source_image_pairs=len(pairs(chosen)),
            recent_fixed256_windows=1024 if dataset=='sn7' else 256 if dataset=='second' else 0,
            cache_record_fraction=len(chosen)/len(source),source_pair_fraction=len(pairs(chosen))/len(pairs(source)))
        subset=sorted(source,key=lambda r:hashlib.sha256(('coverage20261128'+r['id']).encode()).hexdigest())[:8]
        selection.extend(dict(dataset=dataset,id=r['id'],cache=r['cache']) for r in subset)
    (OUT/'SELECTION.json').write_text(json.dumps(selection,indent=2),'utf8')
    for r in selection:
        with np.load(r['cache']) as a:
            valid=a['valid']>0;dv=a['dv']>0;sv=a['sv']>0
            p1=a['presence1'];p2=a['presence2'];known=((p1==0)|(p1==1))&((p2==0)|(p2==1))
            joint=valid&dv&sv&known
            item=dict(r,cache_sha256=digest(r['cache']),pixels=int(valid.size),valid=int(valid.sum()),
                direction_valid=int((valid&dv).sum()),stable_valid=int((valid&sv).sum()),presence_both_known=int(known.sum()),joint_valid=int(joint.sum()),
                new_valid=int(((a['new']==1)&valid&dv).sum()),dem_valid=int(((a['dem']==1)&valid&dv).sum()),
                stable_positive=int(((a['stable']==1)&valid&sv).sum()),joint_state_counts=[int(((2*(p1==1)+(p2==1))==k)[joint].sum()) for k in range(4)])
            samples.append(item)
    result=dict(complete=True,manifest_sha256=digest(manifest),coverage=coverage,train_mask_samples=samples,
        validation_or_test_images_read=0,optimizer_updates=0,
        scope='Coverage of recent SN7/SECOND bounded trials only, not original parent training. Cache records and image pairs are not independent sites. Mask evidence uses8 deterministic TRAIN cache samples per source, not a full-population audit.',
        cautions=['SECOND/S2Looking missing occupancy cannot supervise stable directly.',
                  'BANDON directional placeholders must not become changed-building new/dem truth; use only supported masks.',
                  'BANDON validation requires the existing corrected labels, not original val cache encoding.',
                  'Coverage fractions do not establish representativeness or predict accuracy gain.'])
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),'utf8');shutil.copy2(__file__,OUT/'source.py')
    print(json.dumps(coverage))


if __name__=='__main__':main()
