"""One preselected chain per TRAIN AOI: shared-middle cache and GT feasibility."""
import collections
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_train_triplet_cache_20261128_v1'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    source=ROOT/'work/temporal_train_sequence_inventory_20261128_v1/CHAINS.json'
    groups=collections.defaultdict(list)
    for chain in json.loads(source.read_text('utf8')):groups[chain['aoi']].append(chain)
    chosen=[min(items,key=lambda v:hashlib.sha256((v['left_id']+'|'+v['right_id']).encode()).hexdigest()) for aoi,items in sorted(groups.items())]
    assert len(chosen)==32
    rows={r['id']:r for r in json.loads((ROOT/'work/temporal_20261125/manifest.json').read_text('utf8')) if r['dataset']=='sn7' and r['split']=='train'}
    OUT.mkdir(exist_ok=False);(OUT/'SELECTION.json').write_text(json.dumps(chosen,indent=2),'utf8')
    details=[];hashes={}
    for chain in chosen:
        left,right=[rows[chain[key]] for key in ['left_id','right_id']]
        for row in [left,right]:hashes[row['cache']]=digest(row['cache'])
        with np.load(left['cache']) as a,np.load(right['cache']) as b:
            p0,p1,p1b,p2=a['presence1'],a['presence2'],b['presence1'],b['presence2']
            known=lambda p:(p==0)|(p==1)
            shared=known(p1)&known(p1b)
            valid=known(p0)&shared&known(p2)&(p1==p1b)
            sequences={format(i,'03b'):int((valid&(p0==((i>>2)&1))&(p1==((i>>1)&1))&(p2==(i&1))).sum()) for i in range(8)}
            details.append(dict(aoi=chain['aoi'],months=chain['months'],left_id=left['id'],right_id=right['id'],middle_rgb_mismatch_pixels=int(np.any(a['b']!=b['a'],axis=-1).sum()),middle_known_overlap=int(shared.sum()),middle_presence_disagreement=int((shared&(p1!=p1b)).sum()),middle_known_mask_disagreement=int((known(p1)!=known(p1b)).sum()),three_date_known_pixels=int(valid.sum()),presence_sequence_counts=sequences))
    assert all(digest(path)==value for path,value in hashes.items())
    result=dict(complete=True,details=details,source_sha256=digest(source),cache_sha256=hashes,all_middle_rgb_equal=all(r['middle_rgb_mismatch_pixels']==0 for r in details),all_shared_known_middle_presence_equal=all(r['middle_presence_disagreement']==0 for r in details),three_date_sequence_counts={k:sum(r['presence_sequence_counts'][k] for r in details) for k in details[0]['presence_sequence_counts']},source_unchanged=True,optimizer_updates=0,scope='32 preselected TRAIN512 tiles, one per AOI. Pixel occupancy sequences are not independent buildings or identity events;010/101 may reflect real or annotation changes and must not be relabeled. Pair-valid masks still required for any directional training. No validation or Test images read.')
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),'utf8')
    print(json.dumps({k:result[k] for k in ['all_middle_rgb_equal','all_shared_known_middle_presence_equal','three_date_sequence_counts']}))


if __name__=='__main__':main()
