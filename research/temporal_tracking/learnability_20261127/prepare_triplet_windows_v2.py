"""One label-independent shared crop per verified TRAIN tile chain."""
import hashlib
import json
import numpy as np
import train_bandon_joint as run

m=run.m
OUT=m.ROOT/'work/temporal_triplet_windows_20261128_v2'


def valid(d):
    p,q=d['presence1'],d['presence2']
    return ((p==0)|(p==1))&((q==0)|(q==1))&(d['valid']>0)&(d['dv']>0)&(d['sv']>0)


def main():
    checked=json.loads((m.ROOT/'work/temporal_train_triplet_cache_full_20261128_v1/RESULTS.json').read_text('utf8'))
    assert checked['complete'] and checked['all_middle_rgb_equal'] and checked['all_shared_known_middle_presence_equal']
    chains=json.loads((m.ROOT/'work/temporal_train_sequence_inventory_20261128_v1/CHAINS.json').read_text('utf8'))
    rows={r['id']:r for r in json.loads((m.b.OLD/'manifest.json').read_text('utf8')) if r['dataset']=='sn7' and r['split']=='train'}
    OUT.mkdir(exist_ok=False);records=[];totals={format(i,'03b'):0 for i in range(8)};nonempty=0
    for chain in chains:
        digest=hashlib.sha256((chain['left_id']+'|'+chain['right_id']+'crop').encode()).digest()
        y=int.from_bytes(digest[:4],'big')%257;x=int.from_bytes(digest[4:8],'big')%257
        left,right=rows[chain['left_id']],rows[chain['right_id']]
        arrays=[]
        for row in [left,right]:
            assert m.b.digest(row['cache'])==checked['cache_sha256'][row['cache']]
            arrays.append(m.b.load_arrays(row))
        original_y,original_x=y,x
        height=min(v.shape[0] for d in arrays for v in d.values());width=min(v.shape[1] for d in arrays for v in d.values())
        assert height>=256 and width>=256
        y=min(y,height-256);x=min(x,width-256)
        arrays=[{k:v[y:y+256,x:x+256] for k,v in d.items()} for d in arrays]
        assert all(v.shape[:2]==(256,256) for d in arrays for v in d.values())
        a,b=arrays;assert np.array_equal(a['b'],b['a'])
        mask=valid(a)&valid(b)&(a['presence2']==b['presence1'])
        p0,p1,p2=a['presence1'],a['presence2'],b['presence2']
        counts={format(i,'03b'):int((mask&(p0==((i>>2)&1))&(p1==((i>>1)&1))&(p2==(i&1))).sum()) for i in range(8)}
        for key,value in counts.items():totals[key]+=value
        nonempty+=bool(mask.any())
        records.append(dict(aoi=chain['aoi'],months=chain['months'],left=left,right=right,receipt=dict(y=y,x=x,original_y=original_y,original_x=original_x,height=height,width=width,left_cache_sha256=checked['cache_sha256'][left['cache']],right_cache_sha256=checked['cache_sha256'][right['cache']]),valid_shared_pixels=int(mask.sum()),sequence_counts=counts))
    assert len(records)==1392
    m.save(OUT/'WINDOWS.json',records)
    m.save(OUT/'RESULTS.json',dict(complete=True,windows=len(records),nonempty_shared_windows=nonempty,sequence_counts=totals,loader_sha256=m.b.digest(m.b.__file__),source_inventory_sha256=m.b.digest(m.ROOT/'work/temporal_train_sequence_inventory_20261128_v1/CHAINS.json'),selection='Original hash crop clamped only if outside common actual image/label bounds; all tensors verified256x256; no label-based selection',corrected_boundary_windows=sum(v['receipt']['y']!=v['receipt']['original_y'] or v['receipt']['x']!=v['receipt']['original_x'] for v in records),all_tensor_crops_256=True,scope='Matched triplet exposure preparation only, not training or validation results. Every original interval GT mask retained; overlap means counts are not independent samples.'))
    print(json.dumps(dict(windows=len(records),nonempty_shared_windows=nonempty,sequence_counts=totals)))


if __name__=='__main__':main()
