"""TRAIN valid-fragment provenance before masking and crop; no model or label edits."""
import collections,functools,json,hashlib,shutil
from pathlib import Path
import numpy as np
from scipy import ndimage
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_fragment_origins_20261128_v1'

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@functools.lru_cache(maxsize=8)
def masks(path):
    with np.load(path) as z:
        raw=z['dem']==1;valid=z['dv']>0;presence=z['presence1']==1
    labels,n=ndimage.label(raw,np.ones((3,3)));sizes=np.bincount(labels.ravel())
    buildings,_=ndimage.label(presence,np.ones((3,3)));bsizes=np.bincount(buildings.ravel())
    return raw,valid,labels,sizes,buildings,bsizes

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'source.py')
    records=json.loads((ROOT/'work/temporal_sn7_1024_preparation_20261128_v1/WINDOWS.json').read_text('utf8'))
    expected=json.loads((ROOT/'work/temporal_recent_event_sizes_20261128_v1/source_train_fragments.json').read_text('utf8'))
    expected={(r['window'],r['component']):r for r in expected if r['task']=='dem'}
    hashes={};items=[]
    for i,r in enumerate(records):
        row,receipt=r['row'],r['receipt'];assert row['split']=='train'
        path=row['cache']
        if path not in hashes:hashes[path]=digest(path)
        assert hashes[path]==receipt['cache_sha256']
        raw,valid,labels,sizes,buildings,bsizes=masks(path);y,x=receipt['y'],receipt['x'];sl=np.s_[y:y+256,x:x+256]
        crop=raw[sl];mask=crop&valid[sl];frags,n=ndimage.label(mask,np.ones((3,3)))
        rawcrop,nraw=ndimage.label(crop,np.ones((3,3)));csizes=np.bincount(rawcrop.ravel())
        for k in range(1,n+1):
            f=frags==k;size=int(f.sum());old=expected[(i,k)];assert old['pixels']==size
            ids=np.unique(labels[sl][f]);assert len(ids)==1 and ids[0]>0;ident=int(ids[0])
            cids=np.unique(rawcrop[f]);assert len(cids)==1
            bids=np.unique(buildings[sl][f]);assert len(bids)==1 and bids[0]>0
            rawmask=labels==ident;cropmask=rawcrop==cids[0]
            descendants=np.unique(frags[cropmask]);descendants=descendants[descendants>0]
            rawsize=int(sizes[ident]);csize=int(csizes[cids[0]])
            items.append(dict(window=i,id=row['id'],aoi=receipt['aoi'],component=k,valid_pixels=size,raw_crop_pixels=csize,raw_cache_component_pixels=rawsize,
                before_presence_component_pixels=int(bsizes[bids[0]]),valid_descendants_in_crop=len(descendants),
                removed_by_mask_in_raw_crop=int((cropmask&~valid[sl]).sum()),crop_clipped=csize<rawsize,
                cache_edge_truncated_possible=bool(rawmask[0].any() or rawmask[-1].any() or rawmask[:,0].any() or rawmask[:,-1].any()),
                original_event_tp=old['tp'],native_correct=old['native_correct']))
    assert len(items)==len(expected)
    tiny=[r for r in items if r['valid_pixels']<=16]
    groups={}
    for key,predicate in [('all_tiny',lambda r:True),('raw_cache_le16',lambda r:r['raw_cache_component_pixels']<=16),('raw_cache_17to64',lambda r:16<r['raw_cache_component_pixels']<=64),('raw_cache_gt64',lambda r:r['raw_cache_component_pixels']>64),('crop_clipped',lambda r:r['crop_clipped']),('raw_component_split_by_mask',lambda r:r['valid_descendants_in_crop']>1),('cache_edge_possible',lambda r:r['cache_edge_truncated_possible'])]:
        group=[r for r in tiny if predicate(r)];groups[key]=dict(fragments=len(group),valid_pixels=sum(r['valid_pixels'] for r in group),tp=sum(r['original_event_tp'] for r in group),native_correct=sum(r['native_correct'] for r in group))
    assert groups['all_tiny']['fragments']==484 and groups['all_tiny']['valid_pixels']==1727
    assert all(digest(p)==v for p,v in hashes.items())
    result=dict(complete=True,groups=groups,cache_sha256=hashes,scope='All1024 fixed TRAIN crops; raw connected components are not original polygon identities or physical buildings. Cache-edge components may be truncated. Categories beyond raw-size bins overlap. GT and masks unchanged.',production_qualified=False)
    (OUT/'FRAGMENTS.json').write_text(json.dumps(items,indent=2),encoding='utf8');(OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(groups))

if __name__=='__main__':main()
