"""Rebuild selected TRAIN caches from source imagery and pixel-space GeoJSON."""
from pathlib import Path
import hashlib
import json
import numpy as np
import cv2
import rasterio
from rasterio.features import rasterize
from affine import Affine

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_train_dem_local_20261128_v1'


def main():
    cases=json.loads((OUT/'CASES.json').read_text('utf8'))
    manifest={r['id']:r for r in json.loads((ROOT/'work/temporal_20261125/manifest.json').read_text('utf8'))}
    results=[]
    for case in cases:
        row=manifest[case['id']];assert row['split']=='train'
        paths=[Path(p) for p in row['sources']];images=[];ids=[];valid=[]
        for ip,lp in zip(paths[:2],paths[2:]):
            with rasterio.open(ip) as src:im=src.read()
            shapes=[]
            for f in json.loads(lp.read_text('utf8'))['features']:
                ident=f['properties'].get('Id',f['properties'].get('id'));assert ident is not None
                if f.get('geometry'):shapes.append((f['geometry'],int(ident)+1))
            idmap=rasterize(shapes,out_shape=im.shape[1:],transform=Affine.identity(),fill=0,dtype='int32') if shapes else np.zeros(im.shape[1:],np.int32)
            images.append(im[:3].transpose(1,2,0));ids.append(idmap);valid.append(im[3]>0 if len(im)>3 else np.ones(im.shape[1:],bool))
        p1,p2=ids[0]>0,ids[1]>0;v=valid[0]&valid[1]
        kernel=np.ones((3,3),np.uint8)
        edge=np.zeros(p1.shape,bool)
        for p in [p1,p2]:edge|=cv2.dilate(p.astype('uint8'),kernel)!=cv2.erode(p.astype('uint8'),kernel)
        dv=v&~edge&(~(p1&p2)|(ids[0]==ids[1]))
        arrays=dict(a=images[0],b=images[1],presence1=np.where(v,p1,255).astype('uint8'),presence2=np.where(v,p2,255).astype('uint8'),dem=(p1&~p2).astype('uint8'),dv=dv.astype('uint8'))
        y,x=map(int,row['id'].rsplit('_',2)[1:]);mismatches={}
        with np.load(row['cache']) as cache:
            for k,a in arrays.items():mismatches[k]=int(np.count_nonzero(cache[k]!=a[y:y+512,x:x+512]))
            identical=bool(np.array_equal(cache['a'],cache['b']))
        results.append(dict(id=row['id'],mismatch_elements=mismatches,images_identical=identical,
            source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
        print(row['id'],mismatches,flush=True)
    passed=all(not any(r['mismatch_elements'].values()) for r in results)
    (OUT/'SOURCE_REPLAY.json').write_text(json.dumps(dict(passed=passed,results=results,gt_changed=False,
        scope='Source-to-cache consistency only; does not verify physical demolition or label completeness.'),indent=2),encoding='utf8')
    (OUT/'source_replay.py').write_bytes(Path(__file__).read_bytes())
    assert passed


if __name__=='__main__':main()
