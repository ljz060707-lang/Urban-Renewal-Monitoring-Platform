"""Replay source rasterization for the two selected validation error windows."""
from pathlib import Path
import importlib.util, json, re
import cv2
import numpy as np
import rasterio
from rasterio.features import rasterize
from affine import Affine

spec=importlib.util.spec_from_file_location('review',Path(__file__).with_name('review_sn7.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
m=r.m


def main():
    cases=json.loads((r.OUT/'CASES.json').read_text('utf8'))
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
    lookup={x['id']:x for x in rows if x['dataset']=='sn7' and x['split']=='validation'}
    result=[]
    for case in cases:
        if case['file'] not in ('new_fn.png','dem_fn.png'):continue
        row=lookup[case['id']];ip1,ip2,lp1,lp2=map(Path,row['sources'])
        images=[];ids=[]
        for ip,lp in ((ip1,lp1),(ip2,lp2)):
            with rasterio.open(ip) as ds:im=ds.read()
            features=json.loads(lp.read_text())['features']
            shapes=[(f['geometry'],int(f['properties'].get('Id',f['properties'].get('id')))+1) for f in features if f.get('geometry')]
            labels=rasterize(shapes,out_shape=im.shape[1:],transform=Affine.identity(),fill=0,dtype='int32')
            images.append(im);ids.append(labels)
        i1,i2=ids;p1=i1>0;p2=i2>0
        v=(images[0][3]>0)&(images[1][3]>0)
        kernel=np.ones((3,3),'uint8')
        edge=np.zeros_like(v)
        for p in (p1,p2):edge|=cv2.dilate(p.astype('uint8'),kernel)!=cv2.erode(p.astype('uint8'),kernel)
        valid=v&~edge&(~(p1&p2)|(i1==i2))
        arrays=dict(a=images[0][:3].transpose(1,2,0),b=images[1][:3].transpose(1,2,0),new=~p1&p2,dem=p1&~p2,valid=valid,dv=valid)
        y,x=map(int,row['id'].rsplit('_',2)[-2:]);diff={}
        with np.load(row['cache']) as z:
            for key,value in arrays.items():
                h,w=z[key].shape[:2]
                diff[key]=int(np.count_nonzero(value[y:y+h,x:x+w]!=z[key]))
        assert not any(diff.values()),diff
        result.append(dict(id=row['id'],case=case['file'],source_mismatch_counts=diff,
            source_hashes={str(p):m.b.digest(p) for p in (ip1,ip2,lp1,lp2)},
            interpretation='cache matches source imagery and source-label rasterization; physical event validity unresolved'))
    m.save(r.OUT/'SOURCE_REPLAY.json',result)
    print(json.dumps(result,ensure_ascii=True))


if __name__=='__main__':main()
