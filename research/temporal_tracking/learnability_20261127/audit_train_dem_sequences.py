"""TRAIN-only source-ID audit of every fixed-window valid demolition fragment."""
import collections
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from scipy import ndimage
import rasterio
from rasterio.features import rasterize
from affine import Affine

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'work/temporal_train_dem_regions_20261128_v1'
OUT=ROOT/'work/temporal_train_dem_sequences_20261128_v1'


def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf8')


def main():
    OUT.mkdir(exist_ok=False)
    windows=json.loads((BASE/'WINDOWS.json').read_text('utf8'))
    previous=json.loads((BASE/'COMPONENTS.json').read_text('utf8'))
    manifest={r['id']:r for r in json.loads((ROOT/'work/temporal_20261125/manifest.json').read_text('utf8'))}
    old=collections.defaultdict(list)
    for c in previous:old[c['id']].append(c)
    byregion=collections.defaultdict(list)
    for w in windows:
        if w['id'] in old:byregion[w['aoi']].append(w)
    results=[];hashes={}
    for region,ws in sorted(byregion.items()):
        objects=[]
        for w in ws:
            row=manifest[w['id']];assert row['split']=='train'
            receipt=w['receipt'];path=Path(receipt['cache'])
            assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['cache_sha256']
            with np.load(path) as data:
                y,x=receipt['y'],receipt['x'];gt=(data['dem'][y:y+256,x:x+256]==1)&(data['dv'][y:y+256,x:x+256]>0)
            cc,n=ndimage.label(gt,np.ones((3,3)));assert n==len(old[w['id']])
            cy,cx=map(int,w['id'].rsplit('_',2)[1:])
            for k,c in enumerate(old[w['id']],1):
                yy,xx=np.where(cc==k);assert len(yy)==c['pixels']
                objects.append(dict(meta=dict(c,component_index=k,t1=Path(row['sources'][2]).name[15:22],t2=Path(row['sources'][3]).name[15:22]),
                    yy=yy+cy+y,xx=xx+cx+x,months=[]))
        folder=Path(manifest[ws[0]['id']]['sources'][2]).parent
        allids={}
        for lp in sorted(folder.glob('*.geojson')):
            fs=json.loads(lp.read_text('utf8'))['features'];shapes=[];present=set()
            for f in fs:
                ident=int(f['properties'].get('Id',f['properties'].get('id')));present.add(ident)
                if f.get('geometry'):shapes.append((f['geometry'],ident+1))
            month=lp.name[15:22];allids[month]=present
            ip=folder.parent/'images_masked'/lp.name.replace('_Buildings.geojson','.tif')
            with rasterio.open(ip) as src:
                shape=(src.height,src.width);valid=src.read(4)>0 if src.count>3 else np.ones(shape,bool)
            ids=rasterize(shapes,out_shape=shape,transform=Affine.identity(),fill=0,dtype='int32') if shapes else np.zeros(shape,np.int32)
            hashes[str(lp)]=hashlib.sha256(lp.read_bytes()).hexdigest()
            for obj in objects:
                y,x=obj['yy'],obj['xx'];values=ids[y,x];unique,counts=np.unique(values,return_counts=True)
                obj['months'].append(dict(month=month,observable_pixels=int(valid[y,x].sum()),
                    overlap_id_pixels={str(int(i-1)):int(n) for i,n in zip(unique,counts) if i>0}))
        for obj in objects:
            r=obj['meta'];months=obj['months'];before=next(v for v in months if v['month']==r['t1'])
            targetids=[int(i) for i in before['overlap_id_pixels']]
            assert sum(before['overlap_id_pixels'].values())==r['pixels'] and targetids
            at2=next(v for v in months if v['month']==r['t2']);assert not at2['overlap_id_pixels']
            later=[v for v in months if v['month']>r['t2']]
            for v in months:
                v['target_ids_present_anywhere']=[i for i in targetids if i in allids[v['month']]]
            returns=[v['month'] for v in later if v['target_ids_present_anywhere']]
            overlap=[v['month'] for v in later if v['overlap_id_pixels']]
            fully=[v for v in later if v['observable_pixels']==r['pixels']]
            status=('NO_FOLLOWUP' if not later else 'SAME_ID_RETURNS' if returns else
                    'SPATIAL_LABEL_RETURNS' if overlap else 'NO_FULLY_OBSERVABLE_FOLLOWUP' if not fully else 'NO_LABEL_RETURN_OBSERVED')
            results.append(dict(r,target_ids=targetids,months=months,status=status,same_id_return_months=returns,
                spatial_return_months=overlap,followup_months=len(later),fully_observable_followup_months=len(fully)))
        save('STATUS.json',dict(stage='auditing',completed_aois=len({r['aoi'] for r in results}),total_aois=len(byregion),updated=time.time()))
        save('COMPONENTS.json',results);print(region,len(results),flush=True)
    assert len(results)==len(previous)
    assert sum(r['pixels'] for r in results)==sum(r['pixels'] for r in previous)==11116
    assert sum(r['tp'] for r in results)==sum(r['tp'] for r in previous)
    groups={}
    for axis in ['status','size_bin']:
        groups[axis]={}
        for key in sorted({r[axis] for r in results}):
            rows=[r for r in results if r[axis]==key];pixels=sum(r['pixels'] for r in rows);tp=sum(r['tp'] for r in rows)
            groups[axis][key]=dict(fragments=len(rows),aois=len({r['aoi'] for r in rows}),pixels=pixels,tp=tp,fn=pixels-tp,
                pixel_recall=tp/pixels,fragments_with_any_tp=sum(r['tp']>0 for r in rows))
    save('RESULTS.json',dict(complete=True,components=len(results),windows=len(old),aois=len(byregion),groups=groups,
        exact_component_support_and_tp_replay=True,gt_changed=False,validation_images_read=0,test_images_read=0,
        scope='Correlated valid GT fragments from fixed TRAIN windows, not independent buildings. Source ID and spatial return are descriptive labels, not verified physical events. No future-month inference inputs.',production_qualified=False))
    save('SOURCE_LABEL_SHA256.json',hashes);save('STATUS.json',dict(stage='complete',updated=time.time()))
    (OUT/'source.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(groups),flush=True)


if __name__=='__main__':main()
