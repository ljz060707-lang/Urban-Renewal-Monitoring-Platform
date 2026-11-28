"""Trace source object IDs around flagged events; never relabel automatically."""
from pathlib import Path
import importlib.util, json
from collections import Counter
import numpy as np
import rasterio
from rasterio.features import rasterize
from affine import Affine

spec=importlib.util.spec_from_file_location('review',Path(__file__).with_name('review_sn7.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
m=r.m


def ident(feature):
    return int(feature['properties'].get('Id',feature['properties'].get('id')))


def main():
    cases=json.loads((r.OUT/'CASES.json').read_text('utf8'))
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
    lookup={row['id']:row for row in rows if row['dataset']=='sn7' and row['split']=='validation'}
    results=[]
    for case in cases:
        if case['file'] not in ('new_fn.png','dem_fn.png'):continue
        row=lookup[case['id']];task=case['task'];label=Path(row['sources'][3 if task=='new' else 2])
        with rasterio.open(row['sources'][0]) as src:shape=(src.height,src.width)
        features=json.loads(label.read_text())['features']
        ids=rasterize([(f['geometry'],ident(f)+1) for f in features if f.get('geometry')],out_shape=shape,transform=Affine.identity(),fill=0,dtype='int32')
        y,x=map(int,row['id'].rsplit('_',2)[-2:]);q=case['quadrant'];y+=(q//2)*256;x+=(q%2)*256
        with np.load(row['cache']) as z:
            qy,qx=(q//2)*256,(q%2)*256
            valid=(z['valid'][qy:qy+256,qx:qx+256]>0)&(z['dv'][qy:qy+256,qx:qx+256]>0)
            event=(z[task][qy:qy+256,qx:qx+256]>0)&valid
        top=Counter(ids[y:y+256,x:x+256][event].tolist())
        objects=[]
        for encoded,count in top.most_common(3):
            if encoded==0:continue
            target=encoded-1;feature=next(f for f in features if ident(f)==target)
            fixed=rasterize([(feature['geometry'],1)],out_shape=shape,transform=Affine.identity(),fill=0,dtype='uint8')>0
            timeline=[]
            for path in sorted(label.parent.glob('*.geojson')):
                monthly=json.loads(path.read_text())['features']
                matches=[f for f in monthly if ident(f)==target]
                ip=label.parent.parent/'images_masked'/(path.name.replace('_Buildings.geojson','.tif'))
                with rasterio.open(ip) as src:
                    alpha=src.read(4) if src.count>=4 else np.ones(shape,'uint8')
                timeline.append(dict(month=path.name[15:22],id_present=bool(matches),
                    fixed_event_footprint_observable_fraction=float((alpha[fixed]>0).mean()),
                    label_features=len(monthly),source_label=str(path)))
            objects.append(dict(object_id=target,valid_event_pixels_in_window=count,monthly_sequence=timeline))
        results.append(dict(case=case['file'],id=row['id'],objects=objects,
            interpretation='ID existence and alpha visibility only; neither proves physical construction or demolition'))
    m.save(r.OUT/'OBJECT_TIMELINES.json',results)
    for item in results:
        print(item['case'])
        for obj in item['objects']:
            print(obj['object_id'],obj['valid_event_pixels_in_window'],[(x['month'],x['id_present'],round(x['fixed_event_footprint_observable_fraction'],2)) for x in obj['monthly_sequence']])


if __name__=='__main__':main()
