"""Trace source IDs and fixed-footprint occupancy for selected TRAIN misses."""
import hashlib
import html
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from affine import Affine
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[3]
LOCAL=ROOT/'work/temporal_train_dem_local_20261128_v1'
OUT=ROOT/'work/temporal_dem_id_sequences_20261128_v1'


def features(path):
    fs=json.loads(path.read_text('utf8'))['features']
    return [(f['geometry'],int(f['properties'].get('Id',f['properties'].get('id')))) for f in fs if f.get('geometry')]


def draw_ids(fs,shape,transform):
    return rasterize([(g,i+1) for g,i in fs],out_shape=shape,transform=transform,fill=0,dtype='int32') if fs else np.zeros(shape,np.int32)


def main():
    OUT.mkdir(exist_ok=False)
    assert json.loads((LOCAL/'SOURCE_REPLAY.json').read_text('utf8'))['passed']
    cases=json.loads((LOCAL/'CASES.json').read_text('utf8'))
    manifest={r['id']:r for r in json.loads((ROOT/'work/temporal_20261125/manifest.json').read_text('utf8'))}
    results=[];sources={}
    for case in cases:
        row=manifest[case['id']];assert row['split']=='train'
        lp1,lp2=map(Path,row['sources'][2:]);folder=lp1.parent
        cy,cx=map(int,row['id'].rsplit('_',2)[1:]);receipt=case['receipt']
        x0=cx+receipt['x'];y0=cy+receipt['y']
        with np.load(row['cache']) as data:
            y,x=receipt['y'],receipt['x'];g=(data['dem'][y:y+256,x:x+256]==1)&(data['dv'][y:y+256,x:x+256]>0)
        cc,_=ndimage.label(g,np.ones((3,3)));sizes=np.bincount(cc.ravel());sizes[0]=0;target=cc==sizes.argmax()
        initial=draw_ids(features(lp1),(256,256),Affine.translation(x0,y0))
        target_ids=np.unique(initial[target]);assert np.all(target_ids>0)
        target_ids=[int(v-1) for v in target_ids]
        months=[];tiles=[];labelpaths=sorted(folder.glob('*.geojson'))
        t1=labelpaths.index(lp1);t2=labelpaths.index(lp2)
        selected_indices=set(range(max(0,t1-1),min(len(labelpaths),t2+3)))
        localx,localy,_,_=case['local_box_xywh']
        for index,lp in enumerate(labelpaths):
            fs=features(lp);ids=draw_ids(fs,(256,256),Affine.translation(x0,y0))
            ip=folder.parent/'images_masked'/(lp.name.replace('_Buildings.geojson','.tif'))
            with rasterio.open(ip) as src:
                im=src.read(window=Window(x0,y0,256,256))
            assert im.shape[1:]==(256,256)
            observable=im[3]>0 if len(im)>3 else np.ones((256,256),bool)
            present={i for _,i in fs}
            overlap_ids=np.unique(ids[target]);overlap_ids=[int(v-1) for v in overlap_ids if v>0]
            month=lp.name[15:22]
            months.append(dict(month=month,source_label=str(lp),source_image=str(ip),
                target_ids_present_anywhere=[i for i in target_ids if i in present],
                footprint_pixels=int(target.sum()),observable_pixels=int(observable[target].sum()),
                any_label_pixels=int(((ids>0)&target).sum()),
                same_id_pixels=int((np.isin(ids,[i+1 for i in target_ids])&target).sum()),overlap_ids=overlap_ids))
            sources[str(lp)]=hashlib.sha256(lp.read_bytes()).hexdigest()
            if index in selected_indices:
                image=im[:3].transpose(1,2,0).copy();edge=target&~ndimage.binary_erosion(target)
                image[edge]=[255,0,0]
                image=image[localy:localy+64,localx:localx+64]
                tiles.append((month,Image.fromarray(image).resize((256,256),Image.Resampling.NEAREST)))
        same_id_return=[v['month'] for v in months[t2+1:] if v['target_ids_present_anywhere']]
        overlap_return=[v['month'] for v in months[t2+1:] if v['any_label_pixels']>0]
        canvas=Image.new('RGB',(len(tiles)*256,286),'white');draw=ImageDraw.Draw(canvas)
        for i,(month,tile) in enumerate(tiles):
            canvas.paste(tile,(i*256,30));draw.text((i*256+3,15),month,fill='black')
        draw.text((3,1),case['aoi']+' red=original valid GT fragment boundary',fill='black')
        filename=case['aoi']+'.png';canvas.save(OUT/filename)
        record=dict(aoi=case['aoi'],id=case['id'],target_ids=target_ids,t1=months[t1]['month'],t2=months[t2]['month'],
            target_pixels=int(target.sum()),months=months,same_id_return_months=same_id_return,
            spatial_label_return_months=overlap_return,followup_months=len(months)-t2-1,file=filename)
        results.append(record);(OUT/'CASES.json').write_text(json.dumps(results,indent=2),encoding='utf8')
        print(case['aoi'],'same_id_returns',same_id_return,'spatial_returns',overlap_return,flush=True)
    body='<meta charset="utf-8"><h1>TRAIN source-ID sequence review</h1><p>Red outlines the original valid demolition fragment. Native monthly images, no alignment or GT edits. Label disappearance/reappearance alone does not prove demolition or reconstruction; month-level dates only.</p>'
    for r in results:
        body+='<h2>'+r['aoi']+'</h2><p>'+html.escape(json.dumps({k:v for k,v in r.items() if k not in ['months','file']}))+'</p><img src="'+r['file']+'"><pre>'+html.escape(json.dumps(r['months'],indent=2))+'</pre>'
    (OUT/'review.html').write_text(body,encoding='utf8')
    (OUT/'SOURCE_LABEL_SHA256.json').write_text(json.dumps(sources,indent=2),encoding='utf8')
    (OUT/'RESULTS.json').write_text(json.dumps(dict(complete=True,cases=len(results),cases_with_same_id_return=sum(bool(r['same_id_return_months']) for r in results),
        cases_with_spatial_label_return=sum(bool(r['spatial_label_return_months']) for r in results),
        cases_without_followup=sum(r['followup_months']==0 for r in results),gt_changed=False,production_qualified=False),indent=2),encoding='utf8')
    (OUT/'source.py').write_bytes(Path(__file__).read_bytes())


if __name__=='__main__':main()
