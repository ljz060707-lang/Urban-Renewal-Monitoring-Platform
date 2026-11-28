"""Nearest-neighbor local review of TRAIN label transitions, without changing GT."""
import hashlib
import html
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'work/temporal_train_dem_regions_20261128_v1'
OUT=ROOT/'work/temporal_train_dem_local_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False)
    cases=json.loads((SOURCE/'CASES.json').read_text('utf8'));results=[]
    for case in cases:
        receipt=case['receipt'];path=Path(receipt['cache'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['cache_sha256']
        with np.load(path) as data:
            y,x=receipt['y'],receipt['x'];a={k:data[k][y:y+256,x:x+256].copy() for k in data.files}
        valid=(a['dem']==1)&(a['dv']>0)
        labels,n=ndimage.label(valid,np.ones((3,3)));assert n
        sizes=np.bincount(labels.ravel());sizes[0]=0;selected=labels==int(sizes.argmax())
        yy,xx=np.where(selected);cy=int((yy.min()+yy.max())//2);cx=int((xx.min()+xx.max())//2)
        # Fixed 64-pixel context; do not resize images before selecting labels.
        top=max(0,min(192,cy-32));left=max(0,min(192,cx-32))
        raw=(a['presence1']==1)&(a['presence2']==0)
        rawlabels,_=ndimage.label(raw,np.ones((3,3)))
        touched=np.unique(rawlabels[selected]);touched=touched[touched>0]
        connected=np.isin(rawlabels,touched) if len(touched) else np.zeros_like(raw)
        assert np.all(raw[selected])
        before=a['a'].copy();after=a['b'].copy()
        overlay=before.copy();overlay[raw]=[255,165,0];overlay[valid]=[255,255,0]
        masks=[]
        for key in ['presence1','presence2']:
            rgb=np.zeros_like(before);rgb[a[key]==1]=[255,255,255];rgb[a[key]==255]=[160,0,160];masks.append(rgb)
        direction=np.zeros_like(before);direction[a['dv']>0]=[80,80,80];direction[raw]=[255,165,0];direction[valid]=[255,255,0]
        tiles=[before,after,*masks,overlay,direction]
        names=['T1 raw','T2 raw','Presence T1','Presence T2','Orange raw / yellow valid','Direction valid gray']
        canvas=Image.new('RGB',(1536,290),'white');draw=ImageDraw.Draw(canvas)
        for i,(tile,name) in enumerate(zip(tiles,names)):
            patch=Image.fromarray(tile[top:top+64,left:left+64]).resize((256,256),Image.Resampling.NEAREST)
            canvas.paste(patch,(i*256,34));draw.text((i*256+3,18),name,fill='black')
        draw.text((3,2),case['aoi']+' 64x64 source pixels, 4x nearest-neighbor',fill='black')
        filename=case['aoi']+'.png';canvas.save(OUT/filename)
        results.append(dict(aoi=case['aoi'],id=case['id'],receipt=receipt,file=filename,
            local_box_xywh=[left,top,64,64],selected_valid_fragment_pixels=int(selected.sum()),
            selected_fragment_bbox_hw=[int(yy.max()-yy.min()+1),int(xx.max()-xx.min()+1)],
            connected_native_transition_pixels=int(connected.sum()),connected_retained_pixels=int((connected&valid).sum()),
            raw_transition_window_pixels=int(raw.sum()),valid_transition_window_pixels=int(valid.sum()),
            connected_transition_touches_crop_border=bool(connected[0].any() or connected[-1].any() or connected[:,0].any() or connected[:,-1].any())))
    (OUT/'CASES.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    body='<meta charset="utf-8"><h1>Local TRAIN demolition review</h1><p>64x64 source-pixel context enlarged 4x using nearest neighbor. White=presence; purple=unknown. Orange=native 1-to-0 label transition, yellow=original valid demolition supervision. Native transition is not verified physical demolition. No GT edits.</p>'
    for r in results:body+='<p>'+html.escape(json.dumps({k:v for k,v in r.items() if k!='receipt'}))+'</p><img width="1536" src="'+r['file']+'">'
    (OUT/'review.html').write_text(body,encoding='utf8')
    (OUT/'source.py').write_bytes(Path(__file__).read_bytes())
    (OUT/'RESULTS.json').write_text(json.dumps(dict(complete=True,cases=len(results),gt_changed=False,selection='Largest valid fragment in previously selected maximum-support window per zero-TP TRAIN AOI; not a population estimate.',production_qualified=False),indent=2),encoding='utf8')
    print(json.dumps([{k:v for k,v in r.items() if k not in ['receipt','file','id']} for r in results],indent=2))


if __name__=='__main__':main()
