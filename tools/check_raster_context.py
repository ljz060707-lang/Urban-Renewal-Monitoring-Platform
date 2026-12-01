"""Compare retained roof predictions across context scales; no promotion."""
import argparse,json
from pathlib import Path
import cv2
import numpy as np
import rasterio
from PIL import Image,ImageDraw
from urban_monitor.submeter.raster_inference import RetainedModels,source_blocks


def main():
    p=argparse.ArgumentParser();p.add_argument('--models',required=True);p.add_argument('--inputs',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.inputs);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    m=RetainedModels(a.models,batch=64,load_facade=False);records=[]
    for item in json.loads((root/'PILOTS.json').read_text()):
        with rasterio.open(root/item['path']) as d:rgb=d.read([1,2,3]).transpose(1,2,0)
        h,w=rgb.shape[:2];predictions={}
        for scale in (1,.5,.25):
            small=cv2.resize(rgb,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
            b=next(source_blocks(small.shape[1],small.shape[0],2048))
            q=m.roof_context(small,b)[0]
            predictions[str(scale)]=cv2.resize(q,(w,h),interpolation=cv2.INTER_LINEAR)
        canvas=Image.new('RGB',(2048,1054),'white');draw=ImageDraw.Draw(canvas)
        views=[('Source',rgb)]+[(f'B0 context {s}',np.where((q>.5)[...,None],rgb*.45+[30,170,50],rgb)) for s,q in predictions.items()]
        for i,(label,img) in enumerate(views):
            img=Image.fromarray(np.clip(img,0,255).astype('uint8'));canvas.paste(img.resize((512,512)),(i*512,30));canvas.paste(img.crop((256,256,768,768)),(i*512,542));draw.text((i*512+8,8),label,fill='black')
        name=Path(item['path']).stem;canvas.save(out/(name+'.jpg'),quality=90)
        np.savez_compressed(out/(name+'.npz'),**predictions)
        r=dict(**item,pixels={s:int((q>.5).sum()) for s,q in predictions.items()});records.append(r);print(json.dumps(r),flush=True)
    (out/'CONTEXT_DIAGNOSTIC.json').write_text(json.dumps(dict(records=records,promoted=False,gt_used=False),indent=2))


if __name__=='__main__':main()
