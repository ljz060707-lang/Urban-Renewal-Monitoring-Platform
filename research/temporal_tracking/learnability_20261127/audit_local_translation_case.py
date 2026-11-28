"""Spatial review of the dominant TRAIN translation case; original GT retained."""
import json,shutil
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from PIL import Image,ImageDraw
import train_translation_core as train
from audit_translation_margins import SPECS
m=train.m
OUT=m.ROOT/'work/temporal_local_translation_case_20261128_v1'

@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'source.py')
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
    records=json.loads(train.t.PREP.read_text('utf8'));r=records[325];row,receipt=r['row'],r['receipt']
    assert row['split']=='train' and receipt['aoi']=='L15-0586E-1127N_2345_3680_13'
    cache_sha=m.b.digest(row['cache']);assert cache_sha==receipt['cache_sha256']
    arrays=m.b.load_arrays(row);y,x=receipt['y'],receipt['x'];arrays={k:v[y:y+256,x:x+256] for k,v in arrays.items()}
    d=m.b.to_device(torch.utils.data.default_collate([m.e.recovery.slim_tensors(arrays,row)]))
    fullgt=((d['dem']>0)&(d['dv']>0))[0].cpu().numpy();gt=fullgt[16:240,16:240]
    dist=distance_transform_edt(fullgt)[16:240,16:240]
    rgb=[(d[k][0,:,16:240,16:240].cpu().numpy().transpose(1,2,0)*255).round().clip(0,255).astype('uint8') for k in ['a','b']]
    canvas=Image.new('RGB',(224*4,256*4),'white');draw=ImageDraw.Draw(canvas)
    def panel(img,col,row,label):
        canvas.paste(Image.fromarray(img),(col*224,row*256+28));draw.text((col*224+3,row*256+5),label,fill='black')
    panel(rgb[0],0,0,'T1 source month2018_07');panel(rgb[1],1,0,'T2 source month2018_09')
    overlay=rgb[0].copy();overlay[gt]=[255,220,0];panel(overlay,2,0,'Original valid demolition GT')
    gray=np.repeat((gt*255).astype('uint8')[...,None],3,axis=2);panel(gray,3,0,'GT mask; fixed224 center')
    model,opt,scaler=train.restore();del opt,scaler;results={};raw={}
    expected=json.loads((m.ROOT/'work/temporal_translation_margin_audit_20261128_v1/RESULTS.json').read_text('utf8'))
    for n,(arm,(folder,_)) in enumerate(SPECS.items(),1):
        path=m.ROOT/'work'/folder/'last.pth';sha=m.b.digest(path)
        ck=torch.load(path,map_location='cpu',weights_only=False)
        for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
        del ck;model.eval();before=m.tensor_digest(model);probs=[]
        for offset in [(0,0),(1,0)]:
            inputs,_=train.shifted_inputs(d,offset);dy,dx=offset
            with torch.autocast('cuda'):out=model(inputs['a'],inputs['b'])
            probs.append(out['dem'][0,16-dy:240-dy,16-dx:240-dx].float().sigmoid().cpu().numpy())
        p,q=probs;flip=((p>=.5)!=(q>=.5))&gt
        old=next(v for v in expected['summaries'][arm]['shifts'] if v['offset']==[1,0])
        assert int(flip.sum())==next(v for v in old['region_flips'] if v['aoi']==receipt['aoi'])['flips']
        strata={}
        for label,mask in [('boundary_le2',gt&(dist<=2)),('distance3to5',gt&(dist>2)&(dist<=5)),('interior_gt5',gt&(dist>5))]:
            strata[label]=dict(pixels=int(mask.sum()),flips=int((flip&mask).sum()),base_tp=int(((p>=.5)&mask).sum()),shift_tp=int(((q>=.5)&mask).sum()))
        results[arm]=dict(checkpoint_sha256=sha,strata=strata,flip_pixels=int(flip.sum()),positive_to_negative=int(((p>=.5)&(q<.5)&gt).sum()),negative_to_positive=int(((p<.5)&(q>=.5)&gt).sum()))
        for col,prob in enumerate(probs):panel(np.repeat((prob*255).round().astype('uint8')[...,None],3,axis=2),col,n,arm+(' probability base' if col==0 else ' probability dy1'))
        view=rgb[0].copy();view[gt]=[70,160,70];view[flip]=[255,0,0];panel(view,2,n,'GT green; flip red')
        error=rgb[1].copy();error[gt&(p>=.5)&(q<.5)]=[255,0,0];error[gt&(p<.5)&(q>=.5)]=[0,255,255];panel(error,3,n,'Lost red; gained cyan')
        raw[arm+'_base']=p;raw[arm+'_shift']=q
        assert m.tensor_digest(model)==before and m.b.digest(path)==sha
    assert m.b.digest(row['cache'])==cache_sha
    canvas.save(OUT/'panels.png');np.savez_compressed(OUT/'probabilities.npz',gt=gt,distance=dist,**raw)
    m.save(OUT/'RESULTS.json',dict(complete=True,row=row,receipt=receipt,metrics=results,cache_sha256=cache_sha,scope='Single selected TRAIN case. Distance from valid demolition mask boundary, not independently surveyed building boundary. Source monthly labels, not exact acquisition dates. No GT correction or optimizer update.',production_qualified=False))
    (OUT/'review.html').write_text('<meta charset="utf-8"><h1>Dominant TRAIN translation case</h1><p>Original images and valid GT; grayscale probability0 black to1 white. Red marks lost demolition after both dates move1pixel. No labels changed. Mask distance is not surveyed roof-edge distance.</p><img src="panels.png" width="896">',encoding='utf8')

if __name__=='__main__':main()
