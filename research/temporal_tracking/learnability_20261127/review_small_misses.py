"""Deterministic TRAIN-only visual review of persistent tiny demolition misses."""
import json
import shutil
import numpy as np
import torch
from scipy import ndimage
from PIL import Image, ImageDraw
import train_subpixel_feature as run

m=run.m
OUT=m.ROOT/'work/temporal_small_miss_review_20261128_v1'

@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    shutil.copy2(__file__,OUT/'source.py')
    run.base.safe_json.install(m)
    torch.set_num_threads(2)
    torch.backends.cudnn.enabled=False
    torch.backends.cuda.matmul.allow_tf32=False
    src=m.ROOT/'work/temporal_subpixel_event_sizes_20261128_v1'
    evidence={}
    def read(p):
        evidence[str(p)]=m.b.digest(p)
        return json.loads(p.read_text('utf8'))
    audit=read(m.ROOT/'work/temporal_subpixel_feature_audit_20261128_v1/RESULTS.json')
    assert audit['both_endpoint_replays_exact']
    control=read(src/'control_train_fragments.json')
    candidate=read(src/'subpixel_train_fragments.json')
    key=lambda r:(r['window'],r['task'],r['component'])
    candidates={key(r):r for r in candidate}
    pool=[r for r in control if r['task']=='dem' and r['pixels']<=16 and r['tp']==0 and candidates[key(r)]['tp']==0]
    selected=[];seen=set()
    for r in sorted(pool,key=lambda r:(-r['pixels'],r['window'],r['component'])):
        if r['aoi'] not in seen:
            selected.append(r);seen.add(r['aoi'])
        if len(selected)==6:break
    records=read(run.t.PREP)
    polygons=read(m.ROOT/'work/temporal_fragment_polygons_20261128_v1/FRAGMENTS.json')
    polygon_index={(r['window'],r['component']):r for r in polygons}
    canvas=Image.new('RGB',(6*256,len(selected)*288),'white');draw=ImageDraw.Draw(canvas)
    prepared=[];raw={};results=[]
    def panel(arr,row,col,title):
        im=Image.fromarray(arr).resize((256,256),Image.Resampling.NEAREST)
        canvas.paste(im,(col*256,row*288+32))
        draw.text((col*256+3,row*288+4),title,fill='black')
    for i,f in enumerate(selected):
        record=records[f['window']];row,receipt=record['row'],record['receipt']
        assert row['split']=='train' and row['id']==f['id']
        assert m.b.digest(row['cache'])==receipt['cache_sha256']
        evidence[row['cache']]=receipt['cache_sha256']
        arrays=m.b.load_arrays(row);y,x=receipt['y'],receipt['x']
        arrays={k:v[y:y+256,x:x+256] for k,v in arrays.items()}
        data=m.b.to_device(torch.utils.data.default_collate([m.e.recovery.slim_tensors(arrays,row)]))
        gt=((data['dem']>0)&(data['dv']>0))[0].cpu().numpy()
        labels,_=ndimage.label(gt,np.ones((3,3)))
        mask=labels==f['component'];assert int(mask.sum())==f['pixels']
        yy,xx=np.where(mask);cy=int(np.clip(round(yy.mean())-32,0,192));cx=int(np.clip(round(xx.mean())-32,0,192))
        sl=np.s_[cy:cy+64,cx:cx+64]
        rgb=[(data[k][0].cpu().numpy().transpose(1,2,0)*255).round().clip(0,255).astype('uint8') for k in ['a','b']]
        for j in range(2):panel(rgb[j][sl],i,j,f'{i}: T{j+1} original 64px crop')
        overlay=rgb[0].copy();overlay[gt]=[255,220,0];overlay[mask]=[255,0,255]
        panel(overlay[sl],i,2,'GT yellow; selected magenta')
        native=np.zeros((256,256,3),np.uint8)
        p1=data['presence1'][0].cpu().numpy();p2=data['presence2'][0].cpu().numpy()
        native[(p1==1)&(p2==1)]=[180,180,180]
        native[(p1==1)&(p2==0)]=[255,0,0]
        native[(p1==0)&(p2==1)]=[0,255,255]
        panel(native[sl],i,3,'Native GT: dem red; new cyan')
        prepared.append((data,mask,sl))
        results.append(dict(fragment=f,crop64=dict(y=cy,x=cx),source=polygon_index[(f['window'],f['component'])],models={}))
        raw[f'case{i}_rgb1']=rgb[0];raw[f'case{i}_rgb2']=rgb[1];raw[f'case{i}_mask']=mask
    for col,arm in enumerate(['control','subpixel'],4):
        model,opt,scaler=run.probe.restore(arm=='subpixel');del opt,scaler
        path=m.ROOT/'work/temporal_subpixel_feature_20261128_v1'/arm/'last.pth'
        sha=m.b.digest(path);assert sha==audit['checkpoint_sha256'][arm]['4000']
        evidence[str(path)]=sha
        ck=torch.load(path,map_location='cpu',weights_only=False)
        for module,k in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4'),(model.subpixel,'subpixel')]:module.load_state_dict(ck[k])
        del ck;model.eval();before=m.tensor_digest(model)
        for i,(data,mask,sl) in enumerate(prepared):
            with torch.autocast('cuda'):out=model(data['a'],data['b'])
            p=out['dem'][0].float().sigmoid().cpu().numpy()
            p1=out['presence1'][0].float().sigmoid().cpu().numpy();p2=out['presence2'][0].float().sigmoid().cpu().numpy()
            tp=int(((p>=.5)&mask).sum());assert tp==0
            native_correct=int(((p1>=.5)&(p2<.5)&mask).sum())
            expected=selected[i] if arm=='control' else candidates[key(selected[i])]
            assert native_correct==expected['native_correct']
            results[i]['models'][arm]=dict(tp=tp,native_correct=native_correct,event_mean=float(p[mask].mean()),presence1_mean=float(p1[mask].mean()),presence2_mean=float(p2[mask].mean()))
            heat=np.repeat((p*255).round().astype('uint8')[...,None],3,axis=2)
            panel(heat[sl],i,col,arm+' dem probability')
            raw[f'case{i}_{arm}_dem']=p;raw[f'case{i}_{arm}_presence1']=p1;raw[f'case{i}_{arm}_presence2']=p2
        assert m.tensor_digest(model)==before
        del model;m.e.recovery.release()
    assert all(m.b.digest(p)==sha for p,sha in evidence.items())
    canvas.save(OUT/'panels.png');np.savez_compressed(OUT/'arrays.npz',**raw)
    m.save(OUT/'RESULTS.json',dict(complete=True,cases=results,source_sha256=evidence,scope='Six distinct TRAIN AOIs, largest persistent valid demolition fragments <=16 pixels, ties by window/component. Selection uses both model misses, illustrative not representative prevalence. Original labels unchanged. Month labels are not precise acquisition dates.',production_qualified=False))
    (OUT/'review.html').write_text('<meta charset="utf-8"><h1>Persistent small TRAIN demolition misses</h1><p>Six AOIs; selected using both models missing all pixels. Each panel is a 64px native crop enlarged 4x by nearest neighbor. Visual review does not certify physical demolition or label error. Gray probability: black0, white1. GT unchanged.</p><img src="panels.png" width="1536">',encoding='utf8')
    print(json.dumps({'complete':True,'cases':len(results)}))

if __name__=='__main__':main()
