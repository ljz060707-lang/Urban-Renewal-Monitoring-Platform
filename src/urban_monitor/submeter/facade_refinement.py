"""Resumable full-source E3 flip evidence, without changing raw B0 products."""
from __future__ import annotations
import argparse,json,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import rasterio
from rasterio.windows import Window
from .raster_inference import RetainedModels,sha


def ensemble_tiles(model, tiles):
    axes=[(),(0,),(1,),(0,1)]
    views=[np.flip(tile,a).copy() for tile in tiles for a in axes]
    pred=model.facade_batch(views)
    result=[]
    for i in range(len(tiles)):
        q=np.stack([np.flip(pred[4*i+j],a).copy() for j,a in enumerate(axes)])
        result.append(np.stack([q.mean(0),q.max(0)-q.min(0)]))
    return result


def save(path, record):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,path)


def refine_epoch(model, source, output, expected_sha, batch=8):
    source=Path(source);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    identity=dict(source_sha256=expected_sha,model_manifest_sha256=sha(model.root/'MANIFEST.json'),
                  code_sha256=sha(__file__),batch=batch,transforms=['identity','vertical_flip','horizontal_flip','both_flips'])
    if sha(source)!=expected_sha:raise ValueError('Source hash mismatch')
    progress=out/'PROGRESS.json';target=out/'facade_ensemble.tif';done=out/'COMPLETE.json'
    if done.exists():
        result=json.loads(done.read_text())
        if result['identity']!=identity or sha(target)!=result['sha256']:raise ValueError('Completed refinement changed')
        return result
    start_row=0
    if progress.exists():
        old=json.loads(progress.read_text())
        if old['identity']!=identity:raise ValueError('Refinement configuration changed on resume')
        start_row=old['completed_rows']
        if not target.exists():raise ValueError('Resume raster missing')
    tile_batch=max(1,batch//4);started=time.monotonic()
    with rasterio.open(source) as src:
        profile=src.profile.copy();profile.pop('photometric',None)
        profile.update(count=2,dtype='float32',compress='deflate',predictor=3,nodata=None,
                       tiled=True,blockxsize=512,blockysize=512,BIGTIFF='YES',NUM_THREADS='4')
        if not progress.exists():
            with rasterio.open(target,'w',**profile) as dst:
                dst.set_band_description(1,'E3_four_flip_mean_probability')
                dst.set_band_description(2,'E3_four_flip_probability_range')
            save(progress,dict(identity=identity,completed_rows=0,total_rows=src.height,stage='RUNNING'))
        def read_tiles(y,xs):
            return [src.read([1,2,3],window=Window(x,y,512,512),boundless=True,fill_value=0).transpose(1,2,0) for x in xs]
        with ThreadPoolExecutor(max_workers=1) as reader:
            for y in range(start_row,src.height,512):
                height=min(512,src.height-y);row=np.zeros((2,height,src.width),np.float32)
                xs=list(range(0,src.width,512));groups=[xs[i:i+tile_batch] for i in range(0,len(xs),tile_batch)]
                pending=reader.submit(read_tiles,y,groups[0])
                for i,coords in enumerate(groups):
                    tiles=pending.result()
                    if i+1<len(groups):pending=reader.submit(read_tiles,y,groups[i+1])
                    for x,q in zip(coords,ensemble_tiles(model,tiles)):
                        width=min(512,src.width-x);row[:,:,x:x+width]=q[:,:height,:width]
                with rasterio.open(target,'r+') as dst:dst.write(row,window=Window(0,y,src.width,height))
                r=dict(identity=identity,completed_rows=y+height,total_rows=src.height,stage='RUNNING',
                       elapsed_seconds=time.monotonic()-started,model_forward_calls=model.forwards['facade'])
                save(progress,r);print(json.dumps(dict(epoch=out.name,**{k:r[k] for k in ['completed_rows','total_rows','elapsed_seconds']})),flush=True)
    r.update(stage='E3_REFINEMENT_COMPLETE',sha256=sha(target),bytes=target.stat().st_size,final_delivery_ready=False)
    save(done,r);return r


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args()
    cfg=json.loads(Path(a.manifest).read_text(encoding='utf-8-sig'))
    model=RetainedModels(cfg['models'],batch=16)
    for e in cfg['epochs']:
        while not Path(e['source']).exists():
            print('WAITING_FOR_VERIFIED_SOURCE',e['label'],flush=True);time.sleep(30)
        refine_epoch(model,e['source'],e['output'],e['sha256'],cfg['batch'])


if __name__=='__main__':main()
