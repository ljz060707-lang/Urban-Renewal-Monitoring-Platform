"""Resumable full-extent raster production, independent of city conventions.

Every source-core pixel is scheduled exactly once. Model estimates and source
coverage are separate; missing observations are never filled with fake roofs.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import argparse,json,os,time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage
from pyproj import CRS,Geod

from .raster_inference import RetainedModels,source_blocks,sha


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8');os.replace(tmp,path)


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def event(root,stage,**kw):
    r=dict(at=datetime.now(timezone.utc).isoformat(),stage=stage,**kw)
    with (root/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    save(root/'PROGRESS.json',r);print(json.dumps(r,ensure_ascii=False),flush=True)


def row_areas(transform,crs,height,row0=0):
    """Pixel footprint areas in m²; geographic grids use ellipsoidal areas."""
    crs=CRS.from_user_input(crs)
    if crs.is_projected:
        if any(abs(x.unit_conversion_factor-1)>1e-9 for x in crs.axis_info[:2]):raise ValueError('Projected grid must use metres')
        return np.full(height,abs(transform.determinant),dtype='float64')
    if not crs.is_geographic or transform.b or transform.d:raise ValueError('Unsupported area grid; explicitly reproject rotated geographic data')
    geod=crs.get_geod();x0=transform.c;x1=x0+transform.a;areas=[]
    for row in range(row0,row0+height):
        y0=transform.f+row*transform.e;y1=y0+transform.e
        areas.append(abs(geod.polygon_area_perimeter([x0,x1,x1,x0],[y0,y0,y1,y1])[0]))
    return np.asarray(areas)


def profile(source,count=1,dtype='uint8',nodata=None):
    return dict(driver='GTiff',width=source.width,height=source.height,count=count,dtype=dtype,
                crs=source.crs,transform=source.transform,nodata=nodata,tiled=True,blockxsize=256,blockysize=256,
                compress='deflate',predictor=2,BIGTIFF='YES',NUM_THREADS='4')


def read_context(path,b):
    with rasterio.open(path) as d:
        win=Window(b['x0'],b['y0'],b['x1']-b['x0'],b['y1']-b['y0'])
        rgb=d.read([1,2,3],window=win).transpose(1,2,0)
        valid=d.dataset_mask(window=Window(b['col'],b['row'],b['width'],b['height']))>0
    if not rgb.any():valid[:]=False
    return rgb,valid


def wait_input(entry,root):
    p=Path(entry['path'])
    while not p.exists() or p.stat().st_size!=entry['bytes']:
        event(root,'WAITING_INPUT_TRANSFER',epoch=entry['label'],bytes_received=p.stat().st_size if p.exists() else 0,bytes_expected=entry['bytes'])
        time.sleep(30)
    if sha(p)!=entry['sha256']:raise ValueError('Source checksum mismatch: '+str(p))
    return p


def infer_epoch(config,entry,models,identity,root):
    source=wait_input(entry,root);epoch=root/'epochs'/entry['label'];blocks=epoch/'blocks';blocks.mkdir(parents=True,exist_ok=True)
    with rasterio.open(source) as d:
        if d.count<3 or d.crs is None:raise ValueError('Georeferenced RGB required')
        plan=list(source_blocks(d.width,d.height,config.get('core_pixels',2304)))
        save(epoch/'PLAN.json',dict(source=str(source),source_sha256=entry['sha256'],width=d.width,height=d.height,crs=str(d.crs),transform=list(d.transform),blocks=plan,identity=identity))
        completed=0;started=time.monotonic();total_pixels=0
        area_rows=row_areas(d.transform,d.crs,d.height)
        pending=[]
        for b in plan:
            receipt=blocks/(b['id']+'.json');target=blocks/(b['id']+'.tif')
            if receipt.exists():
                old=read(receipt)
                if old['identity']!=identity or sha(target)!=old['sha256']:raise ValueError('Changed/corrupt completed core: '+b['id'])
                completed+=1;total_pixels+=b['width']*b['height']
            else:pending.append(b)
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(read_context,source,pending[0]) if pending else None
            for index,b in enumerate(pending):
                rgb,valid=future.result()
                if index+1<len(pending):future=pool.submit(read_context,source,pending[index+1])
                t=time.monotonic()
                if valid.any():
                    p,spread,refined=models.roof_context(rgb,b,refine=config.get('native_flip_refinement',False))
                    facade=models.facade_core(d,b,batch=config.get('facade_batch',4))
                    context2=models.context_core(d,b,2);context4=models.context_core(d,b,4)
                else:
                    p=np.zeros(valid.shape,np.float32);facade=p.copy();spread=p.copy();context2=p.copy();context4=p.copy();refined=0
                mask=(p>.5)&valid
                data=np.stack([mask.astype('uint8'),np.rint(p*255).astype('uint8'),np.rint(facade*255).astype('uint8'),np.rint(spread*255).astype('uint8'),valid.astype('uint8'),np.rint(context2*255).astype('uint8'),np.rint(context4*255).astype('uint8')])
                target=blocks/(b['id']+'.tif');tmp=target.with_suffix('.part.tif');pr=profile(d,7)
                if tmp.exists():tmp.unlink()
                pr.update(width=b['width'],height=b['height'],transform=d.window_transform(Window(b['col'],b['row'],b['width'],b['height'])))
                with rasterio.open(tmp,'w',**pr) as o:
                    o.write(data)
                    for i,name in enumerate(['building_mask','roof_model_score_0_255','facade_diagnostic_0_255','flip_disagreement_0_255','source_valid','context_2_score_0_255','context_4_score_0_255'],1):o.set_band_description(i,name)
                    o.update_tags(identity=identity,epoch_label=entry['label'],geometry_role='visible_roof_in_source_frame',facade_policy='DIAGNOSTIC_NO_SUBTRACTION')
                os.replace(tmp,target)
                area=float((mask.sum(1)*area_rows[b['row']:b['row']+b['height']]).sum())
                save(blocks/(b['id']+'.json'),dict(identity=identity,sha256=sha(target),block=b,roof_pixels=int(mask.sum()),area_m2=area,valid_pixels=int(valid.sum()),refined_tiles=refined,seconds=time.monotonic()-t))
                completed+=1;total_pixels+=b['width']*b['height']
                event(root,'INFERENCE',epoch=entry['label'],completed=completed,total=len(plan),block=b['id'],block_seconds=round(time.monotonic()-t,3),roof_pixels=int(mask.sum()),batch=models.batch,
                      gpu_peak_bytes=models.torch.cuda.max_memory_allocated(),elapsed_seconds=round(time.monotonic()-started,1))
        if total_pixels!=d.width*d.height:raise RuntimeError('Core ownership count does not match entire raster')
        rows=[read(blocks/(b['id']+'.json')) for b in plan]
        save(epoch/'INFERENCE_COMPLETE.json',dict(identity=identity,source_pixels=d.width*d.height,processed_pixels=total_pixels,valid_pixels=sum(x['valid_pixels'] for x in rows),
             roof_pixels=sum(x['roof_pixels'] for x in rows),area_m2=sum(x['area_m2'] for x in rows),blocks=len(rows),model_forwards=models.forwards,model_tiles=models.tiles))
    return epoch


def assemble_epoch(epoch,entry,identity,root):
    epoch=Path(epoch);plan=read(epoch/'PLAN.json');receipt=epoch/'ASSEMBLY_COMPLETE.json'
    if receipt.exists():
        old=read(receipt)
        if old['identity']!=identity:raise ValueError('Assembly identity changed')
        for p,h in old['sha256'].items():
            if sha(epoch/p)!=h:raise ValueError('Sealed raster changed')
        return
    names=['building_mask.tif','roof_score.tif','facade_risk.tif','flip_disagreement.tif','source_valid.tif','context_2_score.tif','context_4_score.tif']
    from contextlib import ExitStack
    with rasterio.open(entry['path']) as source,ExitStack() as stack:
        for name in names:
            tmp=epoch/(name+'.part.tif')
            if tmp.exists():tmp.unlink()
        dst=[stack.enter_context(rasterio.open(epoch/(name+'.part.tif'),'w',**profile(source))) for name in names]
        for b in plan['blocks']:
            with rasterio.open(epoch/'blocks'/(b['id']+'.tif')) as tile:
                data=tile.read();window=Window(b['col'],b['row'],b['width'],b['height'])
                for i,d in enumerate(dst):d.write(data[i],1,window=window)
        for d in dst:d.update_tags(identity=identity,epoch_label=entry['label'],product_type='MODEL_PREDICTION')
    for name in names:os.replace(epoch/(name+'.part.tif'),epoch/name)
    # Morphological outlines use neighbouring pixels across EVERY core boundary.
    with rasterio.open(epoch/'building_mask.tif') as source:
        out=epoch/'building_outline.tif';tmp=out.with_suffix('.part.tif')
        if tmp.exists():tmp.unlink()
        with rasterio.open(tmp,'w',**profile(source)) as d:
            for b in plan['blocks']:
                win=Window(b['col']-1,b['row']-1,b['width']+2,b['height']+2)
                mask=source.read(1,window=win,boundless=True,fill_value=0)>0
                edge=mask&~ndimage.binary_erosion(mask,np.ones((3,3)))
                d.write(edge[1:-1,1:-1].astype('uint8'),1,window=Window(b['col'],b['row'],b['width'],b['height']))
        os.replace(tmp,out)
    names+=['building_outline.tif']
    save(receipt,dict(identity=identity,sha256={p:sha(epoch/p) for p in names}))
    event(root,'EPOCH_ASSEMBLED',epoch=entry['label'])


def run(manifest):
    config=read(manifest);root=Path(config['output_root']);root.mkdir(parents=True,exist_ok=True)
    # Manifest binds the exact implementation, not only parameter names.
    source_root=Path(__file__).resolve().parents[2]
    for name,digest in config['code_sha256'].items():
        file=(source_root/name).resolve()
        if not file.is_relative_to(source_root) or sha(file)!=digest:raise ValueError('Production implementation mismatch: '+name)
    if sha(Path(config['models'])/'MANIFEST.json')!=config['model_manifest_sha256']:raise ValueError('Bound model bundle changed')
    if sha(config['pilot_release'])!=config['pilot_release_sha256']:raise ValueError('Execution receipt changed')
    identity=sha(manifest)
    if (root/'CONFIG.json').exists() and read(root/'CONFIG.json')!=config:raise ValueError('Production config changed; use a new output root')
    save(root/'CONFIG.json',config)
    # Full evidence extraction may run while visual errors are being resolved;
    # its rasters remain intermediate and cannot declare final delivery.
    approval=read(config['pilot_release'])
    if not approval.get('batch_gate_pass') or not approval.get('evidence_extraction_allowed'):raise ValueError('Pilot execution checks not complete')
    models=RetainedModels(config['models'],batch=approval['selected_batch'])
    for entry in config['inputs']:
        epoch=infer_epoch(config,entry,models,identity,root)
        assemble_epoch(epoch,entry,identity,root)
    del models
    import torch
    torch.cuda.empty_cache()
    event(root,'ALL_EPOCH_EVIDENCE_COMPLETE',final_delivery_ready=False)
    return config,identity


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);args=p.parse_args()
    run(args.manifest)

if __name__=='__main__':main()
