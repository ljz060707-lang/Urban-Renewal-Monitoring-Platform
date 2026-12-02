"""Restore source holes from explicit, same-epoch real pixels and re-infer them.

Sparse VRT overlays keep all original imagery/evidence immutable. Every VRT
dependency is hash-bound; a tiny XML hash alone is not a content identity.
"""
from __future__ import annotations
from copy import deepcopy
import json,sqlite3
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import rasterio
from rasterio.windows import Window
from .raster_inference import RetainedModels,touching_positions,sha
from .raster_objects import objectize

def overlay_vrt(base,patch,window,target):
    """No resampling: patch pixels replace exactly one native-grid rectangle."""
    with rasterio.open(base) as src,rasterio.open(patch) as p:
        x,y,w,h=map(int,window)
        if p.width!=w or p.height!=h or src.count!=p.count or src.dtypes!=p.dtypes:raise ValueError('Patch shape/type mismatch')
        if p.crs!=src.crs or not p.transform.almost_equals(src.window_transform(Window(x,y,w,h)),precision=1e-12):raise ValueError('Patch grid mismatch')
        if x<0 or y<0 or x+w>src.width or y+h>src.height:raise ValueError('Patch outside source')
        root=ET.Element('VRTDataset',rasterXSize=str(src.width),rasterYSize=str(src.height))
        ET.SubElement(root,'SRS').text=src.crs.to_wkt();ET.SubElement(root,'GeoTransform').text=','.join(map(str,src.transform.to_gdal()))
        kind={'uint8':'Byte','float32':'Float32'}[src.dtypes[0]]
        for band in range(1,src.count+1):
            rb=ET.SubElement(root,'VRTRasterBand',dataType=kind,band=str(band))
            for path,sw,sh,dx,dy in [(base,src.width,src.height,0,0),(patch,w,h,x,y)]:
                node=ET.SubElement(rb,'SimpleSource');ET.SubElement(node,'SourceFilename',relativeToVRT='0').text=str(Path(path).resolve());ET.SubElement(node,'SourceBand').text=str(band)
                ET.SubElement(node,'SrcRect',xOff='0',yOff='0',xSize=str(sw),ySize=str(sh));ET.SubElement(node,'DstRect',xOff=str(dx),yOff=str(dy),xSize=str(sw),ySize=str(sh))
    Path(target).parent.mkdir(parents=True,exist_ok=True);ET.ElementTree(root).write(target,encoding='utf-8',xml_declaration=True)

def repair(j):
    from .full_delivery import save
    cfg=deepcopy(j.cfg);dependencies=list(cfg.get('supporting_files',[]))
    for item in cfg.get('coverage_repairs',[]):
        e=next(e for e in cfg['epochs'] if e['label']==item['epoch']);folder=j.out/'source_repair'/item['epoch'];folder.mkdir(parents=True,exist_ok=True)
        sealed=folder/'REPAIR_COMPLETE.json'
        if sealed.exists():
            saved=json.loads(sealed.read_text())
            if saved['patch_sha256']!=item['patch_sha256']:raise ValueError('Changed repair patch')
            e.update(saved['epoch']);dependencies+=saved['dependencies'];continue
        if sha(item['patch'])!=item['patch_sha256'] or sha(e['source'])!=e['sha256']['source']:raise ValueError('Source repair binding mismatch')
        if sha(item['provenance'])!=item['provenance_sha256']:raise ValueError('Changed source tile provenance')
        window=list(map(int,item['window']));source=folder/'source.vrt';overlay_vrt(e['source'],item['patch'],window,source)
        with rasterio.open(e['source']) as original,rasterio.open(item['patch']) as patch:
            if original.read([1,2,3],window=Window(*window)).any():raise ValueError('Coverage repair would overwrite nonempty original imagery')
            pixels=patch.read([1,2,3]);size=item.get('tile_size',256)
            if any(not pixels[:,r:r+size,c:c+size].any() for r in range(0,patch.height,size) for c in range(0,patch.width,size)):raise ValueError('Repair patch still contains empty source tiles')
        halo=item.get('context_halo',1024)
        with rasterio.open(source) as src:
            x,y,w,h=window;x0=max(0,(x-halo)//512*512);y0=max(0,(y-halo)//512*512);x1=min(src.width,((x+w+halo+511)//512)*512);y1=min(src.height,((y+h+halo+511)//512)*512)
            roi=Window(x0,y0,x1-x0,y1-y0);xs=touching_positions(src.width,x0,x1);ys=touching_positions(src.height,y0,y1)
            block=dict(col=x0,row=y0,width=x1-x0,height=y1-y0,x0=min(xs),y0=min(ys),x1=min(src.width,max(xs)+256),y1=min(src.height,max(ys)+256),xs=xs,ys=ys)
            rgb=src.read([1,2,3],window=Window(block['x0'],block['y0'],block['x1']-block['x0'],block['y1']-block['y0'])).transpose(1,2,0)
            model=RetainedModels(j.cfg['models_bundle'],batch=16)
            roof,spread,_=model.roof_context(rgb,block,refine=True);context2=model.context_core(src,block,2);context4=model.context_core(src,block,4)
            facade=np.zeros((2,int(roi.height),int(roi.width)),np.float32);axes=[(),(0,),(1,),(0,1)]
            for yy in range(y0,y1,512):
                for xx in range(x0,x1,512):
                    tile=src.read([1,2,3],window=Window(xx,yy,512,512),boundless=True,fill_value=0).transpose(1,2,0)
                    pred=model.facade_batch([np.flip(tile,a).copy() for a in axes]);restored=np.stack([np.flip(p,a).copy() for p,a in zip(pred,axes)])
                    hh=min(512,y1-yy);ww=min(512,x1-xx);facade[0,yy-y0:yy-y0+hh,xx-x0:xx-x0+ww]=restored.mean(0)[:hh,:ww];facade[1,yy-y0:yy-y0+hh,xx-x0:xx-x0+ww]=np.ptp(restored,axis=0)[:hh,:ww]
            calls=deepcopy(model.forwards);del model
            import torch
            torch.cuda.empty_cache()
            def tif(name,array):
                profile=src.profile.copy();profile.update(driver='GTiff',width=int(roi.width),height=int(roi.height),transform=src.window_transform(roi),count=1 if array.ndim==2 else len(array),dtype=str(array.dtype),compress='deflate',tiled=True,blockxsize=256,blockysize=256,BIGTIFF='YES',nodata=None);profile.pop('photometric',None)
                path=folder/(name+'.tif')
                with rasterio.open(path,'w',**profile) as dst:dst.write(array[None] if array.ndim==2 else array)
                return path
            arrays=dict(mask=(roof>.5).astype('uint8'),roof=np.rint(roof*255).astype('uint8'),context2=np.rint(context2*255).astype('uint8'),context4=np.rint(context4*255).astype('uint8'),valid=np.ones(roof.shape,np.uint8))
            patches={k:tif(k+'_patch',v) for k,v in arrays.items()};facade_patch=tif('facade_patch',facade)
        parent=deepcopy(e);e['source']=str(source);e['sha256']['source']=sha(source)
        deps=[dict(path=parent['source'],sha256=parent['sha256']['source']),dict(path=item['patch'],sha256=item['patch_sha256']),dict(path=item['provenance'],sha256=item['provenance_sha256'])]
        for key,patch in patches.items():
            base=parent['evidence'][key];target=folder/(key+'.vrt');overlay_vrt(base,patch,list(roi.flatten()),target)
            if sha(base)!=parent['sha256'][key]:raise ValueError('Changed parent evidence '+key)
            deps.extend([dict(path=base,sha256=parent['sha256'][key]),dict(path=str(patch),sha256=sha(patch))]);e['evidence'][key]=str(target);e['sha256'][key]=sha(target)
        original_facade=json.loads(Path(parent['facade_receipt']).read_text());target=folder/'facade.vrt';overlay_vrt(parent['facade'],facade_patch,list(roi.flatten()),target)
        if sha(parent['facade'])!=original_facade['sha256']:raise ValueError('Changed sealed parent E3')
        deps.extend([dict(path=parent['facade'],sha256=original_facade['sha256']),dict(path=str(facade_patch),sha256=sha(facade_patch))]);e['facade']=str(target)
        e['facade_receipt']=str(folder/'FACADE_COMPLETE.json');save(e['facade_receipt'],dict(identity=dict(source_sha256=e['sha256']['source']),sha256=sha(target),base_receipt=original_facade,patch_model_calls=calls,source_patch_sha256=item['patch_sha256']))
        if sha(parent['objects'])!=parent['sha256']['objects']:raise ValueError('Changed parent object accounting')
        with sqlite3.connect(parent['objects']) as db:old_pixels=db.execute('SELECT sum(roof_pixels) FROM roof_components').fetchone()[0]
        with rasterio.open(parent['evidence']['mask']) as ds:replaced=int(ds.read(1,window=roi).sum())
        expected=int(old_pixels)-replaced+int(arrays['mask'].sum())
        result=objectize(e['evidence']['mask'],folder/'objects',e['label'],expected,e['sha256']['mask'])
        e['objects']=str(folder/'objects/roof_components.gpkg');e['sha256']['objects']=result['sha256']
        dependencies+=deps;save(sealed,dict(epoch=e,dependencies=deps,patch_sha256=item['patch_sha256'],roi=list(roi.flatten()),source_window=window,model_calls=calls,old_roof_pixels=old_pixels,new_roof_pixels=expected,real_pixel_recovery=True,original_modified=False))
        j.progress('coverage_repair',dict(epoch=e['label'],new_roof_pixels=expected,model_calls=calls))
    cfg['supporting_files']=dependencies
    resolved=j.out/'REPAIRED_MANIFEST.json';save(resolved,cfg);save(j.out/'COVERAGE_REPAIR_COMPLETE.json',dict(resolved_manifest_sha256=sha(resolved),dependencies=len(dependencies)))
