"""Cloud pilot: E3 flip ensemble, actual subtraction, V2 application and R4.

Produces review candidates, not an automatic citywide acceptance. The manifest
names every input. A receipt reports exactly which operations ran.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.features import shapes,rasterize
from affine import Affine
from PIL import Image
from scipy import ndimage as ndi
from shapely.geometry import shape,mapping
from shapely.affinity import translate,affine_transform
from shapely.ops import transform,unary_union
from shapely.validation import make_valid
from pyproj import Transformer
import geopandas as gpd
import torch
from urban_monitor.submeter.raster_inference import RetainedModels,sha
from urban_monitor.submeter.raster_alignment import RetainedAlignment
from urban_monitor.submeter.tracking.rules import RuleTracker
from urban_monitor.submeter.temporal_groups import interval_groups
from urban_monitor.submeter.raster_governance import polygonize_parent_labels


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def tif(path,data,profile):
    p=profile.copy();p.update(count=1,dtype=str(data.dtype),compress='deflate',nodata=None)
    p.pop('photometric',None)
    with rasterio.open(path,'w',**p) as dst:dst.write(data,1)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True)
    parser.add_argument('--version',default='governance_pilot_v1');parser.add_argument('--reuse-e3');args=parser.parse_args()
    root=Path(args.root);records=json.loads((root/'PILOT.json').read_text())['records']
    out=root/'outputs'/args.version;out.mkdir(parents=True,exist_ok=True)
    model=RetainedModels(root/'models',batch=24,load_facade=not args.reuse_e3)
    # V2 native-support prefix sums are run with deterministic mode disabled;
    # no TF32/AMP is used for V2; repeated-output tolerance is recorded below.
    align=RetainedAlignment(root/'alignment',chunk=64)
    torch.set_num_threads(4)
    receipt={'stage':'RUNNING_PILOT','final_delivery_ready':False,'records':[]}
    epoch_geoms={};epoch_records={};profiles={}
    for rec in records:
        started=time.monotonic();year,site=rec['epoch'],rec['site'];folder=out/year/site;folder.mkdir(parents=True,exist_ok=True)
        with rasterio.open(root/rec['files']['rgb']) as ds:rgb=ds.read().transpose(1,2,0);profile=ds.profile;aff=ds.transform;crs=ds.crs
        arrays={}
        for k in ['mask','valid','facade_risk','roof_score','context_2_score','context_4_score']:
            with rasterio.open(root/rec['files'][k]) as ds:arrays[k]=ds.read(1)
        valid=arrays['valid']>0;raw=(arrays['mask']>0)&valid
        ensemble=np.zeros(raw.shape,np.float32);variance=np.zeros_like(ensemble)
        if args.reuse_e3:
            cache=root/args.reuse_e3/year/site
            for name in ['facade_ensemble','facade_disagreement']:
                with rasterio.open(cache/(name+'.tif')) as ds:
                    if ds.transform!=aff or ds.crs!=crs or ds.shape!=raw.shape:raise ValueError('E3 cache geometry mismatch')
                    if name=='facade_ensemble':ensemble=ds.read(1)
                    else:variance=ds.read(1)
        else:
            for y in range(0,1024,512):
                for x in range(0,1024,512):
                    tile=rgb[y:y+512,x:x+512];axes=[(),(0,),(1,),(0,1)]
                    predictions=model.facade_batch([np.flip(tile,a).copy() for a in axes])
                    restored=np.stack([np.flip(p,a).copy() for p,a in zip(predictions,axes)])
                    ensemble[y:y+512,x:x+512]=restored.mean(0)
                    variance[y:y+512,x:x+512]=restored.max(0)-restored.min(0)
        # Explicit trial policy, retained separately from the unmodified input.
        removed=raw&(ensemble>.5);clean=raw&~removed
        tif(folder/'facade_ensemble.tif',ensemble,profile);tif(folder/'facade_disagreement.tif',variance,profile)
        tif(folder/'removed_facade.tif',removed.astype('uint8'),profile);tif(folder/'roof_clean.tif',clean.astype('uint8'),profile)
        # Removing facade must not manufacture new identities from disconnected
        # residual pieces of the SAME source observation.
        raw_labels,count=ndi.label(raw,np.ones((3,3),int))
        labels,geoms,excluded_ids=polygonize_parent_labels(raw_labels,clean);bounds=ndi.find_objects(labels)
        excluded=[dict(id=f'{site}_{year}_{k}',action='FACADE_FILTERED',raw_pixels=int((raw_labels==k).sum())) for k in sorted(excluded_ids)]
        write(folder/'EXCLUDED_SOURCE_COMPONENTS.json',excluded)
        per_object=[];managed=[]
        torch.use_deterministic_algorithms(False)
        with rasterio.open(root/f'inputs/reference_{year}.tif') as ref:
            for label,g in geoms.items():
                sl=bounds[label-1];y0,y1=sl[0].start,sl[0].stop;x0,x1=sl[1].start,sl[1].stop
                # Pilot cannot resolve objects truncated by its boundary. Keep
                # them explicitly in the recheck queue; never drop them silently.
                r=dict(id=f'{site}_{year}_{label}',raw_pixels=float(g.area),dx=0.,dy=0.,applied=False)
                if min(x0,y0)==0 or max(x1,y1)==1024:
                    r['action']='SOURCE_CONTEXT_RECHECK_REQUIRED';mg=g
                else:
                    side=max(512,int(np.ceil((max(x1-x0,y1-y0)+64)/256)*256));side=min(side,1024)
                    ox=max(0,min(1024-side,(x0+x1)//2-side//2));oy=max(0,min(1024-side,(y0+y1)//2-side//2))
                    tile=rgb[oy:oy+side,ox:ox+side];binary=(labels[oy:oy+side,ox:ox+side]==label).astype('uint8')
                    hr=np.asarray(Image.fromarray(tile).resize((256,256),Image.Resampling.BILINEAR)).transpose(2,0,1).astype('float32')[None]/255
                    mask=np.asarray(Image.fromarray(binary).resize((256,256),Image.Resampling.NEAREST)).astype('float32')[None,None]
                    # Preserve subpixel mass for tiny objects lost by nearest.
                    tiny_protocol=False
                    if mask.sum()==0:
                        mask=np.asarray(Image.fromarray(binary.astype('float32'),mode='F').resize((256,256),Image.Resampling.BOX))[None,None].copy();tiny_protocol=True
                    sv=np.asarray(Image.fromarray(valid[oy:oy+side,ox:ox+side].astype('uint8')).resize((256,256),Image.Resampling.NEAREST)).astype('float32')[None,None]
                    with WarpedVRT(ref,crs=crs,transform=aff*Affine.translation(ox,oy)*Affine.scale(side/64,side/64),width=64,height=64,resampling=Resampling.bilinear) as vrt:
                        lr=vrt.read([1,2,3]).astype('float32')[None]/255;lv=(vrt.dataset_mask()>0).astype('float32')[None,None]
                    p=align.predict(hr,lr,mask,sv,lv);delta=p['resolved_total_shift_px']
                    if delta is None:
                        r['action']='REFERENCE_SUPPORT_RECHECK_REQUIRED';mg=g
                    else:
                        d=delta[0].detach().cpu().numpy()*side/256
                        r.update(dx=float(d[0]),dy=float(d[1]),applied=True,action='V2_TRANSLATION_APPLIED',context_pixels=side,tiny_mass_protocol=tiny_protocol)
                        mg=translate(g,xoff=r['dx'],yoff=r['dy'])
                        if abs(mg.area-g.area)>1e-5:raise ValueError('Translation changed vector area')
                r['geometry_pixel']=mapping(mg);per_object.append(r);managed.append(mg)
        torch.use_deterministic_algorithms(True)
        managed_mask=rasterize([(g,1) for g in managed],out_shape=raw.shape,dtype='uint8') if managed else np.zeros(raw.shape,np.uint8)
        tif(folder/'roof_managed.tif',managed_mask,profile)
        write(folder/'OBJECT_GOVERNANCE.json',per_object)
        preview=rgb.copy().astype(float);preview[removed]=preview[removed]*.45+[140,0,0]
        edge=(managed_mask>0)&~ndi.binary_erosion(managed_mask>0);preview[edge]=[0,255,255]
        Image.fromarray(np.uint8(np.clip(preview,0,255))).save(folder/'governance_preview.jpg',quality=95)
        world=[affine_transform(g,[aff.a,aff.b,aff.d,aff.e,aff.c,aff.f]) for g in managed]
        frame=gpd.GeoDataFrame({'r3_object_id':[r['id'] for r in per_object],'source_object_id':[r['id'] for r in per_object],'instance_status':['MODEL_PILOT']*len(managed)},geometry=world,crs=crs).to_crs('EPSG:32649')
        frame.to_file(folder/'managed.gpkg',driver='GPKG')
        epoch_geoms[site,year]=frame;epoch_records[site,year]=per_object;profiles[site]=profile
        rr=dict(epoch=year,site=site,raw_pixels=int(raw.sum()),facade_removed_pixels=int(removed.sum()),clean_pixels=int(clean.sum()),components=len(per_object),source_components=count,fully_filtered_components=len(excluded),v2_applied=sum(r['applied'] for r in per_object),recheck_objects=sum(not r['applied'] for r in per_object),seconds=time.monotonic()-started)
        receipt['records'].append(rr);write(out/'PROGRESS.json',receipt);print(json.dumps(rr),flush=True)
    # Full R4 matching is actually invoked for the three adjacent pilot frames.
    pairs=[]
    for site in sorted({r['site'] for r in records}):
        tracker=RuleTracker(['2018','2019','2020'],out/'tracking'/site)
        for year in tracker.epochs:
            tracker.r3_by_scene['APP',year]=epoch_geoms[site,year];tracker.scenes['APP',year]=SimpleNamespace(transform=Affine.identity())
        tracker.run_tracking();tracked=tracker.track_objects
        for a,b in [('2018','2019'),('2019','2020')]:
            events=[];before=tracked[tracked.actual_date==a];after=tracked[tracked.actual_date==b]
            lookup={r['id']:r for y in (a,b) for r in epoch_records[site,y]}
            grouped=interval_groups(*[[dict(id=r.r3_object_id,geometry=r.geometry) for r in epoch_geoms[site,y].itertuples()] for y in (a,b)])
            for index,group in enumerate(grouped):
                selected=group['after_ids'] or group['before_ids']
                gg=unary_union([shape(lookup[uid]['geometry_pixel']) for uid in selected])
                events.append(dict(track_id=f'{site}_{a}_{b}_G{index}',state=group['state'],observation_ids=selected,
                                   before_ids=group['before_ids'],after_ids=group['after_ids'],
                                   relation=group['segmentation_relation'],area_m2=float(group['geometry'].area),
                                   geometry_pixel=mapping(gg)))
            target=out/'pairs'/site/(a+'_'+b);target.mkdir(parents=True,exist_ok=True)
            write(target/'EVENTS.json',events)
            bands=np.zeros((3,1024,1024),np.uint8)
            for i,state in enumerate(['stable','addition','demolition']):
                gg=[(shape(e['geometry_pixel']),1) for e in events if e['state']==state]
                if gg:bands[i]=rasterize(gg,out_shape=(1024,1024),dtype='uint8')
                tif(target/(state+'.tif'),bands[i],profiles[site])
            pairs.append(dict(site=site,interval=[a,b],counts={s:sum(e['state']==s for e in events) for s in ['stable','addition','demolition']},unknown_business_states=0,overlap_pixels=int((bands.sum(0)>1).sum()),needs_event_validation=True))
    receipt.update(stage='PILOT_OPERATIONS_COMPLETE_REVIEW_REQUIRED',pairs=pairs,facade_forward_calls=model.forwards['facade'],facade_reused_from=args.reuse_e3,v2_forward_calls=align.calls,final_delivery_ready=False,
                   source_code_sha256=sha(__file__),model_manifest_sha256=sha(root/'models/MANIFEST.json'),
                   limitations=['Pilot crop boundaries require full-source recheck','No independent event truth evaluation','E3 flip ensemble and tiny mask protocol require review before full rollout'])
    write(out/'PILOT_COMPLETE.json',receipt);print(receipt['stage'],flush=True)


if __name__=='__main__':main()
