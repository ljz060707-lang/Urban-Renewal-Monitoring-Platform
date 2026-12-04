"""Build six isolated real-image crops from sealed production evidence.

The selection uses documented evidence strata, not claimed land-use truth.
Crop-edge objects may be truncated; pilot metrics are timing, not city accuracy.
"""
import argparse,json,sqlite3
from pathlib import Path
import rasterio
from rasterio.windows import Window
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from urban_monitor.submeter.full_delivery import save,decode
from urban_monitor.submeter.raster_inference import sha
from urban_monitor.submeter.raster_objects import objectize


STRATA=[('high_roof_low_context',"origin='B0' AND json_extract(meta,'$.stats.roof')>.9 AND json_extract(meta,'$.stats.context')<.2 AND json_extract(meta,'$.raw_area_m2')>20"),('facade_conflict',"origin='B0' AND json_extract(meta,'$.stats.removed_fraction')>.1 AND json_extract(meta,'$.raw_area_m2')>20"),('tiny_roof',"origin='B0' AND json_extract(meta,'$.raw_area_m2') BETWEEN 1 AND 5"),('supplement',"origin='SUPPLEMENT' AND json_extract(meta,'$.stats.pixels')>0"),('large_roof',"origin='B0' AND json_extract(meta,'$.raw_area_m2') BETWEEN 500 AND 2000")]


def select_centers(db,width,height,side,seed=20261204):
    """Deterministic evidence strata with separated, interior crop windows.

    This selects diagnostic locations, not a probability sample for accuracy.
    Reject boundaries and spatially overlapping strata instead of silently
    choosing the same northern-edge object repeatedly.
    """
    margin=side/2+32;separation=max(side*2,min(width,height)/8)
    centers=[]
    if margin<=94720<=width-margin and margin<=88576<=height-margin:
        centers.append(('gap_repair',94720,88576,None))
    for name,where in STRATA:
        selected=None
        rows=db.execute('SELECT uid,raw FROM objects WHERE '+where+' ORDER BY ((uid*1103515245+?)%2147483647) LIMIT 4096',(seed,))
        for row in rows:
            g=decode(row['raw']);x,y=g.centroid.x,g.centroid.y
            if not(margin<=x<=width-margin and margin<=y<=height-margin):continue
            if any(abs(x-a)<separation and abs(y-b)<separation for _,a,b,_ in centers):continue
            selected=(name,x,y,row['uid']);break
        if selected is None:raise ValueError('No spatially separated interior representative for '+name)
        centers.append(selected)
    return centers


def prepare(root,side=512,campaign='recovery_pilots'):
    if Path(campaign).name!=campaign or campaign in ('.','..'):raise ValueError('Campaign must be a single directory name')
    root=Path(root).resolve();plan=json.loads((root/'COORDINATE_RECOVERY.json').read_text());base=json.loads((root/'outputs/full_delivery_v6/REPAIRED_MANIFEST.json').read_text())
    # Sources stay sealed; use the repaired engine for all pilot stages.
    desired=json.loads(Path(plan['manifest']).read_text());base.update(source_root=desired['source_root'],source_sha256=desired['source_sha256'])
    db=sqlite3.connect('file:'+str(root/'outputs/full_delivery_v6/governance.sqlite')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    with rasterio.open(base['epochs'][0]['source']) as src:centers=select_centers(db,src.width,src.height,side)
    db.close()
    manifests=[]
    for name,x,y,uid in centers:
        target=root/campaign/name
        if target.exists():raise FileExistsError(target)
        target.mkdir(parents=True)
        cfg={**base,'output':'outputs/'+campaign+'_'+name,'max_recovery_rounds':12}
        for k in ['coverage_repairs','supporting_files','smoke_export_receipt']:cfg.pop(k,None)
        epochs=[]
        with rasterio.open(base['epochs'][0]['source']) as src:
            win=Window(max(0,min(src.width-side,int(x)-side//2)),max(0,min(src.height-side,int(y)-side//2)),side,side)
        for source_epoch in base['epochs']:
            e={**source_epoch,'evidence':{},'sha256':{}};year=e['label'];folder=target/year;folder.mkdir()
            items={'source':source_epoch['source'],'facade':source_epoch['facade'],**source_epoch['evidence']}
            for key,path in items.items():
                with rasterio.open(path) as ds:
                    data=ds.read(window=win);profile=ds.profile;profile.update(driver='GTiff',width=side,height=side,transform=ds.window_transform(win),compress='deflate',BIGTIFF='IF_SAFER')
                    # RGB source JPEGs may advertise YCbCr; lossless crop files
                    # contain decoded RGB, so do not retain the JPEG-only tag.
                    profile.pop('photometric',None)
                    if data.shape[0]==3:profile['photometric']='RGB'
                dest=folder/(key+'.tif')
                with rasterio.open(dest,'w',**profile) as ds:ds.write(data)
                if key in ['source','facade']:e[key]=str(dest)
                else:e['evidence'][key]=str(dest)
                e['sha256'][key]=sha(dest)
            with rasterio.open(e['source']) as src,rasterio.open(source_epoch['reference']) as ref:
                with WarpedVRT(ref,crs=src.crs,transform=src.transform,width=side,height=side,resampling=Resampling.bilinear) as vrt:
                    data=vrt.read([1,2,3]);profile=src.profile;profile.update(count=3,dtype=str(data.dtype))
                dest=folder/'reference.tif'
                with rasterio.open(dest,'w',**profile) as dst:dst.write(data)
            e['reference']=str(dest);e['sha256']['reference']=sha(dest)
            e['facade_receipt']=str(folder/'FACADE_COMPLETE.json');save(e['facade_receipt'],dict(identity=dict(source_sha256=e['sha256']['source']),sha256=e['sha256']['facade']))
            with rasterio.open(e['evidence']['mask']) as ds:pixels=int((ds.read(1)>0).sum())
            objectize(e['evidence']['mask'],folder/'objects',year,pixels,e['sha256']['mask'])
            e['objects']=str(folder/'objects/roof_components.gpkg');e['sha256']['objects']=sha(e['objects']);epochs.append(e)
        cfg['epochs']=epochs;manifest=target/'MANIFEST.json';save(manifest,cfg);manifests.append(str(manifest))
        save(target/'SELECTION.json',dict(stratum=name,source_uid=uid,source_window=list(win.flatten()),pixels=side*side*3,crop_edges_not_accuracy_gt=True))
    queue='RECOVERY_PILOTS.json' if campaign=='recovery_pilots' else campaign.upper()+'.json'
    save(root/queue,dict(manifests=manifests,side=side,status='PREPARED_NOT_RUN',scope='Timing pilot, not an independent accuracy benchmark'))
    print(json.dumps(manifests),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--side',type=int,default=512);p.add_argument('--campaign',default='recovery_pilots');a=p.parse_args();prepare(a.root,a.side,a.campaign)
