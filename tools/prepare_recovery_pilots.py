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


def prepare(root,side=512):
    root=Path(root).resolve();plan=json.loads((root/'COORDINATE_RECOVERY.json').read_text());base=json.loads((root/'outputs/full_delivery_v6/REPAIRED_MANIFEST.json').read_text())
    # Sources stay sealed; use the repaired engine for all pilot stages.
    desired=json.loads(Path(plan['manifest']).read_text());base.update(source_root=desired['source_root'],source_sha256=desired['source_sha256'])
    db=sqlite3.connect('file:'+str(root/'outputs/full_delivery_v6/governance.sqlite')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    strata=[('high_roof_low_context',"origin='B0' AND json_extract(meta,'$.stats.roof')>.9 AND json_extract(meta,'$.stats.context')<.2 AND json_extract(meta,'$.raw_area_m2')>20"),('facade_conflict',"origin='B0' AND json_extract(meta,'$.stats.removed_fraction')>.1 AND json_extract(meta,'$.raw_area_m2')>20"),('tiny_roof',"origin='B0' AND json_extract(meta,'$.raw_area_m2') BETWEEN 1 AND 5"),('supplement',"origin='SUPPLEMENT' AND json_extract(meta,'$.stats.pixels')>0"),('large_roof',"origin='B0' AND json_extract(meta,'$.raw_area_m2') BETWEEN 500 AND 2000")]
    centers=[('gap_repair',94720,88576,None)]
    for name,where in strata:
        # Avoid repeatedly taking the first northern-edge object in each stratum.
        row=db.execute('SELECT uid,raw FROM objects WHERE uid>=120000 AND '+where+' ORDER BY uid LIMIT 1').fetchone()
        if not row:row=db.execute('SELECT uid,raw FROM objects WHERE '+where+' ORDER BY uid LIMIT 1').fetchone()
        if not row:raise ValueError('No representative for '+name)
        g=decode(row['raw']);centers.append((name,g.centroid.x,g.centroid.y,row['uid']))
    manifests=[]
    for name,x,y,uid in centers:
        target=root/'recovery_pilots'/name
        if target.exists():raise FileExistsError(target)
        target.mkdir(parents=True)
        cfg={**base,'output':'outputs/recovery_pilot_'+name,'max_recovery_rounds':12}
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
    save(root/'RECOVERY_PILOTS.json',dict(manifests=manifests,side=side,status='PREPARED_NOT_RUN',scope='Timing pilot, not an independent accuracy benchmark'))
    print(json.dumps(manifests),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--side',type=int,default=512);a=p.parse_args();prepare(a.root,a.side)
