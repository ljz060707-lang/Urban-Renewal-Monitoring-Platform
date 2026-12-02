"""Build a small real-image batch for the exact full-area production runner."""
import sys,json
from pathlib import Path
import rasterio
from rasterio.windows import Window
from urban_monitor.submeter.full_delivery import save
from urban_monitor.submeter.raster_objects import objectize
from urban_monitor.submeter.raster_inference import sha
root=Path(sys.argv[1]);cfg=json.loads((root/sys.argv[2]).read_text()) if len(sys.argv)>2 else json.loads((root/'FULL_DELIVERY.json').read_text());smoke_name=sys.argv[3] if len(sys.argv)>3 else 'full_delivery_smoke_v2';cfg['output']='outputs/'+smoke_name;cfg.pop('smoke_export_receipt',None);cfg.pop('coverage_repairs',None);cfg.pop('supporting_files',None);epochs=[]
for e in cfg['epochs']:
    year=e['label'];folder=root/'smoke_inputs'/year;folder.mkdir(parents=True,exist_ok=True);e=e.copy();e['evidence']={};e['sha256']={}
    for key,name in [('source','rgb'),('mask','mask'),('valid','valid'),('roof','roof_score'),('context2','context_2_score'),('context4','context_4_score')]:
        with rasterio.open(root/'pilot'/year/'center'/(name+'.tif')) as src:
            win=Window(256,256,512,512);data=src.read(window=win);profile=src.profile;profile.update(width=512,height=512,transform=src.window_transform(win))
        path=folder/(name+'.tif')
        with rasterio.open(path,'w',**profile) as dst:dst.write(data)
        if key=='source':e['source']=str(path)
        else:e['evidence'][key]=str(path)
        e['sha256'][key]=sha(path)
    with rasterio.open(root/'outputs/governance_pilot_v1'/year/'center/facade_ensemble.tif') as src:
        data=src.read(1,window=win);profile=src.profile;profile.update(width=512,height=512,transform=src.window_transform(win),count=2)
    with rasterio.open(root/'outputs/governance_pilot_v1'/year/'center/facade_disagreement.tif') as src:spread=src.read(1,window=win)
    path=folder/'facade.tif'
    with rasterio.open(path,'w',**profile) as dst:dst.write(data,1);dst.write(spread,2)
    e['facade']=str(path);e['facade_receipt']=str(folder/'COMPLETE.json');save(e['facade_receipt'],dict(identity=dict(source_sha256=e['sha256']['source']),sha256=sha(path)))
    with rasterio.open(e['evidence']['mask']) as src:total=int(src.read(1).sum())
    objectize(e['evidence']['mask'],folder/'objects',year,total,e['sha256']['mask']);e['objects']=str(folder/'objects/roof_components.gpkg');e['sha256']['objects']=sha(e['objects']);epochs.append(e)
cfg['epochs']=epochs;save(root/(smoke_name.upper()+'.json'),cfg)
