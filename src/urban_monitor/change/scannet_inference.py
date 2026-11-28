"""Dated, grid-preserving candidate inference: python -m ...scannet_inference."""
from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .models.scannet_adapter import SCanNetSecondAdapter, sha256


def read_rgb(path):
    path=Path(path)
    if path.suffix.lower() in ('.tif','.tiff'):
        import rasterio
        with rasterio.open(path) as src:
            if not src.crs or src.count<3 or any(t!='uint8' for t in src.dtypes[:3]):
                raise ValueError('GeoTIFF requires CRS and three uint8 RGB bands')
            if src.width*src.height>16_777_216:
                raise ValueError('Use AOI clips of at most 16777216 pixels')
            a=src.read([1,2,3]).transpose(1,2,0)
            valid=np.all(src.read_masks([1,2,3])>0,axis=0)
            grid=dict(crs=str(src.crs),transform=list(src.transform)[:6],width=src.width,height=src.height)
        return a,valid,grid
    with Image.open(path) as im:
        if im.mode not in ('RGB','RGBA') or im.width*im.height>16_777_216:
            raise ValueError('Expected RGB/RGBA image within the AOI size limit')
        valid=np.asarray(im.getchannel('A'))>0 if im.mode=='RGBA' else np.ones((im.height,im.width),bool)
        return np.asarray(im.convert('RGB')).copy(),valid,None


def validate_pair(a,b,g1,g2,date1,date2):
    first,second=date.fromisoformat(date1),date.fromisoformat(date2)
    if first==second:raise ValueError('DUPLICATE_EPOCH: actual dates must differ')
    if second<first:raise ValueError('T2 must be later than T1')
    if a.shape!=b.shape or g1!=g2:
        raise ValueError('Input grid/CRS/dimensions differ; explicit co-registration is required')


def run_inference(config_path,t1,t2,date1,date2,output,device='cpu'):
    import torch
    config_path=Path(config_path).resolve()
    config=json.loads(config_path.read_text(encoding='utf-8'))
    if config.get('architecture')!='scannet_second_256' or config.get('status')!='research_candidate':
        raise ValueError('Expected an explicitly registered SCanNet research candidate')
    paths={}
    for name in ('source_root','source_receipt','checkpoint','dependency_path'):
        p=Path(config[name]);paths[name]=p if p.is_absolute() else (config_path.parent/p).resolve()
    a,v1,g1=read_rgb(t1);b,v2,g2=read_rgb(t2)
    validate_pair(a,b,g1,g2,date1,date2)
    folder=Path(output)
    if folder.exists():raise FileExistsError('Use a new output directory to preserve prior results')
    adapter=SCanNetSecondAdapter(**paths,checkpoint_sha256=config['checkpoint_sha256'],device=device)
    valid=v1&v2;h,w=valid.shape
    names=('binary_change','new_building','demolition','semantic_t1','semantic_t2')
    result={k:np.full((h,w),255,dtype='uint8') for k in names}
    for y in range(0,h,256):
        for x in range(0,w,256):
            dy,dx=min(256,h-y),min(256,w-x)
            aa=np.zeros((256,256,3),dtype='uint8');bb=aa.copy()
            vv=np.zeros((256,256),bool)
            aa[:dy,:dx]=a[y:y+dy,x:x+dx];bb[:dy,:dx]=b[y:y+dy,x:x+dx]
            vv[:dy,:dx]=valid[y:y+dy,x:x+dx]
            if not vv.any():continue
            pred=adapter.predict_tiles(torch.from_numpy(aa.transpose(2,0,1).copy())[None],
                                       torch.from_numpy(bb.transpose(2,0,1).copy())[None],torch.from_numpy(vv)[None])
            for k in names:
                tile=pred[k][0].cpu().numpy().astype('uint8');tile[~vv]=255
                result[k][y:y+dy,x:x+dx]=tile[:dy,:dx]
    folder.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(folder/'candidate_masks.npz',valid=valid,**result)
    if g1:
        import rasterio
        from affine import Affine
        with rasterio.open(folder/'candidate_masks.tif','w',driver='GTiff',width=w,height=h,count=len(names),
                           dtype='uint8',crs=g1['crs'],transform=Affine(*g1['transform']),nodata=255,compress='deflate') as dst:
            for i,k in enumerate(names,1):dst.write(result[k],i);dst.set_band_description(i,k)
    receipt=dict(status='research_candidate',architecture=config['architecture'],
        checkpoint_sha256=adapter.checkpoint_sha256,config_sha256=sha256(config_path),
        inputs={str(Path(p).resolve()):sha256(p) for p in (t1,t2)},
        acquisition_date1=date1,acquisition_date2=date2,grid=g1,valid_pixels=int(valid.sum()),
        inference_gt_read=False,stable_building_head=False,physical_event_qualified=False,
        preprocessing='fixed SECOND epoch-specific RGB uint8 mean/std;256 tiles;zero-pad partial tiles',
        semantics='classes1..6 conditional predictions;class0 excluded;not qualified unchanged-building masks',
        artifacts={p.name:sha256(p) for p in folder.iterdir() if p.is_file()},
        created=datetime.now(timezone.utc).isoformat())
    (folder/'INFERENCE_RECEIPT.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('config','t1','t2','date1','date2','output'):p.add_argument('--'+key,required=True)
    p.add_argument('--device',default='cpu');a=p.parse_args()
    print(json.dumps(run_inference(a.config,a.t1,a.t2,a.date1,a.date2,a.output,a.device),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
