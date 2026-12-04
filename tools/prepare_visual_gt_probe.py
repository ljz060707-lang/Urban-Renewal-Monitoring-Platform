"""Prepare a small existing-GT validation probe without touching Test data.

WHU validation labels supervise presence only; this is not Xi'an calibration,
not facade/temporal GT, and not an accuracy estimate for the natural population.
One target per source tile, balanced positive/negative for diagnostic comparison.
"""
import argparse,hashlib,json,random
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import rasterio
from PIL import Image
from shapely.geometry import box
from urban_monitor.submeter.full_delivery import review_image,save
from urban_monitor.building_foundation_v2.data import load_whu_building_mask


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(split_root,destination,per_class=24,seed=20261204):
    split_root=Path(split_root).resolve();out=Path(destination)
    if split_root.name not in ('val','train'):raise ValueError('Only explicit train/val roots allowed; Test is locked')
    if out.exists():raise FileExistsError(out)
    files=sorted((split_root/'image').glob('*.tif'));random.Random(seed).shuffle(files)
    if not files:raise FileNotFoundError('No split images')
    out.mkdir(parents=True);samples=[];counts={0:0,1:0};rng=random.Random(seed)
    for source in files:
        label=split_root/'label'/source.name
        if not label.exists():raise FileNotFoundError(label)
        with rasterio.open(source) as ds:
            width,height=ds.width,ds.height
        mask=load_whu_building_mask(label)>0
        if mask.shape!=(height,width):raise ValueError('Image/GT dimensions differ')
        windows=[(x,y) for y in range(16,height-80,32) for x in range(16,width-80,32)];rng.shuffle(windows)
        for x,y in windows:
            patch=mask[y:y+64,x:x+64];fraction=float(patch.mean())
            positive=int(fraction>=.5)
            if fraction>0 and not positive:continue
            if not positive and mask[y-8:y+72,x-8:x+72].any():continue
            if counts[positive]>=per_class:continue
            uid=source.stem;render=SimpleNamespace(width=width,height=height,by_year={'WHU':{'source':str(source)}})
            im=review_image(render,['WHU'],box(x,y,x+64,y+64),box(x,y,x+64,y+64));path=out/(uid+'.jpg');im.save(path,quality=95)
            gt=out/(uid+'_gt.png');Image.fromarray(patch.astype('uint8')*255).save(gt)
            samples.append(dict(id=uid,image=path.name,image_sha256=digest(path),gt_patch=gt.name,gt_patch_sha256=digest(gt),gt_building_present=bool(positive),gt_fraction=fraction,source_image=str(source),source_image_sha256=digest(source),source_label=str(label),source_label_sha256=digest(label),source_window=[x,y,64,64],split=split_root.name))
            counts[positive]+=1;break
        if all(v>=per_class for v in counts.values()):break
    if counts!={0:per_class,1:per_class}:raise ValueError('Insufficient supported GT strata: '+str(counts))
    save(out/'SELECTION.json',dict(samples=samples,seed=seed,counts=counts,source_tiles=len(samples),label_codec='WHU_VISIBLE_WHITE_BINARY_PIL_V1',label_source='Existing WHU split annotations; not newly supplied human city labels',test_read=False,city_calibration=False,automatic_promotion=False))
    print(json.dumps(dict(samples=len(samples),counts=counts,test_read=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--split-root',required=True);p.add_argument('--output',required=True);p.add_argument('--per-class',type=int,default=24);a=p.parse_args();prepare(a.split_root,a.output,a.per_class)
