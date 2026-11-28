"""Read native raster metadata from existing development AOIs; no Test reads."""
import json
from pathlib import Path

import numpy as np
from pyproj import Geod, Transformer
import rasterio
import train_native_presence_encoder_v2 as run

OUT=run.m.ROOT/'docs/validation/stable_tiny_20261129/NATIVE_RESOLUTION.json'


def main():
    records=json.loads(run.prior.t.PREP.read_text(encoding='utf-8'))
    rows=json.loads((run.m.b.OLD/'manifest.json').read_text(encoding='utf-8'))
    chosen={}
    for r in records:
        chosen.setdefault(('train',r['receipt']['aoi']),r['row']['sources'][0])
    for r in rows:
        if r['dataset']=='sn7' and r['split']=='validation':chosen.setdefault(('validation',r['id'].rsplit('_',6)[0]),r['sources'][0])
    assert len(chosen)==37
    geod=Geod(ellps='WGS84');results=[]
    for (split,aoi),path in sorted(chosen.items()):
        with rasterio.open(path) as source:
            assert source.crs
            transform=Transformer.from_crs(source.crs,'EPSG:4326',always_xy=True)
            centers=[source.transform*(source.width/2+dx,source.height/2+dy) for dx,dy in [(0,0),(1,0),(0,1)]]
            p=[transform.transform(*point) for point in centers]
            x=abs(geod.inv(*p[0],*p[1])[2]);y=abs(geod.inv(*p[0],*p[2])[2])
            results.append(dict(split=split,aoi=aoi,source=str(path),crs=str(source.crs),width=source.width,height=source.height,
                gsd_x_m=x,gsd_y_m=y,source_sha256=run.m.b.digest(path)))
    x=[r['gsd_x_m'] for r in results];y=[r['gsd_y_m'] for r in results]
    result=dict(complete=True,aoi_count=len(results),train_aois=32,validation_aois=5,
        native_center_spacing_m=dict(x_min=min(x),x_median=float(np.median(x)),x_max=max(x),y_min=min(y),y_median=float(np.median(y)),y_max=max(y)),
        source_rasters=results,test_reads=0,
        scope='One already-used source raster per development AOI. Geodesic pixel-center spacing from metadata; not independent positional accuracy or all-date quality. Eroded tiny fragments are not independent buildings.')
    OUT.parent.mkdir(exist_ok=True);OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(result['native_center_spacing_m'])


if __name__=='__main__':main()
