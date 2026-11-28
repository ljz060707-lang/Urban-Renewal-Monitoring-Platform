"""Render adjacent source months for flagged objects without changing labels."""
from pathlib import Path
import json
import numpy as np
import rasterio
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_sn7_review_20261127_v1'


def main():
    timelines=json.loads((OUT/'OBJECT_TIMELINES.json').read_text('utf8'))
    receipts=[]
    for item in timelines:
        obj=item['objects'][0];target=obj['object_id']
        months=['2019_05','2019_06','2019_07','2019_08','2019_09'] if item['case']=='new_fn.png' else ['2018_04','2018_05','2018_06','2018_08','2019_05']
        records=[v for v in obj['monthly_sequence'] if v['month'] in months]
        ref=next(v for v in records if v['id_present'])
        features=json.loads(Path(ref['source_label']).read_text())['features']
        feature=next(f for f in features if int(f['properties'].get('Id',f['properties'].get('id')))==target)
        geom=feature['geometry'];rings=geom['coordinates'] if geom['type']=='Polygon' else geom['coordinates'][0]
        coords=np.asarray(rings[0]);center=coords.mean(axis=0)
        side=max(80,int(np.ptp(coords,axis=0).max())+40)
        x=max(0,int(center[0]-side/2));y=max(0,int(center[1]-side/2))
        canvas=Image.new('RGB',(320*len(records),680),'white');draw=ImageDraw.Draw(canvas)
        for j,v in enumerate(records):
            lp=Path(v['source_label']);ip=lp.parent.parent/'images_masked'/lp.name.replace('_Buildings.geojson','.tif')
            with rasterio.open(ip) as src:
                # Use the same fixed pixel window for all months, retaining raw imagery.
                im=src.read([1,2,3],window=rasterio.windows.Window(x,y,side,side),boundless=True,fill_value=0).transpose(1,2,0)
            tile=Image.fromarray(im.astype('uint8')).resize((320,320))
            canvas.paste(tile,(j*320,30));canvas.paste(tile,(j*320,360))
            outline=[(j*320+(float(px)-x)*320/side,360+(float(py)-y)*320/side) for px,py in rings[0]]
            draw.line(outline,fill=(255,0,255),width=2)
            draw.text((j*320+4,4),v['month']+' ID='+str(target)+' label='+str(v['id_present']),fill='black')
            draw.text((j*320+4,345),'fixed reference outline; not current GT',fill='black')
        name=item['case'].replace('.png','_monthly.png');canvas.save(OUT/name)
        receipts.append(dict(file=name,case=item['case'],object_id=target,months=[v['month'] for v in records],
            fixed_pixel_window=[x,y,side,side],interpretation='fixed-reference overlay for visual diagnosis, not registration or physical-event verification'))
    (OUT/'MONTHLY_PANELS.json').write_text(json.dumps(receipts,indent=2),encoding='utf8')
    (OUT/'monthly_review.html').write_text('<meta charset="utf-8"><h1>异常对象相邻月份影像</h1><p>上行为原始影像，下面紫色线为同一固定参考轮廓；不是每月GT轮廓，未进行配准。标签ID存在与否不等于真实建筑存在与否。</p>'+''.join('<p>'+r['file']+'</p><img width="1600" src="'+r['file']+'">' for r in receipts),encoding='utf8')


if __name__=='__main__':main()
