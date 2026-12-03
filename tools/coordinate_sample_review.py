"""Reproducible 200-object three-epoch coordinate review sheets; no auto labels."""
import argparse,json,random,sqlite3
from pathlib import Path
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
from PIL import Image,ImageDraw
from urban_monitor.submeter.full_delivery import decode


def build(manifest,output,count=200):
    cfg=json.loads(Path(manifest).read_text());out=Path(output)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);db=sqlite3.connect('file:'+str(Path(cfg['root'])/cfg['output']/'governance.sqlite')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    candidates=[r[0] for r in db.execute("SELECT uid FROM objects WHERE origin='SUPPLEMENT' ORDER BY uid")]
    chosen=random.Random(20261204).sample(candidates,min(count,len(candidates)));rows=[]
    datasets={e['label']:rasterio.open(e['source']) for e in cfg['epochs']}
    try:
        pages=[]
        for index,uid in enumerate(chosen):
            r=db.execute('SELECT * FROM objects WHERE uid=?',(uid,)).fetchone();g=decode(r['raw']);meta=json.loads(r['meta']);a,b,c,d=g.bounds
            side=max(64,c-a+16,d-b+16);cx=(a+c)/2;cy=(b+d)/2;x=max(0,min(next(iter(datasets.values())).width-side,cx-side/2));y=max(0,min(next(iter(datasets.values())).height-side,cy-side/2));win=Window(x,y,side,side)
            tile=Image.new('RGB',(384,160),'#202020');draw=ImageDraw.Draw(tile)
            draw.text((4,2),f"uid={uid} epoch={r['epoch']} pixels={meta['stats']['pixels']}",fill='white')
            for n,(year,ds) in enumerate(datasets.items()):
                image=Image.fromarray(ds.read([1,2,3],window=win,out_shape=(3,128,128),resampling=Resampling.nearest).transpose(1,2,0));p=ImageDraw.Draw(image)
                polygons=[g] if g.geom_type=='Polygon' else [z for z in g.geoms if z.geom_type=='Polygon']
                for poly in polygons:p.line([((xx-x)*128/side,(yy-y)*128/side) for xx,yy in poly.exterior.coords],fill='yellow',width=1)
                tile.paste(image,(n*128,30));draw.text((n*128+4,17),year+(' *' if year==r['epoch'] else ''),fill='cyan')
            if index%20==0:page=Image.new('RGB',(1536,800),'#202020');pages.append(page)
            page.paste(tile,((index%4)*384,((index%20)//4)*160))
            rows.append(dict(uid=uid,epoch=r['epoch'],bounds=list(g.bounds),window=list(win.flatten()),source_pixels=meta['stats']['pixels'],area_m2=meta['raw_area_m2']))
        for i,page in enumerate(pages):page.save(out/f'sheet_{i+1:02d}.jpg',quality=95)
        (out/'SAMPLES.json').write_text(json.dumps(dict(seed=20261204,count=len(rows),samples=rows,purpose='Coordinate placement review; not independent GT labels'),indent=2))
    finally:
        for ds in datasets.values():ds.close()
    print(json.dumps(dict(count=len(rows),sheets=len(pages))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--count',type=int,default=200);a=p.parse_args();build(a.manifest,a.output,a.count)
