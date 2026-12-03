"""Seeded, reproducible review samples; human labels stay blank until supplied.

No production decisions are changed. AI/VLM answers must not populate the human
columns. The sample is stratified by reason and carries raw calibration axes.
"""
import argparse,csv,json,random,sqlite3,math
from types import SimpleNamespace
import rasterio
from pathlib import Path
from urban_monitor.submeter.full_delivery import decode,review_image,Job


def wilson(errors,total,z=1.959963984540054):
    if not total:return None
    p=errors/total;d=1+z*z/total;center=(p+z*z/(2*total))/d
    radius=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/d
    return max(0,center-radius),min(1,center+radius)


def prepare(manifest,destination,per_stratum=100):
    manifest=Path(manifest);cfg=json.loads(manifest.read_text());source=Path(cfg['root'])/cfg['output'];out=Path(destination)
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    (out/'images').mkdir()
    with rasterio.open(cfg['epochs'][0]['source']) as src:
        render=SimpleNamespace(width=src.width,height=src.height,by_year={e['label']:e for e in cfg['epochs']})
    db=sqlite3.connect('file:'+str(source/'governance.sqlite')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
    rng=random.Random(20261204);pools={};counts={}
    for row in db.execute('SELECT uid,epoch,origin,meta FROM objects WHERE reviewed=0 ORDER BY uid'):
        meta=json.loads(row['meta']);reasons=set(meta['review_reasons'])
        if row['origin']=='SUPPLEMENT':key='supplement'
        elif 'facade_disagreement' in reasons:key='facade_conflict'
        elif 'tiny' in reasons:key='tiny_semantic'
        elif reasons=={'semantic_disagreement'}:key='semantic_only'
        elif 'large_or_merged' in reasons:key='large_or_merged'
        else:key='other'
        counts[key]=counts.get(key,0)+1;pool=pools.setdefault(key,[])
        if len(pool)<per_stratum:pool.append(dict(row))
        else:
            i=rng.randrange(counts[key])
            if i<per_stratum:pool[i]=dict(row)
    fields=['uid','epoch','stratum','origin','roof','context2','facade','area_m2','near_b0_16px','human_building','human_geometry_ok','human_reviewer','human_reason']
    with (out/'HUMAN_LABELS.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        selected=[]
        for key,pool in pools.items():
            for r in pool:
                meta=json.loads(r['meta']);stats=meta['stats'];source_row=db.execute('SELECT raw,clean FROM objects WHERE uid=?',(r['uid'],)).fetchone();g=decode(source_row[0]);a,b,c,d=g.bounds
                neighbors=db.execute("SELECT o.raw FROM objects o JOIN object_index i ON o.uid=i.uid WHERE o.epoch=? AND o.origin='B0' AND o.uid!=? AND i.x1>=? AND i.x0<=? AND i.y1>=? AND i.y0<=?",(r['epoch'],r['uid'],a-16,c+16,b-16,d+16))
                near=any(g.distance(decode(n[0]))<=16 for n in neighbors)
                data=dict(uid=r['uid'],epoch=r['epoch'],stratum=key,origin=r['origin'],roof=stats['roof'],context2=stats['context'],facade=stats['facade'],area_m2=meta['raw_area_m2'],near_b0_16px=int(near))
                writer.writerow(data);selected.append(data)
                review_image(render,[e['label'] for e in cfg['epochs']],g,decode(source_row[1])).save(out/'images'/f"{r['uid']}.jpg",quality=95)
    (out/'SELECTION.json').write_text(json.dumps(dict(seed=20261204,source_manifest=str(manifest),population=counts,samples=selected,human_labels_present=False,automatic_promotion_allowed=False,wilson_zero_errors_n100=wilson(0,100),wilson_zero_errors_n200=wilson(0,200)),indent=2))
    page='''<!doctype html><meta charset="utf-8"><title>Independent human calibration</title><style>body{font:16px system-ui;max-width:1050px;margin:auto;background:#eee}article{background:white;padding:14px;margin:20px 0}img{width:768px;max-width:100%;display:block}select,input,button{font-size:17px;margin:5px}header{position:sticky;top:0;background:#fff;padding:12px}</style><header><h1>Independent human calibration</h1><p>Inspect the starred target epoch and the raw/clean outlines. Other periods are context. These are unlabeled candidates, not GT. Do not copy VLM answers into human fields.</p><label>Reviewer <input id="reviewer"></label><button onclick="download()">Download reviewed CSV</button><span id="count"></span></header><main></main><script>
const samples=__SAMPLES__; const key='human-calibration-'+location.pathname;let decisions=JSON.parse(localStorage.getItem(key)||'{}');
function persist(){localStorage.setItem(key,JSON.stringify(decisions));document.querySelector('#count').textContent=Object.values(decisions).filter(d=>d.building&&d.reviewer).length+'/'+samples.length;}
for(const r of samples){let a=document.createElement('article');a.innerHTML='<h3>UID '+r.uid+' | epoch '+r.epoch+' | '+r.stratum+'</h3><img loading="lazy" src="images/'+r.uid+'.jpg"><label>Building <select data-f="building"><option value="">unreviewed</option><option>building</option><option>nonbuilding</option><option>uncertain</option></select></label><label>Clean geometry <select data-f="geometry"><option value="">unreviewed</option><option>correct</option><option>incorrect</option><option>uncertain</option></select></label><input data-f="reason" placeholder="visible evidence">';for(const el of a.querySelectorAll('[data-f]')){el.value=(decisions[r.uid]||{})[el.dataset.f]||'';el.onchange=()=>{decisions[r.uid]={...(decisions[r.uid]||{}),[el.dataset.f]:el.value,reviewer:document.querySelector('#reviewer').value};persist();};}document.querySelector('main').append(a);}
function download(){let q=x=>'"'+String(x??'').replaceAll('"','""')+'"';let lines=[['uid','epoch','stratum','human_building','human_geometry_ok','human_reviewer','human_reason']];for(const r of samples){let d=decisions[r.uid]||{};lines.push([r.uid,r.epoch,r.stratum,d.building,d.geometry,d.reviewer,d.reason]);}let b=new Blob(['\\ufeff'+lines.map(r=>r.map(q).join(',')).join('\\r\\n')],{type:'text/csv;charset=utf-8'});let a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='HUMAN_LABELS_REVIEWED.csv';a.click();}persist();</script>'''
    (out/'review.html').write_text(page.replace('__SAMPLES__',json.dumps(selected)),encoding='utf-8')
    print(json.dumps(dict(population=counts,selected=len(selected),human_labels_present=False)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--per-stratum',type=int,default=100);a=p.parse_args();prepare(a.manifest,a.output,a.per_stratum)
