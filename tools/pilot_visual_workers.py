"""Run one review backend on a frozen, isolated set of production objects.

This never updates the source production database. Use separate output folders
for serial and concurrent arms, then compare their semantic/geometry results.
"""
import argparse,hashlib,json,sqlite3,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    for name in ('manifest','output','selection'):p.add_argument('--'+name,required=True)
    p.add_argument('--validation');a=p.parse_args()
    from urban_monitor.submeter.full_delivery import Job,save
    from urban_monitor.submeter.visual_review import run_review
    cfg=json.loads(Path(a.manifest).read_text());production=Path(cfg['root'])/cfg['output']
    selection=Path(a.selection)
    if not selection.exists():
        db=sqlite3.connect('file:'+str(production/'governance.sqlite')+'?mode=ro',uri=True)
        ids=[r[0] for r in db.execute('SELECT uid FROM objects WHERE reviewed=0 ORDER BY uid LIMIT 32')];db.close()
        if len(ids)!=32:raise ValueError('Need 32 unrevised production objects')
        save(selection,dict(uids=ids,production=str(production),manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()))
    selected=json.loads(selection.read_text())
    assert selected['manifest_sha256']==hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()
    cfg['output']=a.output
    out=Path(cfg['root'])/a.output
    if out.resolve()==production.resolve() or (out/'governance.sqlite').exists():raise ValueError('Pilot must have a new isolated database')
    out.mkdir(parents=True,exist_ok=True)
    if a.validation:
        receipt=Path(a.validation);result=json.loads(receipt.read_text())
        cfg.update(visual_workers=result['workers'],visual_workers_validation=str(receipt),visual_workers_validation_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
    else:cfg['visual_workers']=1
    manifest=out/'MANIFEST.json';save(manifest,cfg);j=Job(manifest)
    source=sqlite3.connect('file:'+str(production/'governance.sqlite')+'?mode=ro',uri=True)
    rows=source.execute('SELECT * FROM objects WHERE uid IN ('+','.join('?'*len(selected['uids']))+') ORDER BY uid',selected['uids']).fetchall()
    source.close()
    for row in rows:j.db.execute('INSERT INTO objects VALUES ('+','.join('?'*len(row))+')',row)
    j.db.execute('UPDATE objects SET reviewed=0');j.db.commit()
    start=time.perf_counter();run_review(j,'object_review');elapsed=time.perf_counter()-start
    results=[]
    for row in j.db.execute('SELECT * FROM objects ORDER BY uid'):
        meta=json.loads(row['meta']);answer=meta['visual_review']
        results.append(dict(uid=row['uid'],reviewed=row['reviewed'],retained=row['retained'],clean_sha256=hashlib.sha256(row['clean']).hexdigest(),geom_sha256=hashlib.sha256(row['geom']).hexdigest(),repair_required=meta['geometry_repair_required'],decision={k:answer.get(k) for k in ['candidate_class','roof_coverage','building','geometry','geometry_sufficient','facade_remaining','roof_missing']},confidence_ge07=answer['confidence']>=.7,confidence_ge08=answer['confidence']>=.8))
    save(out/'PILOT.json',dict(workers=cfg['visual_workers'],seconds=elapsed,count=len(results),results=results,selection_sha256=hashlib.sha256(selection.read_bytes()).hexdigest(),independent_accuracy_certified=False))
    j.close()


if __name__=='__main__':main()
