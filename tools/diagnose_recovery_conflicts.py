"""Isolated wider-context presence/geometry recheck, never edits production.

Waits for the timing queue to release the GPU. Results are AI review evidence,
not human calibration labels or automatic permission to relabel city events.
"""
import argparse,json,time,sqlite3
from pathlib import Path
from shapely.affinity import translate
from urban_monitor.submeter.full_delivery import Job,decode,review_image,save
from urban_monitor.submeter.visual_review import Reviewer,OBJECT_PROMPT


def run(root,limit=16):
    root=Path(root).resolve()
    while True:
        status=json.loads((root/'RECOVERY_STATUS.json').read_text())
        if status.get('stage')=='C_PILOTS_MEASURED_REQUIRES_REVIEW':break
        time.sleep(30)
    cfg=json.loads((root/'outputs/full_delivery_v6/REPAIRED_MANIFEST.json').read_text());cfg['output']='outputs/focused_conflict_review_20261204'
    out=root/cfg['output'];out.mkdir(exist_ok=True);path=out/'MANIFEST.json';save(path,cfg)
    j=Job(path);reviewer=Reviewer(j);results=[]
    try:
        queue=json.loads((root/'RECOVERY_PILOTS.json').read_text())
        for manifest in queue['manifests']:
            manifest=Path(manifest);selection=json.loads((manifest.parent/'SELECTION.json').read_text());dx,dy=selection['source_window'][:2]
            pilot=json.loads(manifest.read_text());dbpath=root/pilot['output']/'governance.sqlite'
            with sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True) as db:
                db.row_factory=sqlite3.Row;cases=[]
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='recovery'").fetchone():
                    for r in db.execute("SELECT * FROM recovery WHERE status!='RECOVERED'"):
                        # Ask every observed epoch separately; unchanged ground
                        # across dates must not be interpreted as stable roofs.
                        for e in cfg['epochs']:cases.append(dict(kind='presence_geometry_conflict',key=r['target'],epoch=e['label'],geometry=bytes(r['geom']),prior=json.loads(r['reason'])))
                for r in db.execute("SELECT * FROM objects WHERE retained=1 AND json_extract(meta,'$.geometry_repair_required')=1"):
                    cases.append(dict(kind='geometry_repair_conflict',key=str(r['uid']),epoch=r['epoch'],geometry=bytes(r['raw']),prior=json.loads(r['meta']).get('visual_review')))
            for case in cases:
                if len(results)>=limit:break
                g=translate(decode(case.pop('geometry')),xoff=dx,yoff=dy)
                im=review_image(j,[e['label'] for e in cfg['epochs']],g,g,context=4)
                prompt=OBJECT_PROMPT+' Judge only period '+case['epoch']+'. The other dates are context. First establish that a constructed horizontal roof is actually visible. Unchanged ground, vegetation, road edges, field beds, or an unchanged yellow contour are not proof of a stable building. A visible wall alone is not a roof. Do not assume the prior candidate was a building. Use the larger unannotated surroundings to distinguish these cases.'
                target=manifest.parent.name+'_'+case['key']+'_'+case['epoch']
                answer=reviewer.ask(im,prompt,'object',target)
                results.append(dict(pilot=manifest.parent.name,**case,answer=answer))
                save(out/'RESULT.json',dict(status='RUNNING',results=results,human_ground_truth=False,production_modified=False))
            if len(results)>=limit:break
        save(out/'RESULT.json',dict(status='COMPLETE',results=results,human_ground_truth=False,production_modified=False,automatic_promotion=False))
    finally:j.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--limit',type=int,default=16);a=p.parse_args();run(a.root,a.limit)
