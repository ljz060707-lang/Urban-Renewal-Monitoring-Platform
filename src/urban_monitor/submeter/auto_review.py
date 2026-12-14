"""Deterministic governance review (no visual model).

Selected by manifest ``review_mode == 'deterministic'``.  Replaces the visual
object/geometry/event review stages with evidence-tiered, auditable decisions:

* every candidate keeps the system's current best geometry (B0 + E3 clean cut);
  nothing is deleted, nothing is invented;
* every object and event gets a confidence tier and the evidence that produced it;
* the decisions are NOT visually confirmed and NOT validated against independent
  ground truth.  The visual reviewer was measured to over-call buildings (20/24
  non-building probes accepted), so its answers are not used as arbiter.

Tiers (objects): A = roof>=0.90, context>=0.80, area>=20 m2; B = roof>=0.75 and
context>=0.50; C = remaining B0 candidates; S = supplement (omission) candidates.
Events inherit the weakest linked object tier; additions/demolitions below 20 m2
are tier C.  Event states are always one of stable/addition/demolition.
"""
from __future__ import annotations
import json

MODE = 'DETERMINISTIC_NO_VLM'
BASIS = 'B0/E3/context evidence and temporal overlap; no visual confirmation; not GT-validated'
_RANK = {'A': 0, 'B': 1, 'C': 2, 'S': 3}

OBJECT_TIER_SQL = """CASE
 WHEN origin='SUPPLEMENT' THEN 'S'
 WHEN origin='RECOVERY' THEN 'S'
 WHEN json_extract(meta,'$.stats.roof')>=0.90 AND json_extract(meta,'$.stats.context')>=0.80 AND json_extract(meta,'$.raw_area_m2')>=20 THEN 'A'
 WHEN json_extract(meta,'$.stats.roof')>=0.75 AND json_extract(meta,'$.stats.context')>=0.50 THEN 'B'
 ELSE 'C' END"""


def object_review(j):
    j.db.execute("CREATE TABLE IF NOT EXISTS recovery(target TEXT PRIMARY KEY,epoch TEXT,geom BLOB,reason TEXT,status TEXT DEFAULT 'PENDING')")
    n = j.db.execute('SELECT count(*) FROM objects WHERE reviewed=0').fetchone()[0]
    j.db.execute(f"""UPDATE objects SET reviewed=1,
        meta=json_set(meta,'$.auto_review',json_object('mode','{MODE}','tier',{OBJECT_TIER_SQL},'basis','{BASIS}'))
        WHERE reviewed=0""")
    j.db.commit()
    j.progress('object_review_auto', dict(objects_marked=n))


def geometry_review(j):
    """Keep the E3-clean geometry for objects a prior visual pass flagged for repair."""
    n = j.db.execute("UPDATE objects SET meta=json_set(meta,'$.geometry_repair_required',json('false'),"
                     "'$.geometry_repair_waived',?) WHERE retained=1 AND json_extract(meta,'$.geometry_repair_required')=1",
                     (MODE + '_KEEP_E3_CLEAN_GEOMETRY',)).rowcount
    j.db.commit()
    j.progress('geometry_review_auto', dict(repairs_waived=n))


def _tiers(j):
    return {r[0]: r[1] for r in j.db.execute(f'SELECT uid,{OBJECT_TIER_SQL} FROM objects')}


def event_review(j):
    tiers = _tiers(j)
    rows = list(j.db.execute('SELECT eid,state,before_ids,after_ids,meta FROM events WHERE reviewed=0'))
    for r in rows:
        ids = json.loads(r['before_ids']) + json.loads(r['after_ids'])
        worst = max((tiers.get(i, 'C') for i in ids), key=_RANK.get, default='C')
        meta = json.loads(r['meta'])
        area = max(meta.get('before_area_m2', 0.0), meta.get('after_area_m2', 0.0))
        tier = worst
        if r['state'] != 'stable' and area < 20:
            tier = max(tier, 'C', key=_RANK.get)
        meta['auto_review'] = dict(mode=MODE, tier=tier, basis=BASIS, linked_objects=len(ids), max_area_m2=area)
        j.db.execute('UPDATE events SET reviewed=1,meta=? WHERE eid=?', (json.dumps(meta), r['eid']))
    j.db.commit()
    j.progress('event_review_auto', dict(events_marked=len(rows)))


def run_auto_review(j, stage):
    {'object_review': object_review, 'geometry_review': geometry_review, 'event_review': event_review}[stage](j)


def tier_summary(db):
    """Counts of retained objects and events per tier, for the delivery receipt."""
    out = {'objects': {}, 'events': {}}
    for r in db.execute(f'SELECT {OBJECT_TIER_SQL},count(*) FROM objects WHERE retained=1 GROUP BY 1'):
        out['objects'][r[0]] = r[1]
    for r in db.execute("SELECT json_extract(meta,'$.auto_review.tier'),state,count(*) FROM events GROUP BY 1,2"):
        out['events'].setdefault(str(r[0]), {})[r[1]] = r[2]
    return out
