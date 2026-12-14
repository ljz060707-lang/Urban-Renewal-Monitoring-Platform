"""Find three-epoch transitions that merit joint visual review."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import time

from shapely import from_wkb, make_valid
from shapely.strtree import STRtree


def report(folder, **payload):
    path = folder / "TEMPORAL_SCREEN.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    tmp.replace(path)


def metric_area(before, after):
    areas = [max(0, float(x or 0)) for x in (before, after)]
    return min(areas), max(areas)


def middle_observations(db):
    db.executescript("""
        CREATE TABLE adjacent_before(uid INTEGER PRIMARY KEY, eid INTEGER, state TEXT, a REAL, b REAL);
        CREATE TABLE adjacent_after(uid INTEGER PRIMARY KEY, eid INTEGER, state TEXT, a REAL, b REAL);
        INSERT INTO adjacent_before
        SELECT j.value,eid,state,json_extract(meta,'$.before_area_m2'),json_extract(meta,'$.after_area_m2')
        FROM src.events e,json_each(e.after_ids) j WHERE pair='2018_2019';
        INSERT INTO adjacent_after
        SELECT j.value,eid,state,json_extract(meta,'$.before_area_m2'),json_extract(meta,'$.after_area_m2')
        FROM src.events e,json_each(e.before_ids) j WHERE pair='2019_2020';
    """)
    nleft, nright, joined = db.execute("""SELECT
        (SELECT count(*) FROM adjacent_before),(SELECT count(*) FROM adjacent_after),
        (SELECT count(*) FROM adjacent_before JOIN adjacent_after USING(uid))
    """).fetchone()
    if not joined or nleft != joined or nright != joined:
        raise ValueError(f"Middle-epoch observation conservation failed: {nleft}, {nright}, {joined}")
    kinds = dict(db.execute("""
        SELECT l.state || '->' || r.state,count(*)
        FROM adjacent_before l JOIN adjacent_after r USING(uid) GROUP BY l.state,r.state
    """))
    proposals = []
    for uid,left,right,ls,rs,la,lb,ra,rb in db.execute("""
        SELECT uid,l.eid,r.eid,l.state,r.state,l.a,l.b,r.a,r.b
        FROM adjacent_before l JOIN adjacent_after r USING(uid)
    """):
        low_l,high_l = metric_area(la,lb)
        low_r,high_r = metric_area(ra,rb)
        area = max(high_l,high_r)
        distortion = max(high_l/max(low_l,.1),high_r/max(low_r,.1))
        if ls=="addition" and rs=="demolition":
            proposals.append(("middle_only",left,right,uid,area,None,math.log1p(area)+2))
        elif ls==rs=="stable" and distortion>=3:
            proposals.append(("stable_area_jump",left,right,uid,area,None,
                              math.log1p(area)+min(math.log(distortion),3)))
    return joined,kinds,proposals


def interrupted_observations(db, folder, joined, start):
    def load(pair, state):
        return [(eid, float(area or 0), from_wkb(wkb)) for eid,area,wkb in db.execute("""
            SELECT eid,max(coalesce(json_extract(meta,'$.before_area_m2'),0),
                           coalesce(json_extract(meta,'$.after_area_m2'),0)),geom
            FROM src.events WHERE pair=? AND state=?
        """,(pair,state))]
    left = load("2018_2019","demolition")
    right = load("2019_2020","addition")
    tree = STRtree([r[2] for r in right])
    sizes = [r[2].area for r in right]
    counts = Counter()
    proposals = []
    for i,(left_id,a,g) in enumerate(left,1):
        for index in tree.query(g):
            right_id,b,h = right[index]
            lower = min(g.area,sizes[index])
            upper = max(g.area,sizes[index])
            if lower<=0 or lower/upper<.2:
                continue
            if not g.is_valid:
                g = make_valid(g)
            if not h.is_valid:
                h = make_valid(h)
            overlap = g.intersection(h).area
            iou = overlap/(g.area+h.area-overlap)
            if iou>=.35:
                area = max(a,b)
                proposals.append(("middle_gap",left_id,right_id,None,area,iou,math.log1p(area)+3*iou))
                counts["high_overlap_pairs"]+=1
        if i%5000==0:
            report(folder,status="spatial_join",middle_observations=joined,demolition_scanned=i,
                   demolition_total=len(left),addition_total=len(right),elapsed_s=time.monotonic()-start)
    return proposals,dict(counts,demolition_total=len(left),addition_total=len(right))


def screen(source, out):
    started = time.monotonic()
    out.mkdir(parents=True,exist_ok=True)
    pending = out/"temporal_rank.working.sqlite"
    final = out/"temporal_rank.sqlite"
    if pending.exists() or final.exists():
        raise FileExistsError(f"Temporal screen already exists in {out}")
    seal = hashlib.sha256((source/"DELIVERY.json").read_bytes()).hexdigest()
    report(out,status="checking_middle_lineage")
    with closing(sqlite3.connect(pending, uri=True)) as db:
        db.execute("ATTACH DATABASE ? AS src",((source/"governance.sqlite").resolve().as_uri()+"?mode=ro",))
        joined,transitions,items = middle_observations(db)
        gaps,gap_report = interrupted_observations(db,out,joined,started)
        items.extend(gaps)
        db.executescript("""
            CREATE TABLE binding(digest TEXT PRIMARY KEY);
            CREATE TABLE candidates(kind TEXT NOT NULL, early_event INTEGER NOT NULL,
                late_event INTEGER NOT NULL, middle_uid INTEGER, area_m2 REAL,
                overlap_iou REAL, priority REAL);
            CREATE INDEX candidate_priority ON candidates(kind,priority DESC);
        """)
        db.execute("INSERT INTO binding VALUES (?)",(seal,))
        db.executemany("INSERT INTO candidates VALUES(?,?,?,?,?,?,?)",items)
        db.executescript("""
            CREATE TABLE event_rank AS SELECT eid,max(priority) AS priority FROM (
                SELECT early_event AS eid,priority FROM candidates WHERE kind!='stable_area_jump'
                UNION ALL
                SELECT late_event AS eid,priority FROM candidates WHERE kind!='stable_area_jump'
            ) GROUP BY eid;
            CREATE UNIQUE INDEX temporal_event_rank_eid ON event_rank(eid);
        """)
        counts = dict(db.execute("SELECT kind,count(*) FROM candidates GROUP BY kind"))
        db.commit()
        if db.execute("PRAGMA quick_check").fetchone()[0]!="ok":
            raise ValueError("Temporal rank did not pass SQLite audit")
    pending.rename(final)
    report(out,status="complete",delivery_sha256=seal,middle_observations=joined,original_transitions=transitions,
           candidates=counts,elapsed_s=time.monotonic()-started,**gap_report)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    options = parser.parse_args()
    try:
        screen(options.source,options.output)
    except Exception as exc:
        report(options.output,status="error",message=str(exc))
        raise
