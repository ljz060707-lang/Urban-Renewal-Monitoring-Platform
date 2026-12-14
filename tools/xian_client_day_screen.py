"""Read-only raster evidence screen for prioritizing Xi'an client review."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing
from pathlib import Path
import sqlite3
import time

import numpy as np
import rasterio
from rasterio.windows import Window
from shapely import contains_xy, from_wkb
from shapely.ops import unary_union


BLOCK = 1024
SAMPLE = np.array([0.15, 0.5, 0.85])
FIELDS = ("valid", "roof", "context2", "context4", "facade")


def readonly(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    return db


def report(out, **payload):
    tmp = out / "SCREEN.json.tmp"
    tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out / "SCREEN.json")


def load_groups(source, ledger, width, height):
    with closing(readonly(ledger)) as db:
        db.execute("ATTACH DATABASE ? AS src", (source.resolve().as_uri() + "?mode=ro",))
        total = db.execute("SELECT count(*) FROM work").fetchone()[0]
        if not total:
            raise ValueError("The review scope is empty.")
        binding = db.execute("SELECT digest FROM binding").fetchone()[0]
        rows = db.execute("""
            SELECT w.key,w.epoch,w.uid,w.context_eid,o.clean,o.raw,
                   json_extract(o.meta,'$.managed_area_m2'),e.before_ids,e.after_ids
            FROM work w LEFT JOIN src.objects o ON o.uid=w.uid
            LEFT JOIN src.events e ON e.eid=w.eid
        """)
        groups = {}
        for key, epoch, uid, eid, clean, raw, area, before, after in rows:
            if uid is None:
                parents = json.loads(before) + json.loads(after)
                parts, areas = [], []
                for parent in parents:
                    geom, sqm = db.execute("""
                        SELECT raw,json_extract(meta,'$.managed_area_m2')
                        FROM src.objects WHERE uid=?
                    """, (parent,)).fetchone()
                    parts.append(from_wkb(geom))
                    areas.append(sqm or 0)
                geom, area = unary_union(parts), sum(areas)
            else:
                geom = from_wkb(clean) if clean is not None else from_wkb(raw)
                if geom.is_empty:
                    geom = from_wkb(raw)
            if geom.is_empty:
                raise ValueError(f"Missing target geometry for {key}")
            a, b, c, d = geom.bounds
            px, py = np.meshgrid(a + (c-a)*SAMPLE, b + (d-b)*SAMPLE)
            inside = contains_xy(geom, px, py)
            center = geom.representative_point()
            x, y = int(center.x), int(center.y)
            x0, y0 = x//BLOCK*BLOCK, y//BLOCK*BLOCK
            # Keep the 3×3 interior sample local. Widely separated parts use their
            # own associated observations, so this probe is never an area estimate.
            ix, iy = px[inside].astype(int), py[inside].astype(int)
            local = ((ix >= x0) & (ix < x0+BLOCK) & (ix < width) &
                     (iy >= y0) & (iy < y0+BLOCK) & (iy < height))
            points = {(x, y), *zip(ix[local].tolist(), iy[local].tolist())}
            if 0 <= x < width and 0 <= y < height:
                groups.setdefault((epoch, x0, y0), []).append(
                    (key, uid is not None, eid, area or 0, tuple(points), x, y)
                )
            else:
                groups.setdefault((epoch, -1, -1), []).append(
                    (key, uid is not None, eid, area or 0, (), x, y)
                )
    if sum(map(len, groups.values())) != total:
        raise ValueError("Review scope changed while grouping targets.")
    return binding, total, groups


def review_block(datasets, x0, y0, items, facade_threshold):
    if x0 < 0:
        return [(key, eid, area, 0, None, None, None, None, "outside_source",
                 3 + math.log1p(area)) for key, present, eid, area, *_ in items]
    valid = datasets["valid"]
    left, top = max(0, x0-4), max(0, y0-4)
    width = min(valid.width, x0+BLOCK+4)-left
    height = min(valid.height, y0+BLOCK+4)-top
    window = Window(left, top, width, height)
    bands = {name: dataset.read(1, window=window) for name, dataset in datasets.items()}
    out = []
    for key, present, eid, area, points, x, y in items:
        ix = [p[0]-left for p in points]
        iy = [p[1]-top for p in points]
        mask = bands["valid"][iy, ix] > 0
        validity = float(mask.mean())
        roof = context = facade = near = None
        if mask.any():
            roof = float(bands["roof"][iy, ix][mask].mean()) / 255
            context = (float(bands["context2"][iy, ix][mask].mean()) +
                       float(bands["context4"][iy, ix][mask].mean())) / 510
            facade = float(bands["facade"][iy, ix][mask].mean())
            x, y = x-left, y-top
            region = np.s_[max(0, y-4):y+5, max(0, x-4):x+5]
            nearby = bands["valid"][region] > 0
            if nearby.any():
                near = float(np.quantile(bands["roof"][region][nearby], .8)) / 255
        if validity < .75:
            reason, weight = "low_valid_coverage", 2.0
        elif present:
            support = (roof + context) / 2
            weight = max(0, .70-support)*3 + max(0, facade-facade_threshold)*2
            reason = "weak_or_facade" if weight > 0 else "supported_observation"
        else:
            weight = max(0, roof-.35)*3 + max(0, (near or 0)-roof-.20)*2
            reason = "missing_side_or_shift" if weight > 0 else "little_roof_evidence"
        score = weight + math.log1p(area)
        out.append((key, eid, area, validity, roof, context, facade, near, reason, score))
    return out


def screen_strip(task):
    paths, group_items, facade_threshold = task
    with rasterio.Env(GDAL_CACHEMAX=160*1024*1024), ExitStack() as stack:
        datasets = {key: stack.enter_context(rasterio.open(paths[key])) for key in FIELDS}
        out = []
        for x, y, items in group_items:
            out.extend(review_block(datasets, x, y, items, facade_threshold))
    return out


def screen(source, ledger, out, workers, limit_strips):
    start = time.monotonic()
    out.mkdir(exist_ok=True, parents=True)
    report(out, status="grouping")
    cfg = json.loads((source / "REPAIRED_MANIFEST.json").read_text(encoding="utf-8"))
    epochs = {e["label"]: dict(e["evidence"], facade=e["facade"]) for e in cfg["epochs"]}
    with rasterio.open(next(iter(epochs.values()))["valid"]) as ds:
        width, height = ds.width, ds.height
    for paths in epochs.values():
        for key in FIELDS:
            with rasterio.open(paths[key]) as ds:
                if ds.shape != (height, width) or ds.dtypes[0] != ("float32" if key == "facade" else "uint8"):
                    raise ValueError(f"Unexpected raster grid or encoding: {ds.name}")
    binding, total, groups = load_groups(source / "governance.sqlite", ledger, width, height)
    strips = {}
    for (epoch, x, y), items in sorted(groups.items()):
        strips.setdefault((epoch, y), []).append((x, y, items))
    if limit_strips:
        strips = dict(list(strips.items())[::max(1, len(strips)//limit_strips)][:limit_strips])
    tasks = [(epochs[epoch], entries, cfg["facade_threshold"]) for (epoch, _), entries in strips.items()]
    pending = out / "rank.working.sqlite"
    if pending.exists():
        raise FileExistsError(f"Pending screen already exists: {pending}")
    with closing(sqlite3.connect(pending)) as db, ProcessPoolExecutor(max_workers=workers) as pool:
        db.execute("CREATE TABLE binding(digest TEXT PRIMARY KEY)")
        db.execute("INSERT INTO binding VALUES (?)", (binding,))
        db.execute("""CREATE TABLE risk(
            key TEXT PRIMARY KEY, eid INTEGER, area_m2 REAL, valid REAL, roof REAL,
            context REAL, facade REAL, near REAL, reason TEXT, score REAL
        )""")
        done = 0
        report(out, status="screening", screened=done, total=total, workers=workers, elapsed=time.monotonic()-start)
        for i, results in enumerate(pool.map(screen_strip, tasks), 1):
            db.executemany("INSERT INTO risk VALUES(?,?,?,?,?,?,?,?,?,?)", results)
            db.commit()
            done += len(results)
            report(out, status="screening", screened=done, total=total, strips_done=i,
                   strips_total=len(tasks), workers=workers, elapsed=time.monotonic()-start)
        if done != total and not limit_strips:
            raise ValueError(f"Screened {done} of {total}")
        db.execute("CREATE INDEX risk_event ON risk(eid)")
        db.execute("CREATE INDEX risk_score ON risk(score DESC)")
        reasons = dict(db.execute("SELECT reason,count(*) FROM risk GROUP BY reason"))
        db.execute("CREATE TABLE event_rank AS SELECT eid,max(score) AS score FROM risk WHERE eid IS NOT NULL GROUP BY eid")
        db.execute("CREATE UNIQUE INDEX event_rank_eid ON event_rank(eid)")
        db.commit()
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Screen database failed quick_check.")
    pending.replace(out / "rank.sqlite")
    report(out, status="pilot_complete" if limit_strips else "complete", screened=done, total=total,
           reasons=reasons, workers=workers, elapsed=time.monotonic()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit-strips", type=int, default=0)
    arguments = parser.parse_args()
    try:
        screen(arguments.source, arguments.ledger, arguments.out, arguments.workers, arguments.limit_strips)
    except Exception as error:
        report(arguments.out, status="error", message=str(error))
        raise
