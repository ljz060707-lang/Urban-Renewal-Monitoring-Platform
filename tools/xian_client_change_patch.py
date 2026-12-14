"""Materialize change layers that exclude individually confirmed false events."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import sqlite3

from affine import Affine
import fiona
import numpy as np
from pyproj import CRS, Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window
from scipy.ndimage import binary_erosion
from shapely import from_wkb, make_valid
from shapely.affinity import affine_transform, translate
from shapely.geometry import GeometryCollection, Polygon, box, mapping
from shapely.ops import transform, unary_union
from shapely.prepared import prep


CODES = {"stable": 1, "demolition": 3, "addition": 2}
STATEMENT = "客户端视觉复审，未经独立真值验证"
BLOCK = 1024
RASTER_PATCH_SCHEMA = 1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            result.update(chunk)
    return result.hexdigest()


def audited_events(db, decision, sheets):
    confirmed = {}
    for record in decision["remove_events"]:
        eid = record["eid"]
        if eid in confirmed:
            raise ValueError(f"Duplicate event {eid}")
        row = db.execute("SELECT * FROM events WHERE eid=?", (eid,)).fetchone()
        if row is None or row["state"] not in ("addition", "demolition"):
            raise ValueError(f"Source event {eid} is not a change candidate")
        if (row["pair"], row["state"]) != (record["pair"], record["state"]):
            raise ValueError(f"Source identity differs for event {eid}")
        for year, side in zip(row["pair"].split("_"), ("before", "after")):
            actual = set(json.loads(row[side+"_ids"]))
            votes = [vote for vote in record["review"] if vote["epoch"]==year]
            if set(record[side+"_uids"]) != actual or {v["uid"] for v in votes} != (actual or {None}):
                raise ValueError(f"Missing or unexpected evidence for event {eid} in {year}")
            for vote in votes:
                claim = vote["claim_id"]
                if claim not in sheets:
                    raise ValueError(f"Missing verified contact sheet {claim}")
                if (vote["verdict"]!="not_building" or vote["forced"] or
                        vote["image_sha256"]!=sheets[claim] or int(vote["number"]) < 1):
                    raise ValueError(f"Event {eid} lacks a definitive negative vote")
        geom = make_valid(from_wkb(row["geom"]))
        if geom.is_empty or geom.area<=0:
            raise ValueError(f"Missing source geometry for event {eid}")
        meta = json.loads(row["meta"])
        confirmed[eid] = dict(record, geom=geom,
                              registered_area_m2=max(meta["before_area_m2"],meta["after_area_m2"]))
    return confirmed


def state_tile(items, halo, coverage, excluded=()):
    out = np.zeros(coverage.shape, dtype=np.uint8)
    for label, code in CODES.items():
        selected = [geom for eid, state, geom in items if state==label and eid not in excluded]
        if selected:
            mask = rasterize(selected, out_shape=coverage.shape,
                             transform=Affine.translation(halo.col_off,halo.row_off),dtype="uint8")
            out[mask>0] = code
    out[~coverage] = 255
    edge = (out>0)&(out<255)
    outline = (edge & ~binary_erosion(edge)).astype("uint8")
    outline[~coverage] = 255
    return out, outline


def affected_tiles(records, width, height):
    keys = set()
    for record in records:
        for geom in (record["geom"],*record.get("replacement",{}).values()):
            a,b,c,d = geom.bounds
            footprint = prep(geom)
            for y in range(max(0,int(b)-2)//BLOCK, min(height-1,int(d)+2)//BLOCK+1):
                for x in range(max(0,int(a)-2)//BLOCK, min(width-1,int(c)+2)//BLOCK+1):
                    halo = box(x*BLOCK-2,y*BLOCK-2,(x+1)*BLOCK+2,(y+1)*BLOCK+2)
                    if footprint.intersects(halo):
                        keys.add((y,x))
    return sorted(keys)


def raster_event_inventory(events, width, height):
    inventory = {}
    for eid,record in events.items():
        digest = hashlib.sha256(record["state"].encode())
        digest.update(record["geom"].normalize().wkb)
        for state,geom in sorted(record.get("replacement",{}).items()):
            digest.update(state.encode())
            digest.update(geom.normalize().wkb)
        inventory[str(eid)] = dict(pair=record["pair"],fingerprint=digest.hexdigest(),
                                   tiles=affected_tiles([record],width,height))
    return inventory


def previous_raster_checkpoint(previous, current_index, delivery_sha):
    receipt_path = previous/"CHANGE_PATCH.json"
    receipt = read_json(receipt_path)
    if receipt["source_delivery_sha256"]!=delivery_sha:
        raise ValueError("Previous review was produced from a different delivery")
    pairs = ("2018_2019","2019_2020")
    required = {"RASTER_EVENTS.json"}
    for pair in pairs:
        required.update(f"{pair}/states_{pair}{suffix}.tif" for suffix in ("","_outline"))
    manifest = {entry["path"]:entry for entry in receipt["files"]}
    for name in required:
        record = manifest[name]
        p = previous/name
        if p.stat().st_size!=record["bytes"] or sha(p)!=record["sha256"]:
            raise ValueError(f"Previous raster checkpoint differs: {name}")
    prior_index = read_json(previous/"RASTER_EVENTS.json")
    if {k:v for k,v in prior_index.items() if k!="events"} != {
            k:v for k,v in current_index.items() if k!="events"}:
        raise ValueError("Previous raster checkpoint has a different grid or renderer")
    before,after = prior_index["events"],current_index["events"]
    dirty = {pair:set() for pair in pairs}
    for eid in before.keys()|after.keys():
        old,new = before.get(eid),after.get(eid)
        if old and new and (old["pair"],old["fingerprint"])==(new["pair"],new["fingerprint"]):
            continue
        for entry in (old,new):
            if entry:
                dirty[entry["pair"]].update(tuple(t) for t in entry["tiles"])
    return {p["pair"]:p for p in receipt["patches"]}, dirty, sha(receipt_path)


def row_area(affine, geod, row):
    if geod is None:
        return abs(affine.determinant)
    x0,y0 = affine*(0,row)
    x1,y1 = affine*(1,row+1)
    area, _ = geod.polygon_area_perimeter([x0,x1,x1,x0],[y0,y0,y1,y1])
    return abs(area)


def revise_interval(db, base, out, pair, records, grid, published, previous=None,
                    prior_result=None, dirty_tiles=None):
    name = "states_"+pair
    folder = out/pair
    folder.mkdir()
    source = base/"products"/pair
    state, outline = name+".tif", name+"_outline.tif"
    for filename in (state,outline):
        reference = source/filename
        if reference.stat().st_size != published[reference.relative_to(base).as_posix()]["bytes"]:
            raise ValueError(f"Source size differs for {reference}")
        copyfile(reference if previous is None else previous/pair/filename,folder/filename)
    before_summary = read_json(source/(name+"_AREA.json"))
    if before_summary["class_codes"]!=CODES:
        raise ValueError(f"Unexpected source class codes for {pair}")
    excluded = {r["eid"] for r in records}
    fragments = [(record["eid"], state, geom) for record in records
                 for state, geom in record.get("replacement", {}).items()]
    pixel_delta = Counter()
    area_delta = Counter()
    transitions = Counter()
    change_area = 0.
    if prior_result is not None:
        for label,code in CODES.items():
            area_delta[code] = prior_result["classes"][label]["delta_area_m2"]
            pixel_delta[code] = prior_result["classes"][label]["delta_pixels"]
        transitions.update(prior_result["pixel_transitions"])
        change_area = prior_result["changed_area_m2"]
    windows_checked = 0
    with (rasterio.open(source/state) as baseline_states,
          rasterio.open(source/outline) as baseline_edges,
          rasterio.open(folder/state,"r+") as states,
          rasterio.open(folder/outline,"r+") as edges):
        if states.nodata!=255 or states.transform!=grid[0] or states.crs!=grid[1]:
            raise ValueError("Raster grid differs between source intervals")
        area_crs = CRS(states.crs)
        geod = area_crs.get_geod() if area_crs.is_geographic else None
        tiles = affected_tiles(records,states.width,states.height) if dirty_tiles is None else sorted(dirty_tiles)
        affected_rows = {y for by,_ in tiles for y in range(by*BLOCK,min((by+1)*BLOCK,states.height))}
        areas = np.zeros(states.height)
        for y in affected_rows:
            areas[y] = row_area(states.transform,geod,y)
        for by,bx in tiles:
            row,col = by*BLOCK,bx*BLOCK
            width,height = min(BLOCK,states.width-col),min(BLOCK,states.height-row)
            x,y = max(0,col-1),max(0,row-1)
            halo = Window(x,y,min(states.width,col+width+1)-x,min(states.height,row+height+1)-y)
            win = Window(col,row,width,height)
            sl = np.s_[row-y:row-y+height,col-x:col-x+width]
            refs = db.execute('''SELECT t.eid,t.state,t.geom FROM event_index i JOIN events t USING(eid)
                WHERE t.pair=? AND i.x1>=? AND i.x0<=? AND i.y1>=? AND i.y0<=?''',
                (pair,x,x+halo.width,y,y+halo.height))
            items = [(r["eid"],r["state"],from_wkb(r["geom"])) for r in refs]
            # Coverage is immutable. Windows already patched can be read for
            # the shared halo because only the 255/non-255 mask is used.
            coverage = states.read(1,window=halo)!=255
            original, original_edge = state_tile(items,halo,coverage)
            prior = states.read(1,window=win)
            prior_edge = edges.read(1,window=win)
            reference = prior if previous is None else baseline_states.read(1,window=win)
            reference_edge = prior_edge if previous is None else baseline_edges.read(1,window=win)
            if (not np.array_equal(original[sl],reference) or not np.array_equal(original_edge[sl],reference_edge)):
                raise ValueError(f"Cannot reproduce original state or outline in {pair} window {(row,col)}")
            patch_items = [(eid,state,geom) for eid,state,geom in items if eid not in excluded]
            patch_items += [item for item in fragments if item[2].bounds[0] <= x+halo.width
                            and item[2].bounds[2] >= x and item[2].bounds[1] <= y+halo.height
                            and item[2].bounds[3] >= y]
            revised, revised_edge = state_tile(patch_items,halo,coverage)
            after = revised[sl]
            if not np.array_equal(prior,after):
                original_codes = original[sl]
                area_rows = areas[row:row+height]
                for code in CODES.values():
                    counts = (after==code).sum(axis=1) - (prior==code).sum(axis=1)
                    pixel_delta[code] += int(counts.sum())
                    area_delta[code] += float(counts @ area_rows)
                for revised_codes,sign in ((prior,-1),(after,1)):
                    changed = original_codes!=revised_codes
                    change_area += sign*float(changed.sum(axis=1) @ area_rows)
                    old_codes = original_codes[changed].astype(int)
                    new_codes = revised_codes[changed].astype(int)
                    flat, counts = np.unique(old_codes*256+new_codes,return_counts=True)
                    transitions.update({f"{a//256}->{a%256}":sign*int(n) for a,n in zip(flat,counts)})
                states.write(after,1,window=win)
                if not np.array_equal(states.read(1,window=win),after):
                    raise ValueError("State patch readback differs")
            if not np.array_equal(prior_edge,revised_edge[sl]):
                edges.write(revised_edge[sl],1,window=win)
                if not np.array_equal(edges.read(1,window=win),revised_edge[sl]):
                    raise ValueError("Outline patch readback differs")
            windows_checked += 1
    if any(n<0 for n in transitions.values()):
        raise ValueError(f"Inconsistent cumulative raster transitions for {pair}")
    transitions = {k:v for k,v in transitions.items() if v}
    if excluded and not transitions and previous is None:
        raise ValueError(f"No changed pixels for {pair}")
    result = dict(pair=pair,windows_checked=windows_checked, changed_pixels=sum(transitions.values()),
                  changed_area_m2=change_area,pixel_transitions=dict(transitions), classes={})
    for label,code in CODES.items():
        previous_pixels = before_summary["class_pixels"][str(code)]
        previous_area = before_summary["class_area_m2"][str(code)]
        result["classes"][label] = dict(previous_pixels=previous_pixels,delta_pixels=pixel_delta[code],
            revised_pixels=previous_pixels+pixel_delta[code], previous_area_m2=previous_area,
            delta_area_m2=area_delta[code],revised_area_m2=previous_area+area_delta[code])
    return result


def detail_polygon(db, case, views, trace):
    eid = case["eid"]
    if trace["epoch"] not in case["pair"].split("_"):
        raise ValueError(f"Invalid detail epoch for {eid}")
    view = views[trace["view"]]
    x,y,w,h = view["window"]
    dw,dh = view["display"]
    if any(not (0<=u<=dw and 0<=v<=dh) for u,v in trace["vertices"]):
        raise ValueError(f"Trace exceeds detail crop for {eid}")
    poly = Polygon([(x+u*w/dw,y+v*h/dh) for u,v in trace["vertices"]])
    if not poly.is_valid or poly.area<1:
        raise ValueError(f"Invalid digitized polygon for {eid}")
    uid = trace.get("native_uid")
    if uid is None:
        return poly
    side = "before" if trace["epoch"]==case["pair"].split("_")[0] else "after"
    if uid not in case[f"{side}_uids"]:
        raise ValueError(f"Trace anchor is outside event {eid}")
    anchors = [a for a in case["object_alignment"] if a["uid"]==uid and a["epoch"]==trace["epoch"]]
    if len(anchors)!=1:
        raise ValueError(f"Missing sealed alignment evidence for trace of event {eid}")
    row = db.execute("SELECT raw,meta FROM objects WHERE uid=? AND epoch=?",(uid,trace["epoch"])).fetchone()
    meta = json.loads(row["meta"])
    dx,dy = meta.get("dx"),meta.get("dy")
    if (dx,dy)!=(anchors[0]["dx"],anchors[0]["dy"]):
        raise ValueError(f"Trace anchor alignment changed for {eid}")
    if poly.intersection(make_valid(from_wkb(row["raw"]))).area<1:
        raise ValueError(f"Traced fragment misses its native observation for event {eid}")
    return translate(poly,xoff=dx or 0,yoff=dy or 0)


def reviewed_prior_addition(db, case, views, review, replacement):
    """Recover a missed first appearance supported by both later acquisitions."""
    eid = case["eid"]
    if (eid <= 0 or case["pair"] != "2019_2020" or case["state"] != "addition"
            or case["before_uids"] or len(case["after_uids"]) != 1 or set(replacement) != {"stable"}):
        raise ValueError(f"Prior addition requires a visually recovered late stable event: {eid}")
    context = {year: views[review["epoch_views"][year]] for year in ("2018", "2019", "2020")}
    if any(view.get("epoch") != year for year, view in context.items()) or not review["note"].strip():
        raise ValueError(f"Prior addition requires all three native observations: {eid}")
    for key in ("window", "display"):
        if any(view[key] != context["2019"][key] for view in context.values()):
            raise ValueError(f"Prior addition requires matching image windows: {eid}")
    polygons = [detail_polygon(db, case, views, dict(view=context["2019"]["file"], epoch="2019", vertices=vertices))
                for vertices in review["first_visible_roof"]]
    middle = unary_union(polygons)
    common = middle.intersection(replacement["stable"])
    if middle.area < 4 or common.area < 0.6*middle.area:
        raise ValueError(f"The earlier footprint is not supported by the later roof: {eid}")
    x0, y0, x1, y1 = common.bounds
    overlapping = db.execute("""SELECT t.geom FROM event_index i JOIN events t USING(eid)
        WHERE t.pair='2018_2019' AND i.x1>=? AND i.x0<=? AND i.y1>=? AND i.y0<=?""",
        (x0, x1, y0, y1))
    occupied = unary_union([make_valid(from_wkb(row[0])) for row in overlapping])
    unique = common.difference(occupied)
    if unique.area < 4:
        raise ValueError(f"No unassigned earlier footprint survives for event {eid}")
    return dict(eid=-eid, source_eid=eid, pair="2018_2019", state="background", geom=unique,
                replacement={"addition": unique}, registered_area_m2=0.,
                case=case["case"], has_deferred_boundary=False)


def linked_stable_components(db, case, views, match, corrections, records):
    for correction in corrections:
        eid = correction["eid"]
        target = db.execute("SELECT * FROM events WHERE eid=?",(eid,)).fetchone()
        prior = records.get(eid)
        if target is None or target["state"]!="stable" or (prior and not prior.get("reviewed_links")):
            raise ValueError(f"Invalid late stable event {eid}")
        earlier,later = target["pair"].split("_")
        if earlier!=case["pair"].split("_")[1]:
            raise ValueError(f"Late stable event {eid} is in a different sequence")
        after_uid = correction["after_uid"]
        middle_uid = correction["corrected_before_uid"]
        before = db.execute("SELECT epoch,retained FROM objects WHERE uid=?",
                            (middle_uid,)).fetchone()
        after_ids = json.loads(target["after_ids"])
        if after_uid not in after_ids or before is None or (before["epoch"],before["retained"])!=(earlier,1):
            raise ValueError(f"Invalid observation lineage for stable event {eid}")
        first_ids = case["before_uids"]
        if "early_stable_event" in correction:
            early = db.execute("SELECT * FROM events WHERE eid=?",(correction["early_stable_event"],)).fetchone()
            if (early is None or early["state"]!="stable" or early["pair"]!=case["pair"]
                    or json.loads(early["after_ids"])!=[middle_uid]):
                raise ValueError(f"Invalid earlier stable observation for event {eid}")
            first_ids = json.loads(early["before_ids"])
        elif not match or middle_uid!=match["uid"]:
            raise ValueError(f"Missing matched earlier observation for event {eid}")
        if len(first_ids)!=1:
            raise ValueError(f"Stable event {eid} needs one confirmed first observation")
        roof_trace = correction["roof"]
        if roof_trace["epoch"]!=later or views[roof_trace["view"]].get("epoch")!=later:
            raise ValueError(f"Stable roof for {eid} must use its later imagery")
        target_case = dict(case,eid=eid,pair=target["pair"],after_uids=after_ids)
        roof = detail_polygon(db,target_case,views,roof_trace)
        original = make_valid(from_wkb(target["geom"]))
        scope_trace = correction.get("scope")
        scope = detail_polygon(db,target_case,views,scope_trace) if scope_trace else original
        if prior and not scope_trace:
            raise ValueError(f"Multiple confirmed roofs in stable event {eid} need explicit local scopes")
        links = list(prior["reviewed_links"]) if prior else []
        protected = unary_union([link["confirmed"] for link in links])
        scope = scope.difference(protected)
        confirmed = original.intersection(roof).intersection(scope)
        if confirmed.area<0.45*roof.area:
            raise ValueError(f"Stable roof trace misses its sealed event {eid}")
        base = prior["replacement"]["stable"] if prior else original
        kept = base.difference(scope).union(confirmed)
        meta = json.loads(target["meta"])
        links.append(dict(first_uid=first_ids[0],middle_uid=middle_uid,last_uid=after_uid,confirmed=confirmed))
        records[eid] = dict(eid=eid,pair=target["pair"],state="stable",geom=original,
            replacement={"stable":kept},case=case["case"],trace_count=len(links),
            has_deferred_boundary=any((scope_trace,prior and prior["has_deferred_boundary"])),
            registered_area_m2=max(meta["before_area_m2"],meta["after_area_m2"]),
            reviewed_links=links)


def recovered_stable_link(db, case, views, decision, recovery, replacement):
    early = db.execute("SELECT * FROM events WHERE eid=?",(recovery["early_eid"],)).fetchone()
    late = db.execute("SELECT * FROM events WHERE eid=?",(recovery["excluded_addition_eid"],)).fetchone()
    if (case["pair"]!="2019_2020" or case["state"]!="demolition" or set(replacement)!={"stable"}
            or early is None or early["pair"]!="2018_2019" or early["state"]!="stable"
            or json.loads(early["after_ids"])!=case["before_uids"] or late is None
            or late["pair"]!=case["pair"] or late["state"]!="addition"
            or not any(row["eid"]==late["eid"] for row in decision["remove_events"])):
        raise ValueError(f"Invalid seal or event lineage for recovered roof {case['eid']}")
    years = ("2018","2019","2020")
    uids = [json.loads(early["before_ids"]),case["before_uids"],json.loads(late["after_ids"])]
    if any(len(ids)!=1 for ids in uids) or set(recovery["roof_traces"])!=set(years):
        raise ValueError(f"Recovered roof needs three explicit observed components of event {case['eid']}")
    for year, (uid,) in zip(years,uids):
        trace = recovery["roof_traces"][year]
        observation = db.execute("SELECT raw FROM objects WHERE uid=? AND epoch=? AND retained=1",
                                 (uid,year)).fetchone()
        if observation is None or trace["epoch"]!=year or views[trace["view"]].get("epoch")!=year:
            raise ValueError(f"Invalid roof observation in {year} for event {case['eid']}")
        trace_case = dict(case,pair=early["pair"]) if year=="2018" else case
        roof = detail_polygon(db,trace_case,views,trace)
        if roof.intersection(make_valid(from_wkb(observation["raw"]))).area < 0.5*roof.area:
            raise ValueError(f"Recovered roof does not match its {year} observation in event {case['eid']}")
    return dict(first_uid=uids[0][0],middle_uid=uids[1][0],last_uid=uids[2][0],confirmed=replacement["stable"])


def refined_events(db, decision, detail_path, annotations_path, sheets):
    detail = read_json(detail_path)
    if detail["source_delivery_sha256"] != decision["source_delivery_sha256"]:
        raise ValueError("Detail crops are from a different delivery")
    cases = {case["case"]:case for case in detail["cases"]}
    annotations = read_json(annotations_path)
    if {row["case"] for row in annotations} != set(cases) or len(annotations)!=len(cases):
        raise ValueError("The entire detail-review scope requires an explicit decision")
    records = {}
    for annotation in annotations:
        case = cases[annotation["case"]]
        eid = case["eid"]
        if eid in records:
            raise ValueError(f"Duplicate detail review {eid}")
        src = db.execute("SELECT * FROM events WHERE eid=?", (eid,)).fetchone()
        if any((src["pair"]!=case["pair"],src["state"]!=case["state"],
                json.loads(src["before_ids"])!=case["before_uids"],
                json.loads(src["after_ids"])!=case["after_uids"])):
            raise ValueError(f"Original event changed for detailed case {eid}")
        for vote in case["votes"]:
            if sheets.get(vote["claim_id"]) != vote["image_sha256"]:
                raise ValueError(f"Original blind review evidence missing for {eid}")
        views = {view["file"]:view for view in case["views"]}
        if not case["votes"] and set(v.get("epoch") for v in views.values())!={"2018","2019","2020"}:
            raise ValueError(f"Direct review without a blind sheet requires all three native epochs for {eid}")
        for name,view in views.items():
            if Path(name).name!=name or sha(detail_path.parent/name)!=view["sha256"]:
                raise ValueError(f"Detail image verification failed for {eid}")
        original = make_valid(from_wkb(src["geom"]))
        fragments = defaultdict(list)
        traces = annotation.get("traces",[])
        cuts = annotation.get("cutouts",[])
        if traces and cuts:
            raise ValueError(f"Use either positive traces or partial cuts for event {eid}")
        for trace in traces:
            if trace["state"] not in CODES:
                raise ValueError(f"Invalid traced fragment state for {eid}")
            if trace.get("hold") and trace["state"] != src["state"]:
                raise ValueError(f"An indistinct subregion must retain its prior state for {eid}")
            poly = detail_polygon(db,case,views,trace)
            kept = original.intersection(poly)
            if kept.area<1:
                raise ValueError(f"Traced roof misses original event {eid}")
            fragments[trace["state"]].append(kept)
        # Keep fragments mutually exclusive even where independently traced
        # roof boundaries from the two acquisitions touch.
        replacement = {}
        occupied = GeometryCollection()
        for state in reversed(CODES):
            kept = unary_union(fragments[state]).difference(occupied)
            if kept.area>0:
                replacement[state] = kept
                occupied = occupied.union(kept)
        if cuts:
            if any(cut.get("native_uid") is None for cut in cuts):
                raise ValueError(f"Partial cuts require a native source anchor for {eid}")
            selected = [detail_polygon(db,case,views,cut) for cut in cuts]
            kept = original.difference(unary_union(selected))
            if kept.area<1 or original.area-kept.area<1:
                raise ValueError(f"Partial cut must retain real geometry and remove a fragment for {eid}")
            replacement[src["state"]] = kept
        meta = json.loads(src["meta"])
        records[eid] = dict(case,pair=src["pair"],state=src["state"],geom=original,
                            replacement=replacement,trace_count=len(traces)+len(cuts),
                            has_deferred_boundary=bool(cuts) or any(t.get("hold") for t in traces),
                            registered_area_m2=max(meta["before_area_m2"],meta["after_area_m2"]))
        recovery = annotation.get("recovered_stable_link")
        if recovery:
            records[eid]["reviewed_links"] = [recovered_stable_link(db,case,views,decision,recovery,replacement)]
        prior_addition = annotation.get("reviewed_prior_addition")
        if prior_addition:
            recovered = reviewed_prior_addition(db, case, views, prior_addition, replacement)
            if recovered["eid"] in records:
                raise ValueError(f"Duplicate recovered event for {eid}")
            records[recovered["eid"]] = recovered
        match = annotation.get("matching_addition")
        if match:
            target = db.execute("SELECT * FROM events WHERE eid=?", (match["eid"],)).fetchone()
            if (src["state"]!="demolition" or set(replacement)!={"stable"} or target is None
                    or target["pair"]!=src["pair"] or target["state"]!="addition" or target["eid"] in records
                    or json.loads(target["before_ids"]) or json.loads(target["after_ids"])!=[match["uid"]]):
                raise ValueError(f"Invalid transition match for detailed case {eid}")
            later_roof = detail_polygon(db,case,views,match)
            target_geom = make_valid(from_wkb(target["geom"]))
            if later_roof.intersection(target_geom).area < 0.5*later_roof.area:
                raise ValueError(f"Matched roof falls outside its later source event for detailed case {eid}")
            target_meta = json.loads(target["meta"])
            records[target["eid"]] = dict(eid=target["eid"],pair=target["pair"],state="addition",geom=target_geom,
                before_uids=[],after_uids=[match["uid"]],replacement={},case=case["case"],trace_count=0,
                has_deferred_boundary=False,registered_area_m2=target_meta["after_area_m2"])
        if annotation.get("linked_stable_components"):
            linked_stable_components(db,case,views,match,annotation["linked_stable_components"],records)
        overlap = annotation.get("overlapping_stable_cut")
        if overlap:
            target = db.execute("SELECT * FROM events WHERE eid=?", (overlap["eid"],)).fetchone()
            if replacement or target is None or target["pair"]!=src["pair"] or target["state"]!="stable" or target["eid"] in records:
                raise ValueError(f"Invalid overlapping stable event for detailed case {eid}")
            target_geom = make_valid(from_wkb(target["geom"]))
            confirmed = original.intersection(detail_polygon(db,case,views,overlap))
            kept = target_geom.difference(confirmed)
            if kept.area<1 or target_geom.area-kept.area<1:
                raise ValueError(f"Expected a localized stable correction for detailed case {eid}")
            target_meta = json.loads(target["meta"])
            records[target["eid"]] = dict(
                eid=target["eid"],pair=target["pair"],state="stable",geom=target_geom,
                replacement={"stable":kept},case=case["case"],trace_count=1,has_deferred_boundary=True,
                registered_area_m2=max(target_meta["before_area_m2"],target_meta["after_area_m2"]))
    return records


def temporal_exclusions(db, decision, review_path):
    temporal = read_json(review_path)
    if (temporal["accepted"] is not True or temporal["controls"]<5 or
            temporal["control_errors"]/temporal["controls"]>.2 or
            temporal["source_delivery_sha256"]!=decision["source_delivery_sha256"]):
        raise ValueError("Three-epoch review failed its source or negative control audit")
    if sha(review_path.with_suffix(".jpg"))!=temporal["image_sha256"]:
        raise ValueError("Three-epoch contact sheet does not match its review")
    records = {}
    for track in temporal["sequences"]:
        votes = [track[year] for year in ("2018","2019","2020")]
        if any(v["verdict"]!="not_building" or v["forced"] for v in votes):
            continue
        early,late = (db.execute("SELECT * FROM events WHERE eid=?",(track[k],)).fetchone()
                      for k in ("early_event","late_event"))
        if early["pair"]!="2018_2019" or late["pair"]!="2019_2020":
            raise ValueError("Three-epoch decisions point to incorrect source intervals")
        e_before,e_after,l_before,l_after = (
            json.loads(row[key]) for row in (early,late) for key in ("before_ids","after_ids"))
        states = early["state"],late["state"]
        if track["kind"]=="middle_only":
            if states!=("addition","demolition") or e_before or l_after or not (
                    track["middle_uid"] in e_after and track["middle_uid"] in l_before):
                raise ValueError("Middle-only source lineage changed")
        elif track["kind"]=="middle_gap":
            if states!=("demolition","addition") or e_after or l_before:
                raise ValueError("Middle-gap source lineage changed")
        else:
            continue
        for row in (early,late):
            geom = make_valid(from_wkb(row["geom"]))
            if geom.is_empty or geom.area<=0:
                raise ValueError("Three-epoch exclusion has no source geometry")
            meta = json.loads(row["meta"])
            records[row["eid"]] = dict(eid=row["eid"],pair=row["pair"],state=row["state"],geom=geom,
                before_uids=json.loads(row["before_ids"]),after_uids=json.loads(row["after_ids"]),
                registered_area_m2=max(meta["before_area_m2"],meta["after_area_m2"]))
    return records


def resolved_middle_gaps(db, decision, review_paths, evidence_dir):
    evidence = read_json(evidence_dir/"NATIVE_EVIDENCE.json")
    traces = read_json(evidence_dir/"GAP_RESOLUTIONS.json")
    reviews = [read_json(p) for p in review_paths]
    matches = [r for r in reviews if r["batch"]==evidence["batch"]]
    if len(matches)!=1 or evidence["source_delivery_sha256"]!=decision["source_delivery_sha256"]:
        raise ValueError("Native middle-gap evidence has no matching accepted review")
    tracks = {(t["early_event"],t["late_event"]):t for t in matches[0]["sequences"]}
    records = {}
    for resolution in traces:
        case = evidence["cases"][resolution["case"]]
        track = tracks[tuple(case["events"])]
        if track["kind"]!="middle_gap" or any(track[y]["forced"] for y in ("2018","2019","2020")):
            raise ValueError("Middle-gap resolution requires a definite three-epoch review")
        if ([track[y]["verdict"] for y in ("2018","2019")]!=["not_building","not_building"] or
                track["2020"]["verdict"] not in ("building","partial_roof")):
            raise ValueError("This repair requires an open site followed by a confirmed new roof")
        for source in case["files"].values():
            name = source["file"]
            if Path(name).name!=name or sha(evidence_dir/name)!=source["sha256"]:
                raise ValueError("Native middle-gap evidence changed")
        x,y,w,h = case["window"]
        v = resolution["roof_native_vertices"]
        if any(not (0<=a<=w and 0<=b<=h) for a,b in v):
            raise ValueError("New roof tracing exceeds native image")
        trace = Polygon([(x+a,y+b) for a,b in v])
        if not trace.is_valid:
            raise ValueError("Invalid new roof trace")
        for eid,epoch,state,side,pair in zip(case["events"],("2018","2020"),
                ("demolition","addition"),("before","after"),("2018_2019","2019_2020")):
            row = db.execute("SELECT * FROM events WHERE eid=?",(eid,)).fetchone()
            file = case["files"][epoch]
            before,after = (json.loads(row[f"{k}_ids"]) for k in ("before","after"))
            if (eid in records or (row["pair"],row["state"])!=(pair,state) or
                    (before,after)!=(([file["uid"]],[]) if side=="before" else ([],[file["uid"]]))):
                raise ValueError("Middle-gap source lineage changed")
            source_object = db.execute("SELECT raw,meta FROM objects WHERE uid=? AND epoch=?",
                                       (file["uid"],epoch)).fetchone()
            obj_meta = json.loads(source_object["meta"])
            shift = (obj_meta.get("dx") or 0,obj_meta.get("dy") or 0)
            if shift!=(file["dx"],file["dy"]):
                raise ValueError("Middle-gap observation alignment changed")
            original = make_valid(from_wkb(row["geom"]))
            meta = json.loads(row["meta"])
            record = dict(eid=eid,pair=pair,state=state,geom=original,before_uids=before,after_uids=after,
                          registered_area_m2=max(meta["before_area_m2"],meta["after_area_m2"]))
            if state=="addition":
                retained = original.intersection(translate(trace,xoff=shift[0],yoff=shift[1]))
                if retained.area<1 or trace.intersection(from_wkb(source_object["raw"])).area<1:
                    raise ValueError("New roof trace misses its original observation")
                record.update(replacement={"addition":retained},case=0,has_deferred_boundary=False)
            records[eid] = record
    return records


def stable_land_cut(db, decision, review_paths, evidence_dir):
    evidence = read_json(evidence_dir/"CROP_EVIDENCE.json")
    notes = read_json(evidence_dir/"LAND_CUTS.json")
    reviews = [read_json(p) for p in review_paths]
    matches = [t for r in reviews if r["batch"]==evidence["batch"] for t in r["sequences"]
               if (t["early_event"],t["late_event"])==(evidence["early_event"],evidence["late_event"])]
    if (len(matches)!=1 or matches[0]["kind"]!="stable_area_jump" or
            evidence["source_delivery_sha256"]!=decision["source_delivery_sha256"]):
        raise ValueError("Land cuts require a verified three-epoch stable candidate")
    early,late = (db.execute("SELECT * FROM events WHERE eid=?",(evidence[key],)).fetchone()
                  for key in ("early_event","late_event"))
    uid = evidence["uid"]
    middle_uid = matches[0]["middle_uid"]
    before_ids = json.loads(late["before_ids"])
    after_ids = json.loads(late["after_ids"])
    if ((early["pair"],late["pair"],early["state"],late["state"])!=("2018_2019","2019_2020","stable","stable")
            or middle_uid not in json.loads(early["after_ids"]) or middle_uid not in before_ids
            or uid not in after_ids):
        raise ValueError("Stable land cut no longer matches source lineage")
    obj = db.execute("SELECT geom,meta FROM objects WHERE uid=? AND epoch='2020' AND retained=1",(uid,)).fetchone()
    obj_meta = json.loads(obj["meta"])
    shift = (obj_meta.get("dx") or 0,obj_meta.get("dy") or 0)
    if shift!=(evidence["dx"],evidence["dy"]):
        raise ValueError("Stable land cut alignment changed")
    masks = []
    if len({n["window"] for n in notes})!=len(notes) or not notes:
        raise ValueError("Expected one audited land cut per imagery window")
    for entry in notes:
        source = evidence["windows"][entry["window"]]
        if set(source["files"])!={"2018","2019","2020"}:
            raise ValueError("Land mask requires all three native epochs")
        for view in source["files"].values():
            name = view["file"]
            if Path(name).name!=name or sha(evidence_dir/name)!=view["sha256"]:
                raise ValueError("Stable land cut image changed")
        x,y,w,h = source["window"]
        exterior = entry["exterior"]
        holes = entry.get("holes",[])
        for ring in (exterior,*holes):
            if any(not (0<=a<=w and 0<=b<=h) for a,b in ring):
                raise ValueError("Land cut exceeds its native crop")
        polygon = Polygon(exterior,holes)
        if not polygon.is_valid or polygon.area<1:
            raise ValueError("Invalid audited non-building polygon")
        masks.append(translate(polygon,xoff=x+shift[0],yoff=y+shift[1]))
    original = make_valid(from_wkb(late["geom"]))
    cut = unary_union(masks)
    if len(before_ids)>1 or len(after_ids)>1:
        # A merged event can also contain separate roofs from either epoch.
        cut = cut.intersection(make_valid(from_wkb(obj["geom"])))
        companions = set(before_ids + after_ids) - {uid}
        protected = [make_valid(from_wkb(db.execute(
            "SELECT geom FROM objects WHERE uid=? AND retained=1",(linked_uid,)).fetchone()["geom"]))
            for linked_uid in companions]
        cut = cut.difference(unary_union(protected))
    kept = original.difference(cut)
    if kept.area<1 or original.area-kept.area<1:
        raise ValueError("Stable event must retain geometry after a nonempty partial cut")
    meta = json.loads(late["meta"])
    return dict(eid=late["eid"],pair=late["pair"],state="stable",geom=original,
                replacement={"stable":kept},case=0,has_deferred_boundary=True,
                registered_area_m2=max(meta["before_area_m2"],meta["after_area_m2"]))


def restore_observed_continuity(db, decision, review_paths, evidence_dir):
    evidence = read_json(evidence_dir/"NATIVE_EVIDENCE.json")
    trace = read_json(evidence_dir/"ROOF_LINK.json")
    uid = evidence["middle_uid"]
    event_ids = evidence["events"]
    matching = [t for p in review_paths for r in [read_json(p)] if r["batch"]==evidence["batch"]
                for t in r["sequences"] if [t["early_event"],t["late_event"]]==event_ids]
    years = ("2018","2019","2020")
    if (len(event_ids)!=2 or len(matching)!=1 or matching[0]["kind"]!="middle_only" or matching[0]["middle_uid"]!=uid
            or any(matching[0][year]["forced"] for year in years)
            or matching[0]["2019"]["verdict"] not in ("building","partial_roof")
            or evidence["source_delivery_sha256"]!=decision["source_delivery_sha256"]):
        raise ValueError("Continuity repair needs an accepted review of the exact middle observation")
    middle = db.execute("SELECT raw,meta FROM objects WHERE uid=? AND epoch='2019' AND retained=1",(uid,)).fetchone()
    if middle is None:
        raise ValueError("Missing middle observation for continuity repair")
    meta = json.loads(middle["meta"])
    dx,dy = meta.get("dx") or 0,meta.get("dy") or 0
    x,y,w,h = evidence["window"]
    anchors = np.asarray(trace["ties"]["2019"],dtype=float)
    if len(anchors)<2 or np.linalg.norm(anchors[0]-anchors[1])<10:
        raise ValueError("Continuity repair requires separated matching landmarks")
    aligned = []
    for year in years:
        view = evidence["observations"][year]
        name = view["file"]
        if Path(name).name!=name or sha(evidence_dir/name)!=view["sha256"]:
            raise ValueError("Native continuity evidence changed")
        vertices = trace["roof_vertices"][year]
        ties = np.asarray(trace["ties"][year],dtype=float)
        if ties.shape!=anchors.shape or any(not (0<=u<=w and 0<=v<=h) for u,v in (*vertices,*ties)):
            raise ValueError("Continuity roof or landmark exceeds its native crop")
        offsets = anchors-ties
        tx,ty = np.median(offsets,axis=0)
        if np.max(np.linalg.norm(offsets-(tx,ty),axis=1))>3 or max(abs(tx),abs(ty))>40:
            raise ValueError("The local roof alignment is inconsistent between landmarks")
        poly = Polygon([(x+u,y+v) for u,v in vertices])
        if not poly.is_valid or poly.area<4:
            raise ValueError("Invalid roof trace in continuity evidence")
        if year=="2019" and poly.intersection(make_valid(from_wkb(middle["raw"]))).area<1:
            raise ValueError("Continuity trace misses its original middle observation")
        aligned.append(translate(poly,xoff=dx+tx,yoff=dy+ty))
    common = aligned[0].intersection(aligned[1]).intersection(aligned[2])
    if common.area<4:
        raise ValueError("Insufficient footprint supported by all three epochs")
    records = {}
    lineage = (("2018_2019","addition",[],[uid]),("2019_2020","demolition",[uid],[]))
    for eid,(pair,state,before,after) in zip(event_ids,lineage):
        row = db.execute("SELECT * FROM events WHERE eid=?",(eid,)).fetchone()
        if (row["pair"],row["state"],json.loads(row["before_ids"]),json.loads(row["after_ids"]))!=(pair,state,before,after):
            raise ValueError("Original continuity event lineage changed")
        p,q,r,s = common.bounds
        others = db.execute("""SELECT t.geom FROM event_index i CROSS JOIN events t ON t.eid=i.eid
            WHERE t.eid!=? AND t.pair=? AND i.x1>=? AND i.x0<=? AND i.y1>=? AND i.y0<=?""",
            (eid,pair,p,r,q,s))
        occupied = unary_union([make_valid(from_wkb(other[0])) for other in others])
        unique = common.difference(occupied)
        if unique.area<4:
            raise ValueError("The reconstructed roof overlaps another published event")
        original = make_valid(from_wkb(row["geom"]))
        event_meta = json.loads(row["meta"])
        records[eid] = dict(eid=eid,pair=pair,state=state,geom=original,replacement={"stable":unique},
                            case=0,has_deferred_boundary=False,
                            registered_area_m2=max(event_meta["before_area_m2"],event_meta["after_area_m2"]))
    return records


def stable_roof_boundaries(db, evidence_dir, temporal_paths):
    evidence = read_json(evidence_dir/"ROOF_SOURCES.json")
    traced = read_json(evidence_dir/"ROOF_TRACES.json")
    event_ids = evidence["early_event"],evidence["late_event"]
    matching = [track for path in temporal_paths for track in read_json(path)["sequences"]
                if (track["early_event"],track["late_event"])==event_ids
                and track["middle_uid"]==evidence["middle_uid"]]
    if len(matching)!=1 or any(matching[0][epoch]["forced"] or
            matching[0][epoch]["verdict"] not in ("building","partial_roof")
            for epoch in ("2018","2019","2020")):
        raise ValueError("A traced stable roof requires positive reviewed evidence in every epoch")
    shapes = {}
    source_uids = {}
    for observation in evidence["sources"]:
        epoch,uid = observation["year"],observation["uid"]
        source_uids[epoch] = uid
        if sha(evidence_dir/observation["file"])!=observation["sha256"]:
            raise ValueError("Native stable roof evidence changed")
        x,y,w,h = observation["window"]
        vertices = traced["native_pixel_vertices"][epoch]
        if any(not(0<=a<=w and 0<=b<=h) for a,b in vertices):
            raise ValueError("Stable roof trace exceeds its native image")
        raw_trace = Polygon([(x+a,y+b) for a,b in vertices])
        row = db.execute("SELECT raw,meta FROM objects WHERE uid=? AND epoch=? AND retained=1",
                         (uid,epoch)).fetchone()
        if not raw_trace.is_valid or row is None or raw_trace.intersection(from_wkb(row["raw"])).area<1:
            raise ValueError("Stable roof trace does not match its source observation")
        meta = json.loads(row["meta"])
        if (meta.get("dx"),meta.get("dy"))!=(observation["dx"],observation["dy"]):
            raise ValueError("Current source alignment differs from the evidence")
        aligned = translate(raw_trace,xoff=meta.get("dx") or 0.,yoff=meta.get("dy") or 0.)
        a,b,c,d = aligned.bounds
        adjacent = db.execute("""SELECT o.geom FROM object_index i CROSS JOIN objects o ON o.uid=i.uid
               WHERE o.uid!=? AND o.epoch=? AND o.retained=1 AND i.x1>=? AND i.x0<=? AND i.y1>=? AND i.y0<=?""",
               (uid,epoch,a,c,b,d))
        occupied = unary_union([make_valid(from_wkb(r[0])) for r in adjacent])
        shapes[epoch] = aligned.difference(occupied)
        if shapes[epoch].area<1:
            raise ValueError("The traced stable footprint is already owned by another observation")
    records = {}
    for eid,before,after in zip(event_ids,("2018","2019"),("2019","2020")):
        row = db.execute("SELECT * FROM events WHERE eid=?",(eid,)).fetchone()
        if row["state"]!="stable" or row["pair"]!=before+"_"+after or (
                json.loads(row["before_ids"])!=[source_uids[before]] or
                json.loads(row["after_ids"])!=[source_uids[after]]):
            raise ValueError("Stable roof event identity differs from its native evidence")
        meta = json.loads(row["meta"])
        records[eid] = dict(eid=eid,pair=row["pair"],state="stable",geom=make_valid(from_wkb(row["geom"])),
                            replacement={"stable":shapes[after]},case=0,has_deferred_boundary=False,
                            registered_area_m2=max(meta["before_area_m2"],meta["after_area_m2"]))
    return records


def build(source, decision_path, sheets_path, destination, detail_path=None, annotations_path=None,
          temporal_paths=(), stable_roof_dirs=(), middle_gap_dir=None, stable_land_dirs=(), previous=None,
          continuity_dirs=()):
    decision = read_json(decision_path)
    source_receipt = read_json(source/"LOCAL_DELIVERY.json")
    if source_receipt.get("local_transfer_verified") is not True:
        raise ValueError("Local baseline has no verified-transfer receipt")
    manifest = read_json(source/"REPAIRED_MANIFEST.json")
    published = {r["path"]: r for r in source_receipt["files"]}
    manifest_digest = hashlib.sha256(json.dumps(source_receipt["files"],ensure_ascii=False,
        sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if manifest_digest!=decision["source_files_sha256"]:
        raise ValueError("Cloud and local delivery inventories differ")
    sheets = {}
    for row in decision["claims"]:
        claim = row["claim_id"]
        if len(claim)!=32 or any(c not in "0123456789abcdef" for c in claim):
            raise ValueError("Invalid claim id")
        actual = sha(sheets_path/(claim+".jpg"))
        if actual!=row["image_sha256"] or row["controls"]<5 or row["control_errors"]/row["controls"]>.2:
            raise ValueError(f"Contact sheet {claim} failed verification")
        sheets[claim] = actual
    if destination.exists():
        raise FileExistsError(destination)
    stage = destination.with_name(destination.name+".working")
    stage.mkdir(parents=True)
    database = (source/"governance.sqlite").resolve()
    with closing(sqlite3.connect(database.as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        events = audited_events(db,decision,sheets)
        temporal = {}
        for path in temporal_paths:
            temporal.update(temporal_exclusions(db,decision,path))
        new_temporal_count = len(set(temporal)-set(events))
        events.update(temporal)
        if detail_path:
            refined = refined_events(db,decision,detail_path,annotations_path,sheets)
            if set(events)&set(refined):
                raise ValueError("A detailed case also appears in the bulk exclusion list")
            events.update(refined)
        stable_count = 0
        for roof_dir in stable_roof_dirs:
            repairs = stable_roof_boundaries(db,roof_dir,temporal_paths)
            if set(events)&set(repairs):
                raise ValueError("Stable roof repair collides with a previously adjudicated event")
            events.update(repairs)
            stable_count += len(repairs)
        gap_count = 0
        if middle_gap_dir:
            gaps = resolved_middle_gaps(db,decision,temporal_paths,middle_gap_dir)
            if set(events)&set(gaps):
                raise ValueError("Native middle-gap repair collides with an existing decision")
            events.update(gaps)
            gap_count = len(gaps)
        for land_dir in stable_land_dirs:
            repaired = stable_land_cut(db,decision,temporal_paths,land_dir)
            if repaired["eid"] in events:
                raise ValueError("Stable land cut collides with an existing decision")
            events[repaired["eid"]] = repaired
        continuity_count = 0
        for roof_dir in continuity_dirs:
            repaired = restore_observed_continuity(db,decision,temporal_paths,roof_dir)
            if set(events)&set(repaired):
                raise ValueError("Restored roof continuity collides with an existing decision")
            events.update(repaired)
            continuity_count += len(repaired)
        if not events:
            raise ValueError("No fully confirmed false events")
        by_pair = defaultdict(list)
        for record in events.values():
            by_pair[record["pair"]].append(record)
        with rasterio.open(source/"products"/"2018_2019"/"states_2018_2019.tif") as ds:
            affine, source_crs = ds.transform, ds.crs
            width, height = ds.width, ds.height
        raster_index = dict(schema=RASTER_PATCH_SCHEMA,block=BLOCK,width=width,height=height,
                            source_files_sha256=manifest_digest,gdal=rasterio.__gdal_version__,
                            events=raster_event_inventory(events,width,height))
        previous_sha = None
        prior_patches, dirty_tiles = {}, {}
        if previous:
            prior_patches, dirty_tiles, previous_sha = previous_raster_checkpoint(
                previous,raster_index,decision["source_delivery_sha256"])
        projector = Transformer.from_crs(source_crs,manifest["metric_crs"],always_xy=True)
        bounds = [affine.a,affine.b,affine.d,affine.e,affine.c,affine.f]
        schema = dict(geometry="Unknown",properties=dict(eid="int64", pair="str",old_state="str",
            registered_m2="float",geometry_m2="float",before_uids="str",after_uids="str"))
        geometries = defaultdict(list)
        refined_count = sum(bool(r.get("replacement")) for r in events.values())
        fragment_schema = dict(geometry="Unknown",properties=dict(eid="int64",pair="str",old_state="str",
            new_state="str",area_m2="float",detail_case="int",boundary_hold="int"))
        if refined_count:
            with fiona.open(stage/"retained_roof_fragments.gpkg","w",driver="GPKG",layer="retained_fragments",
                    crs_wkt=CRS(manifest["metric_crs"]).to_wkt(),schema=fragment_schema) as layer:
                for record in events.values():
                    for state,geom in record.get("replacement",{}).items():
                        g = transform(projector.transform,affine_transform(geom,bounds))
                        layer.write(dict(geometry=mapping(g),properties=dict(eid=record["eid"],pair=record["pair"],
                            old_state=record["state"],new_state=state,area_m2=g.area,detail_case=record["case"],
                            boundary_hold=int(record["has_deferred_boundary"]))))
        linked_roofs = [(record, link) for record in events.values() for link in record.get("reviewed_links", [])]
        if linked_roofs:
            link_schema = dict(geometry="Unknown",properties=dict(source_eid="int64",pair="str",state="str",
                first_uid="int64",middle_uid="int64",last_uid="int64",roof_m2="float",detail_case="int"))
            with fiona.open(stage/"reviewed_stable_links.gpkg","w",driver="GPKG",layer="reviewed_roof_links",
                    crs_wkt=CRS(manifest["metric_crs"]).to_wkt(),schema=link_schema) as layer:
                for record, link in linked_roofs:
                    roof = transform(projector.transform,affine_transform(link["confirmed"],bounds))
                    layer.write(dict(geometry=mapping(roof),properties=dict(source_eid=record["eid"],
                        pair=record["pair"],state="stable",first_uid=link["first_uid"],
                        middle_uid=link["middle_uid"],last_uid=link["last_uid"],roof_m2=roof.area,
                        detail_case=record["case"])))
        with fiona.open(stage/"events_removed.gpkg","w",driver="GPKG",layer="events_removed",
                crs_wkt=CRS(manifest["metric_crs"]).to_wkt(),schema=schema) as gpkg:
            for record in events.values():
                if record.get("replacement"):
                    continue
                g = transform(projector.transform,affine_transform(record["geom"],bounds))
                key = (record["pair"],record["state"])
                geometries[key].append(g)
                gpkg.write(dict(geometry=mapping(g),properties=dict(eid=record["eid"],pair=key[0],
                    old_state=key[1],registered_m2=record["registered_area_m2"],geometry_m2=g.area,
                    before_uids=json.dumps(record["before_uids"]),after_uids=json.dumps(record["after_uids"]))))
        patches = []
        for pair in ("2018_2019","2019_2020"):
            patches.append(revise_interval(db,source,stage,pair,by_pair[pair],(affine,source_crs),published,
                                          previous,prior_patches.get(pair),dirty_tiles.get(pair)))
        with (stage/"area_corrections.csv").open("w",encoding="utf-8-sig",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["pair","class","excluded_events","trimmed_events","registered_excluded_m2",
                             "excluded_geometry_union_m2","before_raster_m2","delta_raster_m2","after_raster_m2"])
            for patch in patches:
                pair = patch["pair"]
                for state,area in patch["classes"].items():
                    touched = [r for r in by_pair[pair] if r["state"]==state]
                    removed = [r for r in touched if not r.get("replacement")]
                    geom_area = unary_union(geometries[(pair,state)]).area
                    writer.writerow([pair,state,len(removed),len(touched)-len(removed),sum(r["registered_area_m2"] for r in removed),
                        geom_area,area["previous_area_m2"],area["delta_area_m2"],area["revised_area_m2"]])
    copyfile(decision_path,stage/"review_decisions.json")
    if detail_path:
        copyfile(detail_path,stage/"detail_sources.json")
        copyfile(annotations_path,stage/"detail_annotations.json")
    for record in events.values():
        if record["state"] != "background":
            continue
        case = next(c for c in read_json(detail_path)["cases"] if c["case"] == record["case"])
        evidence = stage/"reviewed_prior_addition_evidence"/str(record["source_eid"])
        evidence.mkdir(parents=True)
        for view in case["views"]:
            if view.get("epoch") in ("2018", "2019", "2020"):
                copyfile(detail_path.parent/view["file"], evidence/view["file"])
    for index,path in enumerate(temporal_paths,1):
        copyfile(path,stage/f"temporal_visual_review_{index}.json")
    for roof_dir in stable_roof_dirs:
        evidence = read_json(roof_dir/"ROOF_SOURCES.json")
        roof_output = stage/"stable_roof_evidence"/str(evidence["middle_uid"])
        roof_output.mkdir(parents=True)
        for name in ("ROOF_SOURCES.json","ROOF_TRACES.json",*(r["file"] for r in evidence["sources"])):
            copyfile(roof_dir/name,roof_output/name)
    if middle_gap_dir:
        gap_output = stage/"middle_gap_evidence"
        gap_output.mkdir()
        for p in middle_gap_dir.glob("*.png"):
            copyfile(p,gap_output/p.name)
        for name in ("NATIVE_EVIDENCE.json","GAP_RESOLUTIONS.json"):
            copyfile(middle_gap_dir/name,gap_output/name)
    for land_dir in stable_land_dirs:
        land_evidence = read_json(land_dir/"CROP_EVIDENCE.json")
        land_output = stage/"stable_land_evidence"/str(land_evidence["late_event"])
        land_output.mkdir(parents=True)
        for name in ("CROP_EVIDENCE.json","LAND_CUTS.json",
                     *(v["file"] for w in land_evidence["windows"].values() for v in w["files"].values())):
            copyfile(land_dir/name,land_output/name)
    for roof_dir in continuity_dirs:
        link = read_json(roof_dir/"NATIVE_EVIDENCE.json")
        roof_output = stage/"continuity_evidence"/str(link["middle_uid"])
        roof_output.mkdir(parents=True)
        for name in ("NATIVE_EVIDENCE.json","ROOF_LINK.json",*(v["file"] for v in link["observations"].values())):
            copyfile(roof_dir/name,roof_output/name)
    (stage/"RASTER_EVENTS.json").write_text(json.dumps(raster_index,separators=(",",":"))+"\n",encoding="utf-8")
    files = [dict(path=p.relative_to(stage).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
             for p in sorted(stage.rglob("*")) if p.is_file()]
    receipt = dict(status="partial_client_review",statement=STATEMENT,source_delivery_sha256=decision["source_delivery_sha256"],
                   exclusions=len(events)-refined_count,refinements=refined_count,
                   reviewed_prior_additions=sum(r["state"]=="background" for r in events.values()),
                   reviewed_stable_links=len(linked_roofs),
                   detail_cases=len(read_json(annotations_path)) if detail_path else 0,
                   additional_temporal_exclusions=new_temporal_count,
                   stable_boundary_repairs=stable_count,
                   partial_stable_land_repairs=len(stable_land_dirs),
                   restored_continuity_events=continuity_count,
                   resolved_middle_gap_events=gap_count,
                   previous_raster_checkpoint_sha256=previous_sha,
                   patches=patches,files=files)
    (stage/"CHANGE_PATCH.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    stage.rename(destination)
    print(json.dumps({k:v for k,v in receipt.items() if k!="files"},ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--decisions",type=Path,required=True)
    parser.add_argument("--sheets",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--detail",type=Path)
    parser.add_argument("--annotations",type=Path)
    parser.add_argument("--temporal-review",type=Path,action="append",default=[])
    parser.add_argument("--stable-roof-evidence",type=Path,action="append",default=[])
    parser.add_argument("--middle-gap-evidence",type=Path)
    parser.add_argument("--stable-land-evidence",type=Path,action="append",default=[])
    parser.add_argument("--previous-raster-checkpoint",type=Path)
    parser.add_argument("--continuity-evidence",type=Path,action="append",default=[])
    args = parser.parse_args()
    if bool(args.detail)!=bool(args.annotations):
        parser.error("--detail and --annotations must be provided together")
    if (args.stable_roof_evidence or args.middle_gap_evidence or args.stable_land_evidence or
            args.continuity_evidence) and not args.temporal_review:
        parser.error("Native roof evidence requires --temporal-review")
    build(args.source,args.decisions,args.sheets,args.output,args.detail,args.annotations,args.temporal_review,
          args.stable_roof_evidence,args.middle_gap_evidence,args.stable_land_evidence,args.previous_raster_checkpoint,
          args.continuity_evidence)
