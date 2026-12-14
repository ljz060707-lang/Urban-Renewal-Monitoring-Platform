"""Create and record blind three-epoch evidence reviews in the Xi'an client."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import sys
import time
import uuid

from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from shapely.ops import unary_union

from xian_client_review import LABELS, OUT, ROOT, SOURCE, STATEMENT, controls, digest, read_json, readonly


YEARS = ("2018","2019","2020")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    tmp.replace(path)


def sample(source, rank, out):
    import rasterio
    from types import SimpleNamespace
    from urban_monitor.submeter.full_delivery import decode, review_image

    allowed = (
        ("middle_gap",100,None,2),
        ("middle_only",100,None,1),
        ("middle_only",1,7,1),
        ("stable_area_jump",100,None,1),
        ("stable_area_jump",7,30,1),
    )
    cfg = read_json(source/"REPAIRED_MANIFEST.json")
    by_year = {e["label"]:e for e in cfg["epochs"]}
    with rasterio.open(by_year[YEARS[0]]["source"]) as ds:
        job = SimpleNamespace(width=ds.width,height=ds.height,by_year=by_year)
    root = out/"temporal_screen"/"visual"
    root.mkdir(parents=True,exist_ok=True)
    done = set()
    seen_stable_areas = set()
    for batch_key in sorted(root.glob("*/BATCH_KEY.json")):
        folder = batch_key.parent
        final = read_json(folder/"REVIEW.json")
        if final and final["accepted"]:
            done.update((row["early_event"],row["late_event"]) for row in final["sequences"])
            seen_stable_areas.update(row["late_event"] for row in final["sequences"]
                                     if row["kind"]=="stable_area_jump")
        elif not final and time.time()-batch_key.stat().st_mtime<900:
            prior = read_json(batch_key)
            sheet = folder/"sheet.jpg"
            if digest(sheet)!=prior["image_sha256"]:
                raise ValueError("A current temporal review contact sheet changed")
            return dict(batch=folder.name,sheet=str(sheet),image_sha256=prior["image_sha256"],
                        observations=len(prior["items"]))
    rng = random.SystemRandom()
    unit = uuid.uuid4().hex
    folder = root/unit
    folder.mkdir()
    with closing(readonly(rank)) as candidates, closing(readonly(source/"governance.sqlite")) as db:
        seal = candidates.execute("SELECT digest FROM binding").fetchone()[0]
        if digest(source/"DELIVERY.json")!=seal:
            raise ValueError("Temporal screening source changed")
        proposals = []
        used = set()
        for kind,minimum,maximum,count in allowed:
            reviewed_areas = json.dumps(sorted(seen_stable_areas) if kind=="stable_area_jump" else [])
            options = candidates.execute("""SELECT kind,early_event,late_event,middle_uid
                FROM candidates WHERE kind=? AND area_m2>=? AND area_m2<=?
                ORDER BY CASE WHEN late_event IN (SELECT value FROM json_each(?)) THEN 1 ELSE 0 END,
                         priority DESC,early_event,late_event""",
                (kind,minimum,maximum or 1e12,reviewed_areas))
            for row in options:
                if row[1] in used or row[2] in used or tuple(row[1:3]) in done:
                    continue
                used.update(row[1:3])
                proposals.append(dict(row))
                if sum(p["kind"]==kind for p in proposals)>=sum(n for k,a,_,n in allowed if k==kind and a>=minimum):
                    break
        if len(proposals)!=6:
            raise ValueError(f"Expected six separate three-epoch candidates, received {len(proposals)}")
        # Controls use the same tile format and numeric IDs. Their identities
        # remain in the sealed batch key until all answers are recorded.
        records = []
        rng.shuffle(proposals)
        for sequence,proposal in enumerate(proposals,1):
            events = db.execute("SELECT before_ids,after_ids FROM events WHERE eid IN (?,?) ORDER BY pair",
                                (proposal["early_event"],proposal["late_event"])).fetchall()
            ids = [set(json.loads(events[0][0])),
                   set(json.loads(events[0][1]))|set(json.loads(events[1][0])),
                   set(json.loads(events[1][1]))]
            each = [unary_union([decode(db.execute("SELECT raw FROM objects WHERE uid=?",(uid,)).fetchone()[0])
                                for uid in sorted(keys)]) for keys in ids]
            extent = unary_union(each)
            if extent.is_empty:
                raise ValueError("No source geometry for a sequence")
            for year,geom in zip(YEARS,each):
                img = review_image(job,[year],extent,geom if not geom.is_empty else extent).crop((0,28,768,410))
                records.append((img,dict(sequence=sequence,year=year,**proposal)))
        for filename in rng.sample(controls(),4):
            with Image.open(ROOT/"whu_presence_probe_v2"/filename) as img:
                tile = img.crop((0,28,768,410)).convert("RGB")
            factors = [.89, .98, 1.06]
            rng.shuffle(factors)
            for year,factor in zip(YEARS,factors):
                records.append((ImageEnhance.Brightness(tile).enhance(factor),dict(control=filename,year=year)))
    # Randomize numeric labels within the sheet, then keep each numbered
    # triple adjacent for a chronological read without displaying model labels.
    labels = rng.sample(range(1,len(records)+1),len(records))
    order = list(zip(labels,records))
    temporal_records = [order[i:i+3] for i in range(0,len(order),3)]
    rng.shuffle(temporal_records)
    canvas = Image.new("RGB",(1800,381*len(temporal_records)),"#222222")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("DejaVuSans.ttf",23)
    key = {}
    for row,group in enumerate(temporal_records):
        for col,(number,(tile,info)) in enumerate(group):
            x,y=col*600,row*381
            draw.text((x+6,y+5),f"{number:02d} | {info['year']}",font=font,fill="white")
            canvas.paste(tile.resize((592,294)),(x+4,y+38))
            key[str(number)] = info
    sheet = folder/"sheet.jpg"
    canvas.save(sheet,quality=94)
    write_json(folder/"BATCH_KEY.json",dict(batch=unit,items=key,image_sha256=digest(sheet),source_delivery_sha256=seal))
    return dict(batch=unit, sheet=str(sheet), image_sha256=digest(sheet), observations=len(key))


def commit(batch, payload, root):
    if len(batch)!=32 or any(c not in "0123456789abcdef" for c in batch):
        raise ValueError("Invalid visual batch id")
    folder = root/"temporal_screen"/"visual"/batch
    original = read_json(folder/"BATCH_KEY.json")
    if payload.get("image_sha256")!=original["image_sha256"] or digest(folder/"sheet.jpg")!=original["image_sha256"]:
        raise ValueError("Temporal contact sheet changed")
    answers = payload["answers"]
    if set(answers)!=set(original["items"]):
        raise ValueError("Every numbered view needs exactly one decision")
    scenes = {}
    controls_seen = bad = 0
    for number,info in original["items"].items():
        answer = answers[number]
        if answer["verdict"] not in LABELS or type(answer["forced"]) is not bool or (answer["forced"] and answer["verdict"]!="not_building"):
            raise ValueError(f"Invalid verdict for {number}")
        if info.get("control"):
            controls_seen+=1
            bad+=answer["verdict"]!="not_building"
            continue
        scene = scenes.setdefault(info["sequence"],{k:info[k] for k in ("sequence","kind","early_event","late_event","middle_uid")})
        scene[info["year"]] = dict(number=int(number),**answer)
    accepted = controls_seen>=5 and bad/controls_seen<=.2
    answer_file = folder/"REVIEW.json"
    prior = read_json(answer_file)
    if prior:
        if prior["answers"] != answers:
            raise ValueError("Accepted adjudications are immutable")
        return prior
    result = dict(batch=batch,statement=STATEMENT,accepted=accepted,control_errors=bad,controls=controls_seen,
                  source_delivery_sha256=original["source_delivery_sha256"],image_sha256=original["image_sha256"],
                  reviewed_at=datetime.now(timezone.utc).isoformat(),answers=answers,
                  sequences=sorted(scenes.values(),key=lambda s:s["sequence"]) if accepted else [])
    write_json(answer_file,result)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","submit"))
    parser.add_argument("--batch")
    args = parser.parse_args()
    cfg = read_json(SOURCE/"REPAIRED_MANIFEST.json")
    sys.path.insert(0,str(Path(cfg["source_root"])/"src"))
    result = (sample(SOURCE,OUT/"temporal_screen"/"temporal_rank.sqlite",OUT) if args.action=="prepare"
              else commit(args.batch,json.load(sys.stdin),OUT))
    print(json.dumps(result,ensure_ascii=False))
