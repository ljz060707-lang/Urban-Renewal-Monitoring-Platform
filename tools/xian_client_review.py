"""Queue and evidence plumbing for review by the Codex client, without inference."""

import argparse
import contextlib
import hashlib
import json
import math
import random
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path


ROOT = Path('/root/urban-production/xian_full_20261202')
SOURCE = ROOT / 'outputs/full_delivery_v6'
OUT = ROOT / 'outputs/full_delivery_v6_client_review'
LABELS = {'building', 'not_building', 'partial_roof'}
STATEMENT = '客户端视觉复审，未经独立真值验证'
SCHEMA = '''
CREATE TABLE IF NOT EXISTS binding (digest TEXT PRIMARY KEY, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS work (
    key TEXT PRIMARY KEY, priority INTEGER NOT NULL, uid INTEGER, eid INTEGER,
    epoch TEXT NOT NULL, stratum TEXT, context_eid INTEGER
);
CREATE INDEX IF NOT EXISTS work_order ON work(priority,key);
CREATE INDEX IF NOT EXISTS work_spatial_order ON work(priority, (context_eid*1103515245)%2147483647, context_eid, key);
CREATE TABLE IF NOT EXISTS event_work (eid INTEGER NOT NULL, key TEXT NOT NULL, PRIMARY KEY(eid,key));
CREATE TABLE IF NOT EXISTS strata (name TEXT PRIMARY KEY, population INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS claims (
    claim_id TEXT PRIMARY KEY, lease_expires REAL NOT NULL, status TEXT NOT NULL,
    created REAL NOT NULL, control_errors INTEGER, controls INTEGER, finished REAL,
    image_sha256 TEXT, answers TEXT
);
CREATE TABLE IF NOT EXISTS claim_items (
    claim_id TEXT NOT NULL, number INTEGER NOT NULL, key TEXT, control TEXT,
    PRIMARY KEY(claim_id,number), UNIQUE(claim_id,key)
);
CREATE INDEX IF NOT EXISTS item_key ON claim_items(key);
CREATE TABLE IF NOT EXISTS archived_sheets (
    claim_id TEXT PRIMARY KEY, image_sha256 TEXT NOT NULL, archived REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS verdicts (
    key TEXT PRIMARY KEY, claim_id TEXT NOT NULL, verdict TEXT NOT NULL
    CHECK(verdict IN ('building','not_building','partial_roof')),
    forced INTEGER NOT NULL CHECK(forced IN (0,1)), created REAL NOT NULL,
    CHECK(forced=0 OR verdict='not_building')
);
'''


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else None


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest(stream)


def _digest(stream):
    result = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b''):
        result.update(chunk)
    return result.hexdigest()


def readonly(path):
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=45)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA query_only=ON')
    return db


def monitor():
    result = {'disk': subprocess.check_output(['df', '-hP', str(SOURCE)], text=True).strip()}
    for name in ('PIPELINE', 'HEARTBEAT', 'DELIVERY', 'CURRENT'):
        try:
            result[name] = read_json(SOURCE / (name + '.json'))
        except ValueError as exc:
            result[name + '_error'] = str(exc)
    delivery = result.get('DELIVERY')
    result['delivery_exists'] = (SOURCE / 'DELIVERY.json').is_file()
    result['delivery_ready'] = bool(delivery and delivery.get('final_delivery_ready') is True)
    if delivery:
        result['DELIVERY'] = {k: v for k, v in delivery.items() if k != 'files'}
    heartbeat = result.get('HEARTBEAT') or {}
    pipeline = result.get('PIPELINE') or {}
    reasons = []
    if pipeline.get('stage', '').startswith('FAILED'):
        reasons.append(pipeline.get('detail') or pipeline['stage'])
    if heartbeat.get('reason'):
        reasons.append(heartbeat['reason'])
    if not result['delivery_ready']:
        stamp = heartbeat.get('ts')
        if stamp is None or time.time() - stamp > 300:
            reasons.append('Missing heartbeat or heartbeat older than five minutes')
        last_progress = heartbeat.get('last_progress_at')
        if heartbeat.get('status') == 'RUNNING' and last_progress and time.time()-last_progress > 900:
            reasons.append('Heartbeat is live but production progress has not advanced for 15 minutes')
        if heartbeat.get('boot_id') != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
            reasons.append('Heartbeat belongs to a different boot or boot ID is missing')
        pid = heartbeat.get('orchestrator_pid')
        if pid:
            proc = Path(f'/proc/{int(pid)}/stat')
            try:
                ticks = int(proc.read_text().rsplit(')', 1)[1].split()[19])
            except FileNotFoundError:
                ticks = None
            if ticks is None or ticks != heartbeat.get('orchestrator_start_ticks'):
                reasons.append('Production coordinator has exited or its PID was reused')
    result['issues'] = reasons
    return result


@contextlib.contextmanager
def ledger():
    delivery_path = SOURCE / 'DELIVERY.json'
    delivery = read_json(delivery_path)
    if not delivery or delivery.get('final_delivery_ready') is not True:
        raise ValueError('Full-area DELIVERY.json is not ready')
    expected = [x for x in delivery['files'] if x['path'] == 'governance.sqlite']
    if len(expected) != 1 or (SOURCE / 'governance.sqlite').stat().st_size != expected[0]['bytes']:
        raise ValueError('Governance database does not match delivery size')
    OUT.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(OUT / 'review_client.sqlite', timeout=60, uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript(SCHEMA)
        db.execute('BEGIN IMMEDIATE')
        existing = db.execute('SELECT digest FROM binding').fetchone()
        seal = digest(delivery_path)
        if existing and existing[0] != seal:
            raise ValueError('Delivery changed. Do not reuse decisions from a different seal.')
        if not existing:
            if digest(SOURCE / 'governance.sqlite') != expected[0]['sha256']:
                raise ValueError('Governance hash differs from delivery')
            manifest = SOURCE / 'REPAIRED_MANIFEST.json'
            bound = (read_json(SOURCE / 'PIPELINE.json') or {}).get('resolved_manifest_sha256')
            if bound and digest(manifest) != bound:
                raise ValueError('Resolved manifest differs from pipeline binding')
            with contextlib.closing(readonly(SOURCE / 'governance.sqlite')) as source:
                populate(db, source)
            db.execute('INSERT INTO binding VALUES (?,?)', (seal, time.time()))
        db.commit()
        yield db


def populate(db, source):
    from urban_monitor.submeter.auto_review import OBJECT_TIER_SQL

    events = source.execute("SELECT eid,pair,before_ids,after_ids FROM events WHERE state IN ('addition','demolition') ORDER BY eid")
    for event in events:
        for name, epoch in zip(('before_ids', 'after_ids'), event['pair'].split('_')):
            ids = json.loads(event[name])
            for uid in ids:
                db.execute('INSERT OR IGNORE INTO work VALUES (?,?,?,?,?,?,?)',
                           (f'O{uid}', 1, uid, None, epoch, None, event['eid']))
                db.execute('INSERT INTO event_work VALUES (?,?)', (event['eid'], f'O{uid}'))
            if not ids:
                key = f'E{event["eid"]}_{epoch}'
                db.execute('INSERT INTO work VALUES (?,?,?,?,?,?,?)',
                           (key, 1, None, event['eid'], epoch, None, event['eid']))
                db.execute('INSERT INTO event_work VALUES (?,?)', (event['eid'], key))
    observed = {r[0] for r in db.execute('SELECT uid FROM work WHERE uid IS NOT NULL')}
    remaining = {}
    objects = source.execute(f'''SELECT uid,epoch,{OBJECT_TIER_SQL} AS tier,
        coalesce(json_extract(meta,'$.managed_area_m2'),json_extract(meta,'$.clean_area_m2'),
                 json_extract(meta,'$.raw_area_m2')) AS area FROM objects WHERE retained=1 ORDER BY uid''')
    for uid, epoch, tier, area in objects:
        if uid in observed or tier not in ('C', 'S'):
            continue
        if area is None or not math.isfinite(area):
            raise ValueError(f'Missing product area for observation {uid}')
        if area >= 100:
            db.execute('INSERT INTO work VALUES (?,?,?,?,?,?,?)', (f'O{uid}', 2, uid, None, epoch, None, None))
        elif tier == 'C':
            band = 'lt1' if area < 1 else '1to5' if area < 5 else '5to20' if area < 20 else '20to100'
            remaining.setdefault(epoch + ':' + band, []).append(uid)
    for layer, ids in sorted(remaining.items()):
        rng = random.Random('xian-client-review-20261204:' + layer)
        db.execute('INSERT INTO strata VALUES (?,?)', (layer, len(ids)))
        for uid in rng.sample(ids, min(200, len(ids))):
            db.execute('INSERT INTO work VALUES (?,?,?,?,?,?,?)', (f'O{uid}', 3, uid, None, layer.split(':')[0], layer, None))


def controls():
    package = ROOT / 'whu_presence_probe_v2'
    selection = read_json(package / 'SELECTION.json')
    if not selection or selection.get('label_codec') != 'WHU_VISIBLE_WHITE_BINARY_PIL_V1':
        raise ValueError('Verified negative control package missing')
    result = []
    for row in selection['samples']:
        if row['gt_building_present'] is False and row['gt_fraction'] == 0:
            path = package / row['image']
            if digest(path) != row['image_sha256'] or digest(package / row['gt_patch']) != row['gt_patch_sha256']:
                raise ValueError('Negative control image or ground truth hash changed')
            result.append(row['image'])
    if len(set(result)) < 10:
        raise ValueError('Insufficient verified negative controls')
    return result


def claim(db, batches=1):
    screen = OUT / 'day_screen'
    screen_receipt = read_json(screen / 'SCREEN.json')
    ranked = bool(screen_receipt and screen_receipt['status'] == 'complete')
    if ranked and not any(row[1] == 'screening' for row in db.execute('PRAGMA database_list')):
        path = (screen / 'rank.sqlite').resolve()
        db.execute('ATTACH DATABASE ? AS screening', (path.as_uri() + '?mode=ro',))
        if db.execute('SELECT digest FROM screening.binding').fetchone()[0] != db.execute('SELECT digest FROM binding').fetchone()[0]:
            raise ValueError('Raster screen belongs to a different delivery')
        if screen_receipt['screened'] != db.execute('SELECT count(*) FROM work').fetchone()[0]:
            raise ValueError('Raster screen does not cover this review scope')
    now = time.time()
    db.execute('BEGIN IMMEDIATE')
    db.execute("UPDATE claims SET status='expired' WHERE status='active' AND lease_expires<=?", (now,))
    if db.execute("SELECT 1 FROM claims WHERE status='active'").fetchone():
        db.commit()
        return {'status': 'leased', **stats(db)}
    priority = db.execute('''SELECT min(q.priority) FROM work q
        WHERE NOT EXISTS (SELECT 1 FROM verdicts u WHERE u.key=q.key)''').fetchone()[0]
    joins = ('LEFT JOIN screening.risk r ON w.key=r.key '
             'LEFT JOIN screening.event_rank er ON w.context_eid=er.eid') if ranked else ''
    order = 'coalesce(er.score,r.score,0) DESC,' if ranked else ''
    rows = db.execute(f'''SELECT w.* FROM work w LEFT JOIN verdicts v ON w.key=v.key {joins}
        WHERE v.key IS NULL AND w.priority=?
        ORDER BY {order}(w.context_eid*1103515245)%2147483647,w.context_eid,w.key LIMIT ?''', (priority, 24*batches)).fetchall()
    if not rows:
        db.commit()
        return {'status': 'queue_complete', **stats(db)}
    rng = random.SystemRandom()
    pool = controls()
    reservations = []
    for start in range(0, len(rows), 24):
        batch = uuid.uuid4().hex
        piece = rows[start:start+24]
        items = [(r['key'], None) for r in piece] + [(None, p) for p in rng.sample(pool, max(5, 20-len(piece)))]
        rng.shuffle(items)
        expires = now + 900
        db.execute('INSERT INTO claims(claim_id,lease_expires,status,created) VALUES (?,?,?,?)', (batch, expires, 'active', now))
        db.executemany('INSERT INTO claim_items VALUES (?,?,?,?)', ((batch, i, key, control) for i,(key,control) in enumerate(items,1)))
        reservations.append(dict(claim_id=batch, tiles=len(items), lease_expires=expires))
    db.commit()

    def prepare(reservation):
        started = time.monotonic()
        try:
            with contextlib.closing(readonly(OUT/'review_client.sqlite')) as reader:
                path = render(reader, reservation['claim_id'])
            return dict(**reservation, sheet=str(path), image_sha256=digest(path), render_seconds=time.monotonic()-started)
        except Exception as exc:
            return dict(**reservation, error=str(exc))

    started = time.monotonic()
    if len(reservations) == 1:
        sheets = [prepare(reservations[0])]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(reservations)) as executor:
            sheets = list(executor.map(prepare, reservations))
    ready, errors = [], []
    with db:
        for sheet in sheets:
            if 'error' in sheet:
                db.execute("UPDATE claims SET status='render_failed',finished=? WHERE claim_id=?", (time.time(), sheet['claim_id']))
                errors.append(sheet)
            else:
                db.execute('UPDATE claims SET image_sha256=? WHERE claim_id=?', (sheet['image_sha256'], sheet['claim_id']))
                ready.append(sheet)
    state = {'raster_priority': ranked, **stats(db)}
    if batches == 1 and ready:
        return {'status': 'claimed', **ready[0], **state}
    return dict(status='prefetched' if ready else 'render_failed', sheets=ready, errors=errors,
                render_wall_seconds=time.monotonic()-started, **state)


def render(db, batch):
    from PIL import Image, ImageDraw, ImageEnhance, ImageFont
    import rasterio
    from shapely.ops import unary_union
    from types import SimpleNamespace
    from urban_monitor.submeter.full_delivery import decode, review_image

    cfg = read_json(SOURCE / 'REPAIRED_MANIFEST.json')
    sources = {e['label']: e for e in cfg['epochs']}
    with rasterio.open(next(iter(sources.values()))['source']) as image:
        job = SimpleNamespace(width=image.width, height=image.height, by_year=sources)
    rows = db.execute('''SELECT i.number,i.control,w.* FROM claim_items i LEFT JOIN work w ON i.key=w.key
        WHERE i.claim_id=? ORDER BY i.number''', (batch,)).fetchall()
    temporal = any(row['context_eid'] is not None for row in rows)
    width, height = 600, 680
    canvas = Image.new('RGB', (4*width, math.ceil(len(rows)/4)*height), '#222222')
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 23)
    except OSError:
        font = ImageFont.load_default()
    with contextlib.closing(readonly(SOURCE / 'governance.sqlite')) as source:
        for row in rows:
            linked = None
            if row['control']:
                file = ROOT / 'whu_presence_probe_v2' / row['control']
                with Image.open(file) as image:
                    target = image.convert('RGB').crop((0,28,768,410))
                years=list(sources)
                epoch = random.choice(years)
                if temporal:
                    other=years[1] if epoch!=years[1] else random.choice((years[0],years[-1]))
                    linked=ImageEnhance.Brightness(target).enhance(.94)
            else:
                epoch = row['epoch']
                if row['uid'] is not None:
                    obj = source.execute('SELECT raw,clean FROM objects WHERE uid=?', (row['uid'],)).fetchone()
                    raw, candidate = map(decode, obj)
                else:
                    event = source.execute('SELECT before_ids,after_ids FROM events WHERE eid=?', (row['eid'],)).fetchone()
                    parents = json.loads(event[0]) + json.loads(event[1])
                    raw = unary_union([decode(source.execute('SELECT raw FROM objects WHERE uid=?',(uid,)).fetchone()[0]) for uid in parents])
                    candidate = raw
                # Keep the initial unshifted source grid for the overlay.
                target = review_image(job,[epoch],raw,candidate if not candidate.is_empty else raw).crop((0,28,768,410))
                if row['context_eid'] is not None:
                    pair = source.execute('SELECT pair FROM events WHERE eid=?',(row['context_eid'],)).fetchone()[0].split('_')
                    other = next(value for value in pair if value != epoch)
                    linked = review_image(job,[other],raw,candidate if not candidate.is_empty else raw).crop((0,28,768,410))
            x = (row['number']-1)%4*width
            y = (row['number']-1)//4*height
            draw.text((x+6,y+6), f'{row["number"]:02d} | Judge {epoch}', font=font, fill='white')
            canvas.paste(target.resize((width-8,295)), (x+4,y+37))
            if linked is not None:
                draw.text((x+6,y+338), f'{other} | Context',font=font,fill='white')
                canvas.paste(linked.resize((width-8,295)),(x+4,y+370))
    folder = OUT / 'sheets'
    folder.mkdir(exist_ok=True)
    path = folder / (batch + '.jpg')
    canvas.save(path,quality=94)
    return path


def submit(db, payload):
    now = time.time()
    batch = payload['claim_id']
    db.execute('BEGIN IMMEDIATE')
    claimed = db.execute('SELECT * FROM claims WHERE claim_id=?',(batch,)).fetchone()
    if not claimed:
        raise ValueError('Unknown lease')
    answers = payload['answers']
    answer_json = json.dumps(answers,sort_keys=True)
    if claimed['status'] in ('accepted','rejected') and claimed['answers'] == answer_json:
        db.rollback()
        return {'status':claimed['status'], 'control_errors':claimed['control_errors'], 'controls':claimed['controls'], **stats(db)}
    if claimed['status'] not in ('active','expired'):
        raise ValueError('Lease is no longer active; claim again')
    if not claimed['image_sha256'] or payload['image_sha256'] != claimed['image_sha256']:
        raise ValueError('Decision must bind the claimed image')
    items = db.execute('SELECT * FROM claim_items WHERE claim_id=? ORDER BY number',(batch,)).fetchall()
    expired = claimed['status']=='expired' or now>=claimed['lease_expires']
    if expired:
        conflict = db.execute('''SELECT 1 FROM claim_items ours
            WHERE ours.claim_id=? AND ours.key IS NOT NULL AND (
                EXISTS (SELECT 1 FROM verdicts v WHERE v.key=ours.key)
                OR EXISTS (SELECT 1 FROM claim_items other JOIN claims c USING (claim_id)
                    WHERE other.key=ours.key AND other.claim_id!=ours.claim_id
                    AND c.status='active' AND c.lease_expires>?)
            ) LIMIT 1''',(batch,now)).fetchone()
        if conflict:
            raise ValueError('Expired sheet has been reassigned or reviewed; claim again')
        sheet = OUT/'sheets'/(batch+'.jpg')
        if not sheet.is_file() or digest(sheet)!=claimed['image_sha256']:
            raise ValueError('Expired sheet is missing its verified contact image')
    if set(answers) != {str(r['number']) for r in items}:
        raise ValueError('Every numbered tile needs exactly one verdict')
    for answer in answers.values():
        if answer['verdict'] not in LABELS or type(answer['forced']) is not bool or (answer['forced'] and answer['verdict']!='not_building'):
            raise ValueError('Invalid verdict or forced flag')
    control_items = [r for r in items if r['control']]
    errors = sum(answers[str(r['number'])]['verdict'] != 'not_building' for r in control_items)
    accepted = errors*5 <= len(control_items)
    if accepted:
        for item in items:
            if item['key']:
                value = answers[str(item['number'])]
                db.execute('INSERT INTO verdicts VALUES (?,?,?,?,?)',(item['key'],batch,value['verdict'],int(value['forced']),now))
    status = 'accepted' if accepted else 'rejected'
    db.execute('UPDATE claims SET status=?,control_errors=?,controls=?,finished=?,answers=? WHERE claim_id=?',
               (status,errors,len(control_items),now,answer_json,batch))
    db.commit()
    return {'status':status,'control_errors':errors,'controls':len(control_items),
            'expired_lease_recovered':expired,**stats(db)}


def archive_sheet(db, batch, image_sha):
    """Offload derivative scratch only after its exact local copy is verified."""
    import re

    if not re.fullmatch('[a-f0-9]{32}',batch):
        raise ValueError('Invalid claim identifier')
    db.execute('BEGIN IMMEDIATE')
    claim = db.execute('SELECT status,image_sha256 FROM claims WHERE claim_id=?',(batch,)).fetchone()
    if not claim or claim['status'] not in ('accepted','rejected') or claim['image_sha256'] != image_sha:
        raise ValueError('Only a matching terminal claim may be archived')
    file = OUT/'sheets'/(batch+'.jpg')
    if file.exists():
        if digest(file) != image_sha:
            raise ValueError('Cloud contact sheet hash differs')
    elif not db.execute('SELECT 1 FROM archived_sheets WHERE claim_id=? AND image_sha256=?',(batch,image_sha)).fetchone():
        raise ValueError('Missing contact sheet without archive receipt')
    db.execute('INSERT OR IGNORE INTO archived_sheets VALUES (?,?,?)',(batch,image_sha,time.time()))
    db.commit()
    file.unlink(missing_ok=True)
    return {'status':'archived', 'claim_id':batch, 'image_sha256':image_sha}


def stats(db):
    def counts():
        return [dict(r) for r in db.execute('''SELECT priority,count(*) AS total,count(v.key) AS reviewed
            FROM work w LEFT JOIN verdicts v ON w.key=v.key GROUP BY priority ORDER BY priority''')]
    total = db.execute('SELECT count(*) FROM work').fetchone()[0]
    done, forced = db.execute('SELECT count(*),coalesce(sum(forced),0) FROM verdicts').fetchone()
    bad, all_controls, rejected = db.execute("SELECT coalesce(sum(control_errors),0),coalesce(sum(controls),0),sum(status='rejected') FROM claims").fetchone()
    start = db.execute('SELECT min(created) FROM claims').fetchone()[0]
    elapsed = time.time()-start if start else 0
    events = db.execute('''SELECT count(*),coalesce(sum(finished),0) FROM (
        SELECT e.eid,count(v.key)=count(*) AS finished FROM event_work e
        LEFT JOIN verdicts v ON e.key=v.key GROUP BY e.eid)''').fetchone()
    final = read_json(OUT/'CLIENT_DELIVERY.json')
    return dict(reviewed=done,remaining=total-done,forced_fraction=forced/done if done else None,
                control_false_positive_rate=bad/all_controls if all_controls else None,
                controls_seen=all_controls,rejected_batches=rejected or 0,priorities=counts(),
                events_reviewed=events[1],events_remaining=events[0]-events[1],
                eta_hours=(total-done)*elapsed/done/3600 if done and elapsed>=1200 else None,
                final=bool(final and final.get('verified')))


def main():
    import sys

    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['monitor','claim','submit','status','export','archive-sheet'])
    parser.add_argument('--batches',type=int,choices=range(1,9),default=1)
    args = parser.parse_args()
    if args.action == 'monitor':
        result = monitor()
    else:
        cfg = read_json(SOURCE / 'REPAIRED_MANIFEST.json')
        sys.path.insert(0, str(Path(cfg['source_root']) / 'src'))
        with ledger() as db:
            if args.action == 'claim':
                result = claim(db,args.batches)
            elif args.action == 'submit':
                result = submit(db,json.load(sys.stdin))
            elif args.action == 'archive-sheet':
                payload=json.load(sys.stdin)
                result=archive_sheet(db,payload['claim_id'],payload['image_sha256'])
            elif args.action == 'export':
                from xian_client_review_export import export_review
                result = export_review(db)
            else:
                result = stats(db)
    print(json.dumps(result,ensure_ascii=False,default=str))


if __name__ == '__main__':
    main()
