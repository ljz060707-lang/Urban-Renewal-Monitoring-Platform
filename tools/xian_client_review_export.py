"""Create a separate, auditable derivative with the existing GIS exporters."""

import contextlib
import json
import math
import sqlite3
import time
from collections import Counter

from xian_client_review import OUT, SOURCE, STATEMENT, digest, read_json, readonly, stats


def stratum(epoch, area):
    band = 'lt1' if area < 1 else '1to5' if area < 5 else '5to20' if area < 20 else '20to100'
    return epoch + ':' + band


def wilson(errors, total):
    p = errors / total
    z = 1.959964
    d = 1 + z*z/total
    offset = z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))
    return ((p+z*z/(2*total)-offset)/d, (p+z*z/(2*total)+offset)/d)


def layer_report(db):
    rows = db.execute('''SELECT s.name,s.population,count(v.key) AS n,
        sum(v.verdict!='building') AS discrepancies,sum(v.forced) AS forced,
        sum(v.verdict='not_building') AS not_building,sum(v.verdict='partial_roof') AS partial_roof
        FROM strata s JOIN work w ON w.stratum=s.name JOIN verdicts v ON v.key=w.key
        GROUP BY s.name,s.population ORDER BY s.name''')
    report = []
    for row in rows:
        layer = dict(row)
        n, errors = layer['n'], layer['discrepancies']
        lower, upper = (errors/n, errors/n) if n == layer['population'] else wilson(errors,n)
        layer.update(client_discrepancy_rate=errors/n, wilson95_or_census=[lower,upper], downgrade=lower > .2)
        report.append(layer)
    return report


def derive(job, ledger, source, downgraded):
    from shapely.ops import unary_union
    from urban_monitor.submeter.auto_review import OBJECT_TIER_SQL
    from urban_monitor.submeter.full_delivery import decode, encode

    observation_verdicts = {row['uid']: dict(row) for row in ledger.execute('''SELECT w.uid,w.priority,v.verdict,v.forced
        FROM work w JOIN verdicts v ON v.key=w.key WHERE w.uid IS NOT NULL''')}
    probes = {(row['eid'],row['epoch']):row['verdict'] for row in ledger.execute('''SELECT w.eid,w.epoch,v.verdict
        FROM work w JOIN verdicts v ON v.key=w.key WHERE w.eid IS NOT NULL''')}
    present = {}
    building_counts = Counter()
    event_counts = Counter()
    excluded = 0
    with job.db:
        job.db.execute('DELETE FROM objects')
        job.db.execute('DELETE FROM events')
        rows = source.execute(f'SELECT uid,epoch,oid,origin,geom,meta,{OBJECT_TIER_SQL} AS tier FROM objects WHERE retained=1 ORDER BY uid')
        for row in rows:
            uid = row['uid']
            verdict = observation_verdicts.get(uid)
            if verdict and verdict['verdict']=='not_building':
                excluded += 1
                continue
            old = json.loads(row['meta'])
            area = old.get('managed_area_m2',old.get('clean_area_m2',old.get('raw_area_m2')))
            layer = stratum(row['epoch'],area) if row['tier']=='C' and area is not None and area<100 else None
            low = layer in downgraded and (not verdict or verdict['priority']==3)
            tier = 'C_DOWNGRADED' if low else row['tier']
            quality = 'VISUALLY_REVIEWED' if verdict else 'SOURCE_ESTIMATE'
            label = verdict['verdict'] if verdict else None
            meta = dict(source_uid=uid,source_tier=row['tier'],tier=tier,quality=quality,
                        client_verdict=label,client_partial_geometry_preserved=label=='partial_roof',
                        stratum=layer,layer_downgraded=low)
            job.db.execute('''INSERT INTO objects(uid,epoch,oid,origin,geom,meta,reviewed,aligned,retained)
                VALUES (?,?,?,?,?,?,1,1,1)''',(uid,row['epoch'],row['oid'],row['origin'],row['geom'],json.dumps(meta)))
            present[uid] = row['geom']
            building_counts[(row['epoch'],tier)] += 1
        for row in source.execute('SELECT eid,pair,state,before_ids,after_ids FROM events ORDER BY eid'):
            a,b = row['pair'].split('_')
            before,after = ([uid for uid in json.loads(row[name]) if uid in present] for name in ('before_ids','after_ids'))
            if not before and not after:
                # No measured building survives. Keep the original event and all
                # decisions in the original delivery/ledger, not the derivative.
                event_counts['excluded_no_measured_building'] += 1
                continue
            before_probe = probes.get((row['eid'],a)) in ('building','partial_roof')
            after_probe = probes.get((row['eid'],b)) in ('building','partial_roof')
            ga,gb = (unary_union([decode(present[uid]) for uid in ids]) for ids in (before,after))
            state = ('stable' if (before or before_probe) and (after or after_probe) else
                     'addition' if (after or after_probe) else 'demolition')
            # The production convention uses the later measured footprint
            # except for demolition or when the later side has no footprint.
            geometry = gb if after else ga
            meta = dict(source_eid=row['eid'],source_state=row['state'],client_reviewed_event=row['state'] in ('addition','demolition'),
                        visible_before_without_geometry=before_probe and not before,
                        visible_after_without_geometry=after_probe and not after,
                        before_measured_area_m2=job.area(ga),after_measured_area_m2=job.area(gb))
            job.db.execute('INSERT INTO events VALUES (?,?,?,?,?,?,?,1)',(row['eid'],row['pair'],state,json.dumps(before),json.dumps(after),encode(geometry),json.dumps(meta)))
            event_counts[state] += 1
    job.reindex('objects','uid','object_index')
    job.reindex('events','eid','event_index')
    return dict(buildings={':'.join(k):v for k,v in building_counts.items()},events=dict(event_counts),excluded_observations=excluded)


def export_review(ledger):
    import fcntl
    from urban_monitor.submeter.full_delivery import Job, audit, export, save

    prior = read_json(OUT/'CLIENT_DELIVERY.json')
    if prior:
        return prior
    with (OUT/'export.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status':'export_running'}
        counts = stats(ledger)
        if counts['remaining']:
            raise ValueError('Review queue is incomplete')
        cfg = read_json(SOURCE/'REPAIRED_MANIFEST.json')
        cfg.update(root=str(OUT.parent),output=OUT.name,review_mode='client_visual')
        manifest = OUT/'CLIENT_MANIFEST.json'
        save(manifest,cfg)
        report = layer_report(ledger)
        job = Job(manifest)
        try:
            derivation = job.last('client_derivation')
            if not derivation:
                with contextlib.closing(readonly(SOURCE/'governance.sqlite')) as source:
                    derivation = derive(job,ledger,source,{layer['name'] for layer in report if layer['downgrade']})
                job.progress('client_derivation',derivation)
            save(OUT/'products'/'CLIENT_REVIEW_REPORT.json',dict(statement=STATEMENT,counts=counts,strata=report,
                inference='Client-discrepancy estimates with forced decisions included. They do not measure independent ground-truth accuracy.',
                negative_control_scope='Verified WHU negative targets. Temporal controls show the same patch under a display brightness change.',
                downgrade_rule='Entire residual C stratum if 95% Wilson lower bound (or census discrepancy) exceeds 20%.',
                **derivation))
            export(job)
            audit(job)
            delivery = read_json(OUT/'DELIVERY.json')
            files = [item for item in delivery['files'] if item['path'].startswith('products/')]
            if not files:
                raise ValueError('No reviewed products to deliver')
            ledger.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            for name in ['review_client.sqlite','CLIENT_MANIFEST.json']:
                p = OUT/name
                files.append(dict(path=name,bytes=p.stat().st_size,sha256=digest(p)))
            receipt = dict(status='complete',statement=STATEMENT,source_delivery_sha256=digest(SOURCE/'DELIVERY.json'),
                           completed_at=time.time(),verified=True,files=files,reviewed=counts['reviewed'])
            save(OUT/'CLIENT_DELIVERY.json',receipt)
            return receipt
        finally:
            job.close()
