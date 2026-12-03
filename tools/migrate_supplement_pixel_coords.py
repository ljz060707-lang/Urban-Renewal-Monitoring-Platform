"""Repair zero-support supplements only; dry run is read-only; apply is atomic."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, sqlite3, time
from contextlib import ExitStack, contextmanager
from pathlib import Path
import rasterio
from urban_monitor.submeter import full_delivery as fd


def b0_fingerprint(db):
    h=hashlib.sha256()
    for r in db.execute("SELECT uid,epoch,oid,raw,clean,geom,meta,reviewed,aligned,retained FROM objects WHERE origin!='SUPPLEMENT' ORDER BY uid"):
        h.update(repr((r[0],r[1],r[2])).encode())
        for b in (r[3],r[4],r[5]):h.update(bytes(b))
        h.update((r[6] or '').encode());h.update(repr((r[7],r[8],r[9])).encode())
    return h.hexdigest()


@contextmanager
def runner_lock(out):
    """Use the same Linux lock as production; Windows supports local tests."""
    with (Path(out)/'runner.lock').open('a+b') as stream:
        if os.name=='nt':
            import msvcrt
            if stream.tell()==0:stream.write(b'0');stream.flush()
            stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def load_manifest(manifest):
    path=Path(manifest).resolve();cfg=json.loads(path.read_text(encoding='utf-8-sig'));out=Path(cfg['root'])/cfg['output']
    resolved=out/'REPAIRED_MANIFEST.json'
    if cfg.get('coverage_repairs') and resolved.exists():
        proof=json.loads((out/'COVERAGE_REPAIR_COMPLETE.json').read_text())
        if fd.sha(resolved)!=proof['resolved_manifest_sha256']:raise ValueError('Resolved manifest hash mismatch')
        cfg=json.loads(resolved.read_text())
    return path,cfg,out


def readonly(out):
    db=sqlite3.connect((Path(out)/'governance.sqlite').resolve().as_uri()+'?mode=ro',uri=True,timeout=120)
    db.row_factory=sqlite3.Row
    return db


def validate_idle(db,out):
    if db.execute('SELECT count(*) FROM events').fetchone()[0]:raise ValueError('Existing events block migration')
    if db.execute("SELECT count(*) FROM objects WHERE origin='SUPPLEMENT' AND (reviewed!=0 OR aligned!=0)").fetchone()[0]:raise ValueError('Reviewed/aligned supplement rows block migration')
    state_path=Path(out)/'PIPELINE.json'
    if state_path.exists():
        state=json.loads(state_path.read_text())
        for key in ['pid','child_pid']:
            pid=state.get(key)
            if not pid:continue
            try:os.kill(int(pid),0)
            except ProcessLookupError:continue
            except PermissionError:raise ValueError('Cannot establish idle process state')
            else:raise ValueError('Production PID still exists: '+str(pid))


def validate_correspondence(row,g,aff):
    old=fd.decode(row['raw'])
    if json.loads(row['meta'])['stats']['pixels']==0:
        if old.hausdorff_distance(fd.pixel_transform(g,aff))>1e-7:raise ValueError('Source polygon/order mismatch: '+row['oid'])
    elif old.hausdorff_distance(g)>1e-6:raise ValueError('Previously migrated polygon mismatch: '+row['oid'])


def scan(db,cfg,out,consume=None):
    result=[]
    for e in cfg['epochs']:
        started=time.monotonic();count=0;pixels=0
        with rasterio.open(Path(out)/e['label']/'supplement.tif') as ds:
            for i,g in enumerate(fd.supplement_pixel_shapes(ds)):
                if g is None:continue
                oid=e['label']+'_S'+str(i)
                row=db.execute("SELECT * FROM objects WHERE epoch=? AND oid=? AND origin='SUPPLEMENT'",(e['label'],oid)).fetchone()
                if row is None:raise ValueError('Missing existing source ID: '+oid)
                validate_correspondence(row,g,ds.transform)
                if consume:consume(e,row,g)
                count+=1;pixels+=round(g.area)
        expected=db.execute("SELECT count(*) FROM objects WHERE epoch=? AND origin='SUPPLEMENT'",(e['label'],)).fetchone()[0]
        if count!=expected:raise ValueError('Polygon count changed for '+e['label'])
        item=dict(epoch=e['label'],objects=count,source_pixels=pixels,seconds=time.monotonic()-started)
        result.append(item);print(json.dumps(item),flush=True)
    return result


def migrate(manifest,apply=False,backup=None,profile_shapes=False,report=None):
    initial,cfg,out=load_manifest(manifest);started=time.monotonic()
    with readonly(out) as db:
        counts=[list(r) for r in db.execute("SELECT epoch,count(*) FROM objects WHERE origin='SUPPLEMENT' AND json_extract(meta,'$.stats.pixels')=0 GROUP BY epoch")]
        result=dict(status='DRY_RUN',pending=counts,apply=apply,manifest=str(initial),manifest_sha256=fd.sha(initial))
        print(json.dumps(result),flush=True);validate_idle(db,out)
        if not apply:
            if profile_shapes:result['polygonization']=scan(db,cfg,out)
            result['seconds']=time.monotonic()-started
            if os.name!='nt':
                import resource
                result['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if report:fd.save(report,result)
            return result
    if not backup:raise ValueError('--backup is required')
    backup=Path(backup).resolve();receipt=backup.with_suffix(backup.suffix+'.json')
    with runner_lock(out):
        with readonly(out) as db:
            validate_idle(db,out);before=b0_fingerprint(db)
            if not counts:
                result.update(status='ALREADY_MIGRATED',b0_sha256=before)
                if report:fd.save(report,result)
                return result
            if backup.exists():
                if not receipt.exists():raise ValueError('Existing backup has no verification receipt')
                proof=json.loads(receipt.read_text())
                if proof['b0_sha256']!=before or proof['sha256']!=fd.sha(backup):raise ValueError('Backup identity mismatch')
            else:
                size=(out/'governance.sqlite').stat().st_size
                if shutil.disk_usage(out).free<size+3*(1<<30):raise ValueError('Insufficient backup plus transaction space')
                backup.parent.mkdir(parents=True,exist_ok=True)
                db.execute('VACUUM INTO ?',(str(backup),))
                with sqlite3.connect(backup) as check:
                    if check.execute('PRAGMA quick_check').fetchone()[0]!='ok':raise ValueError('Backup check failed')
                fd.save(receipt,dict(sha256=fd.sha(backup),bytes=backup.stat().st_size,b0_sha256=before,manifest_sha256=fd.sha(initial)))
                print('BACKUP_VERIFIED '+str(backup),flush=True)
        resolved=out/'REPAIRED_MANIFEST.json' if cfg.get('coverage_repairs') else initial
        j=fd.Job(resolved);changed=0
        try:
            with ExitStack() as stack:
                evidence={e['label']:({k:stack.enter_context(rasterio.open(v)) for k,v in e['evidence'].items()},stack.enter_context(rasterio.open(e['facade']))) for e in cfg['epochs']}
                j.db.execute('BEGIN IMMEDIATE')
                def consume(e,row,g):
                    nonlocal changed
                    if json.loads(row['meta'])['stats']['pixels']!=0:return
                    ds,facade=evidence[e['label']]
                    clean,meta,reviewed,retained=fd.build_object(j,row['oid'],'SUPPLEMENT',g,ds,facade)
                    j.db.execute("UPDATE objects SET raw=?,clean=?,geom=?,meta=?,reviewed=?,retained=? WHERE uid=? AND origin='SUPPLEMENT' AND reviewed=0 AND aligned=0",(fd.encode(g),fd.encode(clean),fd.encode(clean),json.dumps(meta),reviewed,retained,row['uid']))
                    j.db.execute('DELETE FROM object_index WHERE uid=?',(row['uid'],))
                    if not clean.is_empty:
                        a,b,c,d=clean.bounds;j.db.execute('INSERT INTO object_index VALUES(?,?,?,?,?)',(row['uid'],a,c,b,d))
                    changed+=1
                    if changed%500==0:print('MIGRATED_UNCOMMITTED '+str(changed),flush=True)
                result['polygonization']=scan(j.db,cfg,out,consume)
                after=b0_fingerprint(j.db)
                if before!=after:raise ValueError('B0 fingerprint changed; rolling back')
                bad=j.db.execute("SELECT count(*) FROM objects WHERE origin='SUPPLEMENT' AND json_extract(meta,'$.stats.pixels')=0").fetchone()[0]
                if bad:raise ValueError('Zero-support supplement rows remain')
                j.db.commit();j.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
            result.update(status='MIGRATED',changed=changed,b0_sha256=before,remaining_zero_support=0,backup=str(backup),seconds=time.monotonic()-started)
            if report:fd.save(report,result)
            print(json.dumps(result),flush=True);return result
        except BaseException:
            j.db.rollback();raise
        finally:j.close()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--manifest',required=True);ap.add_argument('--apply',action='store_true')
    ap.add_argument('--backup');ap.add_argument('--profile-shapes',action='store_true');ap.add_argument('--report');a=ap.parse_args()
    migrate(a.manifest,a.apply,a.backup,a.profile_shapes,a.report)


if __name__=='__main__':main()