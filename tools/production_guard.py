"""Linux service wrapper: migration gate, single writer, process identity, heartbeat.

The numerical coordinator remains sealed. This wrapper adds restart supervision
and observable liveness without changing model decisions or stage completion.
"""
from __future__ import annotations
import argparse,hashlib,json,os,signal,sqlite3,subprocess,time
from pathlib import Path


def save(path,obj):
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)


def process_identity(pid):
    try:
        root=Path('/proc')/str(int(pid));stat=root.joinpath('stat').read_text()
        fields=stat[stat.rfind(')')+2:].split()
        if fields[0]=='Z':return None
        return dict(pid=int(pid),start_ticks=int(fields[19]),command=root.joinpath('cmdline').read_bytes().replace(b'\0',b' ').decode())
    except (FileNotFoundError,ProcessLookupError,ValueError):return None


def assess(heartbeat,boot_id,now,process=None):
    if not heartbeat:return dict(status='STOPPED',reason='No service heartbeat')
    if heartbeat.get('boot_id')!=boot_id:return dict(status='STOPPED',reason='Heartbeat belongs to an earlier boot')
    if heartbeat.get('status')=='COMPLETED':return dict(status='COMPLETED',reason=None)
    if heartbeat.get('status')=='STOPPED':return dict(status='STOPPED',reason=heartbeat.get('reason','Service stopped'))
    if process is not None and (not process or process.get('start_ticks')!=heartbeat.get('orchestrator_start_ticks')):
        return dict(status='STOPPED',reason='Coordinator PID missing or reused')
    if now-heartbeat.get('ts',0)>300:return dict(status='STALE',reason='Heartbeat older than five minutes')
    if heartbeat.get('status')=='STALE':return dict(status='STALE',reason=heartbeat.get('reason','No object progress'))
    return dict(status=heartbeat.get('status','RUNNING'),reason=heartbeat.get('reason'))


def read_json(path,default=None):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return default


def counts(dbpath):
    with sqlite3.connect(Path(dbpath).resolve().as_uri()+'?mode=ro',uri=True,timeout=5) as db:
        done=db.execute('SELECT count(*) FROM objects WHERE reviewed=1').fetchone()[0]
        events=db.execute('SELECT count(*) FROM events WHERE reviewed=1').fetchone()[0]
    return done,events


def live_status(out):
    h=read_json(Path(out)/'HEARTBEAT.json',{})
    p=process_identity(h.get('orchestrator_pid',0)) or {}
    result=assess(h,Path('/proc/sys/kernel/random/boot_id').read_text().strip(),time.time(),p)
    return dict(**result,heartbeat=h,checked_at=time.time())


def run(manifest,migration_receipt,interval=30):
    import fcntl
    manifest=Path(manifest).resolve();cfg=read_json(manifest);out=Path(cfg['root'])/cfg['output']
    proof=read_json(migration_receipt)
    if not proof or proof['status'] not in ('MIGRATED','ALREADY_MIGRATED') or proof['manifest_sha256']!=hashlib.sha256(manifest.read_bytes()).hexdigest():raise ValueError('Migration gate not satisfied')
    with sqlite3.connect(out/'governance.sqlite') as db:
        if db.execute("SELECT count(*) FROM objects WHERE origin='SUPPLEMENT' AND json_extract(meta,'$.stats.pixels')=0").fetchone()[0]:raise ValueError('Zero-support supplement blocks startup')
    lock=Path('/run/xian-orchestrator.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # An old manually launched coordinator must not become a second writer.
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        identity=process_identity(int(entry.name))
        if identity and '-m urban_monitor.submeter.full_orchestrator ' in identity['command']:
            raise ValueError('Existing coordinator must be stopped first: '+str(entry.name))
    env={**os.environ,'PYTHONPATH':cfg['source_root']+'/src','PYTHONUNBUFFERED':'1'}
    cmd=[cfg['compute_python'],'-u','-m','urban_monitor.submeter.full_orchestrator','--manifest',str(manifest)]
    child=subprocess.Popen(cmd,env=env,cwd=cfg['root'],start_new_session=True)
    identity=process_identity(child.pid);boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();last=None;last_change=time.time()
    def terminated(sig,frame):raise SystemExit(128+sig)
    signal.signal(signal.SIGTERM,terminated)
    try:
        while child.poll() is None:
            now=time.time();p=read_json(out/'PIPELINE.json',{});stage=p.get('stage','STARTING')
            try:done,event_done=counts(out/'governance.sqlite');error=None
            except sqlite3.Error as exc:done,event_done=last[1:3] if last else (None,None);error=str(exc)
            current=read_json(out/'CURRENT.json',{})
            # Non-review stages advance geometry/IO counters without changing
            # the object count. Use their actual progress timestamp as well.
            key=(stage,done,event_done,current.get('at'))
            if key!=last:last=key;last_change=now
            stalled=stage.startswith('RUNNING_') and now-last_change>900
            save(out/'HEARTBEAT.json',dict(status='STALE' if stalled else 'RUNNING',reason='No stage progress for 15 minutes' if stalled else error,pid=os.getpid(),guard_start_ticks=process_identity(os.getpid())['start_ticks'],orchestrator_pid=child.pid,orchestrator_start_ticks=identity['start_ticks'],boot_id=boot,ts=now,stage=stage,objects_done=done,events_done=event_done,last_progress_at=last_change))
            time.sleep(interval)
        if child.returncode:raise RuntimeError('Coordinator exited: '+str(child.returncode))
        save(out/'HEARTBEAT.json',dict(status='COMPLETED',boot_id=boot,ts=time.time(),stage=read_json(out/'PIPELINE.json',{}).get('stage')))
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        if child.returncode:
            h=read_json(out/'HEARTBEAT.json',{});h.update(status='STOPPED',reason='Coordinator exited or service stopped',ts=time.time(),boot_id=boot);save(out/'HEARTBEAT.json',h)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest');p.add_argument('--migration-receipt');p.add_argument('--status-out');p.add_argument('--interval',type=int,default=30);a=p.parse_args()
    if a.status_out:print(json.dumps(live_status(a.status_out)))
    else:run(a.manifest,a.migration_receipt,a.interval)
