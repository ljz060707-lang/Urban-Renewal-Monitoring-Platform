"""Sequential dependency runner; compute/review runtimes never overlap on GPU.

The cloud runner remains alive across stage boundaries. Each subprocess owns
its GPU context and releases it at exit. Restart resumes object transactions.
"""
from __future__ import annotations
import argparse,hashlib,json,os,subprocess,sys,time,sqlite3
from pathlib import Path

def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)

def run(manifest):
    from .review_backend import api_settings, review_mode
    manifest = Path(manifest).resolve()
    cfg = json.loads(manifest.read_text(encoding='utf-8-sig'))
    mode = review_mode(cfg)
    if mode == 'api':
        api_settings(cfg, require_key=True)
    root = Path(cfg['root']).resolve()
    out = (root / cfg['output']).resolve()
    if root not in out.parents:
        raise ValueError('Output must be a separate child of the batch root')
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'runner.lock').open('a+b') as lock:
        lock.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_locked(manifest, cfg, out, mode)


def _run_locked(manifest, cfg, out, mode):
    identity=hashlib.sha256(manifest.read_bytes()).hexdigest();state_path=out/'PIPELINE.json'
    state=json.loads(state_path.read_text(encoding='utf-8-sig')) if state_path.exists() else dict(identity=identity,completed=[],attempts={},final_delivery_ready=False)
    if state['identity']!=identity:raise ValueError('Cannot resume a different manifest in the same output directory')
    state.update(review_mode=mode, pid=os.getpid(),started_at=state.get('started_at',time.time()),complete_pipeline_automatically_queued=True)
    for name,expected in cfg.get('source_sha256',{}).items():
        actual=hashlib.sha256((Path(cfg['source_root'])/name).read_bytes()).hexdigest()
        if actual!=expected:raise ValueError('Executed code differs from pinned source: '+name)
    env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONNOUSERSITE='1',PYTHONPATH=cfg['source_root']+'/src',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='4',GDAL_CACHEMAX='512')
    def status(stage,detail=None):
        state.update(stage=stage,detail=detail,updated_at=time.time());save(state_path,state)
    # Await sealed upstream artifacts, never read an actively-written raster.
    while True:
        missing=[p for e in cfg['epochs'] for p in [e['source'],e['objects'],e['facade_receipt']] if not Path(p).exists()]
        if not missing:break
        status('WAITING_FOR_SEALED_INPUTS',missing);time.sleep(30)
    while mode == 'local' and not Path(cfg['visual_receipt']).exists():status('WAITING_FOR_VISUAL_MODEL');time.sleep(30)
    if cfg.get('smoke_export_receipt'):
        while not Path(cfg['smoke_export_receipt']).exists():status('WAITING_FOR_REAL_IMAGE_EXPORT_SMOKE');time.sleep(30)
    def stage(name,tag=None):
        tag=tag or name
        if tag in state['completed']:return
        reviewing = name.endswith('_review')
        runtime = cfg['compute_python']
        if reviewing and mode == 'local':
            runtime = cfg['review_python']
        elif reviewing and mode == 'api':
            runtime = cfg.get('api_python', runtime)
        stage_env = env.copy()
        if not (reviewing and mode == 'api'):
            stage_env.pop('URBAN_VISION_API_KEY', None)
        attempts = 1 if reviewing and mode == 'api' else 3
        log=out/(tag+'.log')
        for attempt in range(1,attempts+1):
            state['attempts'][tag]=state['attempts'].get(tag,0)+1;status('RUNNING_'+tag)
            with log.open('a',encoding='utf-8') as f:
                p=subprocess.Popen([runtime,'-u','-m','urban_monitor.submeter.full_delivery','--manifest',str(manifest),'--stage',name],stdout=f,stderr=subprocess.STDOUT,env=stage_env)
                state['child_pid']=p.pid;save(state_path,state)
                while p.poll() is None:
                    try:
                        p.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        status('RUNNING_'+tag)
            if p.returncode==0:
                state['completed'].append(tag);state.pop('child_pid',None);status('COMPLETED_'+tag);return
            if attempt == attempts:break
            status('RETRY_'+tag,dict(exit_code=p.returncode,attempt=attempt,log=str(log)));time.sleep(15)
        raise RuntimeError(f'Stage {tag} failed after {attempts} attempt(s). See {log}')
    try:
        if cfg.get('coverage_repairs'):
            stage('coverage_repair')
            manifest=out/'REPAIRED_MANIFEST.json'
            receipt=json.loads((out/'COVERAGE_REPAIR_COMPLETE.json').read_text(encoding='utf-8-sig'))
            digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
            if digest!=receipt['resolved_manifest_sha256']:raise ValueError('Resolved input manifest changed')
            state['resolved_manifest_sha256']=digest;save(state_path,state)
        for name in ['preflight','supplement','objects','object_review','geometry_proposals','geometry_review','alignment','registration','tracking','events','event_review']:stage(name)
        # Visual review can discover a missed observation or a false candidate.
        # Recover, re-review and re-associate instead of merely changing labels.
        for iteration in range(cfg.get('max_recovery_rounds',3)):
            if 'recovery_round_'+str(iteration) in state['completed']:continue
            with sqlite3.connect(out/'governance.sqlite') as db:
                pending=db.execute("SELECT count(*) FROM recovery WHERE status='PENDING'").fetchone()[0]
                stale=db.execute("SELECT count(*) FROM events WHERE json_extract(meta,'$.excluded_by_visual')=1").fetchone()[0]
            if not pending and not stale and state.get('active_recovery_round')!=iteration:break
            state['active_recovery_round']=iteration;save(state_path,state)
            stage('recovery',f'recovery_{iteration}')
            stage('object_review',f'object_review_{iteration}')
            stage('geometry_proposals',f'geometry_proposals_{iteration}');stage('geometry_review',f'geometry_review_{iteration}')
            stage('alignment',f'alignment_{iteration}')
            marker='rebuild_'+str(iteration)
            if marker not in state['completed']:
                with sqlite3.connect(out/'governance.sqlite') as db:
                    db.execute('DELETE FROM events');db.execute("DELETE FROM progress WHERE key LIKE 'events_%'");db.commit()
                state['completed'].append(marker);save(state_path,state)
            stage('tracking',f'tracking_{iteration}');stage('events',f'events_{iteration}');stage('event_review',f'event_review_{iteration}')
            state['completed'].append('recovery_round_'+str(iteration));state.pop('active_recovery_round',None);save(state_path,state)
        stage('export');stage('audit')
        receipt=json.loads((out/'DELIVERY.json').read_text(encoding='utf-8-sig'))
        state['final_delivery_ready'] = receipt['final_delivery_ready']
        status('LOCAL_DELIVERY_READY' if cfg.get('execution_location') == 'local'
               else 'CLOUD_DELIVERY_READY_PENDING_VERIFIED_DOWNLOAD')
    except BaseException as exc:
        state['final_delivery_ready']=False;status('FAILED_REQUIRES_REPAIR',str(exc));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args();run(a.manifest)
