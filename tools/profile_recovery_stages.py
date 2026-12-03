"""Measure all production stages on independent small real-image manifests.

Records failed stages too; never approves bad geometry to make a pilot pass.
"""
import argparse,json,os,resource,sqlite3,subprocess,time,threading,hashlib
from pathlib import Path


def save(path,value):
    path=Path(path);p=path.with_suffix('.tmp');p.write_text(json.dumps(value,indent=2));p.replace(path)


def run(manifest):
    manifest=Path(manifest).resolve();cfg=json.loads(manifest.read_text());out=Path(cfg['root'])/cfg['output'];out.mkdir(parents=True,exist_ok=True)
    for name,digest in cfg.get('source_sha256',{}).items():
        if hashlib.sha256((Path(cfg['source_root'])/name).read_bytes()).hexdigest()!=digest:raise ValueError('Pinned pilot source changed: '+name)
    stages=['preflight','supplement','objects','object_review','geometry_proposals','geometry_review','alignment','registration','tracking','events','event_review']
    receipt=out/'PROFILE.json';state=json.loads(receipt.read_text()) if receipt.exists() else dict(manifest=str(manifest),stages=[],final_delivery_ready=False)
    def stage(name,tag=None):
        tag=tag or name
        if any(r['stage']==tag and r['exit_code']==0 for r in state['stages']):return True
        start=time.monotonic();bytes_before=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
        runtime=cfg['review_python'] if name.endswith('_review') else cfg['compute_python']
        env={**os.environ,'PYTHONPATH':cfg['source_root']+'/src','OMP_NUM_THREADS':'4','GDAL_CACHEMAX':'512'}
        log=out/(tag+'.profile.log');samples=[];stop=threading.Event()
        def sample():
            while not stop.is_set():
                try:
                    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True,timeout=10).strip()
                    samples.append(dict(at=time.time(),gpu=gpu))
                except (OSError,subprocess.SubprocessError):pass
                stop.wait(1)
        monitor=threading.Thread(target=sample);monitor.start()
        with log.open('a') as f:
            p=subprocess.Popen([runtime,'-u','-m','urban_monitor.submeter.full_delivery','--manifest',str(manifest),'--stage',name],stdout=f,stderr=subprocess.STDOUT,env=env)
            _,code,measured=os.wait4(p.pid,0);p.returncode=os.waitstatus_to_exitcode(code)
        stop.set();monitor.join();elapsed=time.monotonic()-start
        result=dict(stage=tag,operation=name,seconds=elapsed,exit_code=p.returncode,peak_rss_kib=measured.ru_maxrss,user_seconds=measured.ru_utime,system_seconds=measured.ru_stime,input_blocks=measured.ru_inblock,output_blocks=measured.ru_oublock,gpu_samples=samples)
        result['gpu_sampling_interval_seconds']=1
        result['output_bytes_growth']=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())-bytes_before
        db=out/'governance.sqlite'
        if db.exists():
            with sqlite3.connect(db) as c:
                result['counts']={t:c.execute('SELECT count(*) FROM '+t).fetchone()[0] for t in ['objects','reviews','events']}
                result['geometry_repairs_pending']=c.execute("SELECT count(*) FROM objects WHERE retained=1 AND json_extract(meta,'$.geometry_repair_required')=1").fetchone()[0]
                result['progress_counters']={r[0]:json.loads(r[1]) for r in c.execute('SELECT key,value FROM progress')}
        state['stages'].append(result);state['stage']=tag;save(receipt,state)
        print(json.dumps(result),flush=True)
        # Keep going to measure later stages, except execution errors that make
        # downstream data unusable. Final audit still blocks incomplete results.
        if p.returncode and name!='audit':state['status']='FAILED';save(receipt,state);return False
        return p.returncode==0
    for name in stages:
        if not stage(name):return 1
    for iteration in range(cfg.get('max_recovery_rounds',12)):
        with sqlite3.connect(out/'governance.sqlite') as c:
            exists=c.execute("SELECT 1 FROM sqlite_master WHERE name='recovery'").fetchone()
            pending=c.execute("SELECT count(*) FROM recovery WHERE status='PENDING'").fetchone()[0] if exists else 0
            excluded=c.execute("SELECT count(*) FROM events WHERE json_extract(meta,'$.excluded_by_visual')=1").fetchone()[0]
        if not pending and not excluded:break
        for name in ['recovery','object_review','geometry_proposals','geometry_review','alignment']:
            if not stage(name,name+'_'+str(iteration)):return 1
        marker='rebuilt_'+str(iteration)
        if marker not in state:
            with sqlite3.connect(out/'governance.sqlite') as c:c.execute('DELETE FROM events');c.execute("DELETE FROM progress WHERE key LIKE 'events_%'");c.commit()
            state[marker]=True;save(receipt,state)
        for name in ['tracking','events','event_review']:
            if not stage(name,name+'_'+str(iteration)):return 1
    if not stage('export'):return 1
    stage('audit')
    state['status']='COMPLETE' if state['stages'][-1]['exit_code']==0 else 'AUDIT_BLOCKED'
    state['final_delivery_ready']=state['status']=='COMPLETE';save(receipt,state)
    if state['final_delivery_ready']:
        delivery=json.loads((out/'DELIVERY.json').read_text())
        if not delivery['final_delivery_ready']:raise ValueError('Audit did not seal pilot delivery')
        save(out/'PIPELINE.json',dict(stage='CLOUD_DELIVERY_READY_PENDING_VERIFIED_DOWNLOAD',completed=[s['stage'] for s in state['stages'] if s['exit_code']==0],final_delivery_ready=True,pilot_only=True,observed_from_profile=True,updated_at=time.time()))
    return 0 if state['final_delivery_ready'] else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);a=p.parse_args();raise SystemExit(run(a.manifest))
