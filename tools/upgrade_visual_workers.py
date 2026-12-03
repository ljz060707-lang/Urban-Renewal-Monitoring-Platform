"""Audited execution-only migration of a running Linux review coordinator.

Requires replay and actual-object pilot receipts. Preserves all observations and
completed stages. Rolls back manifests and resumes the original runner on error.
"""
import argparse,hashlib,json,os,signal,sqlite3,subprocess,time
from pathlib import Path


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def prepare(manifest,source,validation,pilot):
    manifest=Path(manifest);source=Path(source);validation=Path(validation)
    cfg=json.loads(manifest.read_text());result=json.loads(validation.read_text());proof=json.loads(Path(pilot).read_text())
    old_source=Path(cfg['source_root'])
    if not result.get('approved') or result.get('validation_count',0)<1000 or result.get('workers') not in (2,4,8):raise ValueError('Extended replay not approved')
    if result['model_sha']!=digest(cfg['visual_receipt']):raise ValueError('Different visual model')
    if not proof.get('passed') or proof.get('validation_sha256')!=digest(validation) or proof.get('count',0)<32:raise ValueError('Actual-object pilot not passed')
    backend='src/urban_monitor/submeter/visual_workers.py'
    if digest(source/backend)!=result['backend_sha256']:raise ValueError('Backend changed since replay')
    allowed={'src/urban_monitor/submeter/visual_review.py','src/urban_monitor/submeter/visual_review_queue.py',backend}
    pins=dict(cfg['source_sha256'])
    for name,sha in pins.items():
        if digest(old_source/name)!=sha:raise ValueError('Original source changed: '+name)
        if name not in allowed and digest(source/name)!=sha:raise ValueError('Unrelated source change: '+name)
    for name in allowed:pins[name]=digest(source/name)
    if proof.get('source_sha256')!={name:pins[name] for name in sorted(allowed)}:raise ValueError('Pilot did not test the selected production files')
    runtime=dict(source_root=str(source),source_sha256=pins,visual_workers=result['workers'],visual_workers_validation=str(validation),visual_workers_validation_sha256=digest(validation))
    return cfg,runtime


def living(pid):
    p=Path(f'/proc/{pid}/status')
    return p.exists() and '\nState:\tZ' not in p.read_text()


def stop(parent,child):
    if not living(parent):return
    assert b'full_orchestrator' in Path(f'/proc/{parent}/cmdline').read_bytes()
    os.kill(parent,signal.SIGSTOP)
    try:
        if child and living(child):
            assert b'--stage\x00object_review' in Path(f'/proc/{child}/cmdline').read_bytes()
            os.kill(child,signal.SIGTERM)
            for _ in range(60):
                if not living(child):break
                time.sleep(.5)
            if living(child):os.kill(child,signal.SIGKILL)
        os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT)
        for _ in range(40):
            if not living(parent):break
            time.sleep(.25)
        if living(parent):raise RuntimeError('Coordinator did not stop')
    except BaseException:
        if living(parent):os.kill(parent,signal.SIGCONT)
        raise


def main():
    p=argparse.ArgumentParser()
    for name in ('manifest','source','validation','pilot'):p.add_argument('--'+name,required=True)
    a=p.parse_args();manifest=Path(a.manifest).resolve()
    cfg,runtime=prepare(manifest,a.source,a.validation,a.pilot)
    out=Path(cfg['root'])/cfg['output'];state_path=out/'PIPELINE.json';state=json.loads(state_path.read_text())
    if state['stage']!='RUNNING_object_review':raise ValueError('Only migrate active object review')
    if state['identity']!=digest(manifest):raise ValueError('Different production identity')
    parent=state['pid'];child=state.get('child_pid')
    args=[x.decode() for x in Path(f'/proc/{parent}/cmdline').read_bytes().rstrip(b'\0').split(b'\0')]
    if str(manifest) not in args:raise ValueError('Coordinator manifest mismatch')
    env=dict(x.decode().split('=',1) for x in Path(f'/proc/{parent}/environ').read_bytes().split(b'\0') if b'=' in x)
    cwd=os.readlink(f'/proc/{parent}/cwd')
    folder=out/'runtime_upgrades'/time.strftime('%Y%m%dT%H%M%SZ',time.gmtime());folder.mkdir(parents=True)
    repaired=out/'REPAIRED_MANIFEST.json';coverage=out/'COVERAGE_REPAIR_COMPLETE.json'
    if not cfg.get('coverage_repairs'):raise ValueError('This migration requires a sealed resolved manifest')
    rec=json.loads(coverage.read_text())
    if rec['resolved_manifest_sha256']!=digest(repaired):raise ValueError('Resolved manifest changed')
    files=[state_path,repaired,coverage];backups={str(path):path.read_bytes() for path in files}
    for path in files:(folder/('PREVIOUS_'+path.name)).write_bytes(backups[str(path)])
    (folder/'PREVIOUS_INITIAL_MANIFEST.json').write_bytes(manifest.read_bytes())
    next_manifest=folder/'MANIFEST.json';new_cfg={**cfg,**runtime};save(next_manifest,new_cfg)
    resolved=json.loads(repaired.read_text());new_resolved={**resolved,**runtime}
    assert all(new_resolved[k]==resolved[k] for k in resolved if k not in runtime)
    with sqlite3.connect(out/'governance.sqlite') as db:
        counts=db.execute('SELECT count(*),sum(reviewed),sum(reviewed=0) FROM objects').fetchone()
    record=dict(status='PREPARED',old_manifest=str(manifest),new_manifest=str(next_manifest),old_identity=state['identity'],new_identity=digest(next_manifest),completed=state['completed'],objects_before=counts,workers=runtime['visual_workers'],validation_sha256=digest(a.validation),pilot_sha256=digest(a.pilot),at=time.time())
    save(folder/'UPGRADE.json',record);new_process=None
    def launch(command,environment,name):
        log=(out/name).open('a');return subprocess.Popen(command,env=environment,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        stop(parent,child)
        save(repaired,new_resolved);rec['resolved_manifest_sha256']=digest(repaired);rec['runtime_upgrade']=str(folder/'UPGRADE.json');save(coverage,rec)
        state.update(identity=digest(next_manifest),resolved_manifest_sha256=digest(repaired),runtime_upgrade=str(folder/'UPGRADE.json'));save(state_path,state)
        new_args=[str(next_manifest) if x==str(manifest) else x for x in args]
        new_env={**env,'PYTHONPATH':runtime['source_root']+'/src'}
        new_process=launch(new_args,new_env,'runtime_upgrade.log')
        for _ in range(30):
            if new_process.poll() is not None:raise RuntimeError('New coordinator exited')
            current=json.loads(state_path.read_text())
            if current.get('pid')==new_process.pid and current.get('stage')=='RUNNING_object_review' and current.get('child_pid')!=child:break
            time.sleep(1)
        else:raise RuntimeError('New coordinator did not launch review')
        record.update(status='RUNNING_VALIDATED_WORKERS',new_pid=new_process.pid,finished=time.time());save(folder/'UPGRADE.json',record);save(out/'LATEST_RUNTIME_UPGRADE.json',record)
    except BaseException as exc:
        if new_process and living(new_process.pid):
            current=json.loads(state_path.read_text());stop(new_process.pid,current.get('child_pid'))
        for path,data in backups.items():Path(path).write_bytes(data)
        if living(parent):os.kill(parent,signal.SIGCONT);old_pid=parent
        else:old_pid=launch(args,env,'runtime_upgrade_rollback.log').pid
        record.update(status='ROLLED_BACK',error=repr(exc),resumed_pid=old_pid,finished=time.time());save(folder/'UPGRADE.json',record);raise
    print(json.dumps(record))


if __name__=='__main__':main()
