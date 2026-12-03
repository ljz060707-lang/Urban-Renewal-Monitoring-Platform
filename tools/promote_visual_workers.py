"""Finish replay -> real-object pilot -> execution-only upgrade unattended."""
import argparse,hashlib,json,os,signal,subprocess,time
from pathlib import Path
from upgrade_visual_workers import living,save,digest,stop


def main():
    p=argparse.ArgumentParser()
    for name in ('manifest','source','benchmark'):p.add_argument('--'+name,required=True)
    a=p.parse_args();manifest=Path(a.manifest).resolve();source=Path(a.source).resolve();bench=Path(a.benchmark).resolve()
    cfg=json.loads(manifest.read_text());root=Path(cfg['root']);out=root/cfg['output'];status_path=bench/'PROMOTION.json';validation=bench/'RESULT.json'
    def status(stage,**detail):save(status_path,dict(stage=stage,at=time.time(),**detail))
    status('WAITING_EXTENDED_REPLAY')
    deadline=time.time()+12000
    while time.time()<deadline:
        supervisor=bench/'SUPERVISOR.json'
        if supervisor.exists() and json.loads(supervisor.read_text()).get('production_resumed'):
            break
        time.sleep(10)
    else:status('NOT_DEPLOYED',reason='Replay watchdog deadline');return
    if not validation.exists() or not json.loads(validation.read_text()).get('approved'):
        status('NOT_DEPLOYED',reason='Extended replay did not pass; original backend retained');return
    # Wait for the production coordinator to finish its controlled retry delay.
    for _ in range(60):
        state=json.loads((out/'PIPELINE.json').read_text())
        if state['stage']=='RUNNING_object_review' and living(state.get('child_pid',0)):break
        time.sleep(2)
    else:status('NOT_DEPLOYED',reason='Production is not in object review');return
    parent=state['pid'];child=state['child_pid']
    assert b'full_orchestrator' in Path(f'/proc/{parent}/cmdline').read_bytes()
    assert b'--stage\x00object_review' in Path(f'/proc/{child}/cmdline').read_bytes()
    original_args=[x.decode() for x in Path(f'/proc/{parent}/cmdline').read_bytes().rstrip(b'\0').split(b'\0')]
    original_env=dict(x.decode().split('=',1) for x in Path(f'/proc/{parent}/environ').read_bytes().split(b'\0') if b'=' in x)
    original_cwd=os.readlink(f'/proc/{parent}/cwd')
    selection=bench/'PILOT_SELECTION.json';pilot_proof=bench/'PILOT_ACCEPTANCE.json';pilot_script=Path(__file__).with_name('pilot_visual_workers.py')
    serial=root/'outputs/speed_workers_pilot_serial';parallel=root/'outputs/speed_workers_pilot_parallel'
    for folder in (serial,parallel):
        if folder.exists():raise ValueError('Pilot output already exists: '+str(folder))
    os.kill(parent,signal.SIGSTOP)
    try:
        state.update(stage='BENCHMARKING_REAL_OBJECT_PILOT',detail={'promotion_status':str(status_path)},updated_at=time.time())
        save(out/'PIPELINE.json',state)
        os.kill(child,signal.SIGTERM)
        for _ in range(60):
            if not living(child):break
            time.sleep(.5)
        if living(child):os.kill(child,signal.SIGKILL)
        # The resolved manifest is the actual current imagery binding.
        resolved=out/'REPAIRED_MANIFEST.json'
        for label,folder,source_root in [('serial',serial,Path(cfg['source_root'])),('parallel',parallel,source)]:
            status('RUNNING_REAL_OBJECT_PILOT',arm=label,workers=json.loads(validation.read_text())['workers'])
            command=[cfg['review_python'],'-u',str(pilot_script),'--manifest',str(resolved),'--output',str(folder.relative_to(root)),'--selection',str(selection)]
            if label=='parallel':command+=['--validation',str(validation)]
            env={**os.environ,'PYTHONPATH':str(source_root/'src'),'OMP_NUM_THREADS':'4','GDAL_CACHEMAX':'512'}
            with (bench/('pilot_'+label+'.log')).open('a') as log:
                subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800,check=True)
        left=json.loads((serial/'PILOT.json').read_text());right=json.loads((parallel/'PILOT.json').read_text())
        names=['src/urban_monitor/submeter/visual_review.py','src/urban_monitor/submeter/visual_review_queue.py','src/urban_monitor/submeter/visual_workers.py']
        passed=left['results']==right['results'] and left['count']==right['count']==32 and all(r['reviewed']==1 for r in right['results'])
        proof=dict(passed=passed,count=right['count'],validation_sha256=digest(validation),source_sha256={name:digest(source/name) for name in sorted(names)},serial_seconds=left['seconds'],parallel_seconds=right['seconds'],speedup=left['seconds']/right['seconds'],independent_accuracy_certified=False,at=time.time())
        save(pilot_proof,proof)
    except BaseException as exc:
        status('NOT_DEPLOYED',reason='Pilot failed',error=repr(exc));return
    finally:
        # A fresh coordinator restores the full retry budget after intentional
        # benchmark interruptions. It keeps the exact old manifest and code.
        stop(parent,child)
        with (out/'post_worker_pilot_resume.log').open('a') as log:
            resumed=subprocess.Popen(original_args,env=original_env,cwd=original_cwd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(bench/'PILOT_PRODUCTION_RESUMED.json',dict(pid=resumed.pid,at=time.time()))
    if not proof['passed']:
        status('NOT_DEPLOYED',reason='Actual-object decisions/geometries differ');return
    if proof['speedup']<=1:
        status('NOT_DEPLOYED',reason='Actual-object pilot has no end-to-end speed gain',pilot=proof);return
    for _ in range(60):
        state=json.loads((out/'PIPELINE.json').read_text())
        if state['stage']=='RUNNING_object_review' and state.get('child_pid')!=child:break
        time.sleep(2)
    else:status('NOT_DEPLOYED',reason='Original runner did not resume after pilot');return
    status('UPGRADING_VALIDATED_BACKEND',pilot=proof)
    command=['python3',str(Path(__file__).with_name('upgrade_visual_workers.py')),'--manifest',str(manifest),'--source',str(source),'--validation',str(validation),'--pilot',str(pilot_proof)]
    try:
        with (bench/'upgrade.log').open('a') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        receipt=json.loads((out/'LATEST_RUNTIME_UPGRADE.json').read_text())
        status('DEPLOYED',upgrade=receipt,pilot=proof)
    except BaseException as exc:status('UPGRADE_FAILED_CHECK_ROLLBACK',error=repr(exc))


if __name__=='__main__':main()
