"""Linux-only process/rollback integration test using isolated fake runners."""
import json,os,sqlite3,subprocess,sys,tempfile,time
from pathlib import Path
from upgrade_visual_workers import digest,save,stop,living


def case(base,fail):
    root=base/('rollback' if fail else 'success');root.mkdir();out=root/'out';out.mkdir()
    old=root/'old';new=root/'new';pins={}
    names=['src/urban_monitor/submeter/visual_review.py','src/untouched.py']
    for name in names:
        for folder in (old,new):
            p=folder/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('old')
        pins[name]=digest(old/name)
    allowed=['src/urban_monitor/submeter/visual_review.py','src/urban_monitor/submeter/visual_review_queue.py','src/urban_monitor/submeter/visual_workers.py']
    for name in allowed:(new/name).write_text('new '+name)
    if fail:(new/'fail').touch()
    model=root/'model.json';save(model,{})
    cfg=dict(root=str(root),output='out',source_root=str(old),source_sha256=pins,visual_receipt=str(model),coverage_repairs=[{'fixture':True}])
    manifest=root/'manifest.json';save(manifest,cfg)
    repaired=out/'REPAIRED_MANIFEST.json';save(repaired,cfg)
    save(out/'COVERAGE_REPAIR_COMPLETE.json',dict(resolved_manifest_sha256=digest(repaired)))
    save(out/'PIPELINE.json',dict(identity=digest(manifest),completed=['preflight','objects'],attempts={},stage='RUNNING_object_review'))
    validation=root/'validation.json';save(validation,dict(approved=True,workers=4,validation_count=1000,model_sha=digest(model),backend_sha256=digest(new/allowed[-1])))
    pilot=root/'pilot.json';save(pilot,dict(passed=True,count=32,validation_sha256=digest(validation),source_sha256={name:digest(new/name) for name in sorted(allowed)}))
    with sqlite3.connect(out/'governance.sqlite') as db:
        db.execute('create table objects(uid integer,reviewed integer)');db.executemany('insert into objects values (?,?)',[(1,0),(2,1)])
    child=root/'child.py';child.write_text('import time\ntime.sleep(600)\n')
    runner=root/'full_orchestrator_fixture.py'
    runner.write_text('''import json,sys,os,subprocess,time,hashlib
from pathlib import Path
p=Path(sys.argv[sys.argv.index('--manifest')+1]);cfg=json.loads(p.read_text());out=Path(cfg['root'])/cfg['output']
if (Path(cfg['source_root'])/'fail').exists():raise RuntimeError('injected startup failure')
s=json.loads((out/'PIPELINE.json').read_text());assert s['identity']==hashlib.sha256(p.read_bytes()).hexdigest()
c=subprocess.Popen([sys.executable,str(Path(cfg['root'])/'child.py'),'--stage','object_review'])
s.update(pid=os.getpid(),child_pid=c.pid,stage='RUNNING_object_review');(out/'PIPELINE.json').write_text(json.dumps(s))
time.sleep(600)
''')
    log=(root/'test.log').open('w');proc=subprocess.Popen([sys.executable,str(runner),'--manifest',str(manifest)],stdout=log,stderr=log,start_new_session=True)
    try:
        for _ in range(100):
            state=json.loads((out/'PIPELINE.json').read_text())
            if state.get('child_pid'):break
            time.sleep(.05)
        else:raise AssertionError('Fixture did not start')
        command=[sys.executable,str(Path(__file__).with_name('upgrade_visual_workers.py')),'--manifest',str(manifest),'--source',str(new),'--validation',str(validation),'--pilot',str(pilot)]
        result=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
        assert (result.returncode!=0)==fail,result.stdout
        for _ in range(100):
            state=json.loads((out/'PIPELINE.json').read_text())
            if state.get('pid')!=proc.pid and living(state.get('child_pid',0)):break
            time.sleep(.05)
        else:raise AssertionError('Production was not resumed')
        assert state['completed']==['preflight','objects']
        assert (state['identity']==digest(manifest))==fail
        assert living(state['pid']) and living(state['child_pid'])
        with sqlite3.connect(out/'governance.sqlite') as db:assert db.execute('select * from objects').fetchall()==[(1,0),(2,1)]
        receipt=json.loads(next((out/'runtime_upgrades').glob('*/UPGRADE.json')).read_text())
        assert receipt['status']==('ROLLED_BACK' if fail else 'RUNNING_VALIDATED_WORKERS')
        print(json.dumps(dict(case='rollback' if fail else 'success',passed=True,status=receipt['status'])),flush=True)
    finally:
        state=json.loads((out/'PIPELINE.json').read_text())
        if living(state.get('pid',0)):stop(state['pid'],state.get('child_pid'))
        proc.wait(timeout=10);log.close()


if __name__=='__main__':
    if os.name!='posix':raise SystemExit('Linux process test only')
    with tempfile.TemporaryDirectory(prefix='visual-upgrade-test-') as tmp:
        case(Path(tmp),False);case(Path(tmp),True)
