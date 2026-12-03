"""Isolated Linux lifecycle test; no production database or GPU is accessed."""
import hashlib,importlib.util,json,os,signal,sqlite3,subprocess,sys,tempfile,time
from pathlib import Path


def main():
    guard=Path(__file__).with_name('production_guard.py').resolve()
    spec=importlib.util.spec_from_file_location('guard_test',guard);g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    with tempfile.TemporaryDirectory(prefix='guard-lifecycle-') as tmp:
        root=Path(tmp);out=root/'out';out.mkdir();source=root/'source';module=source/'src/urban_monitor/submeter';module.mkdir(parents=True)
        (module/'full_orchestrator.py').write_text("import argparse,json,time,pathlib\np=argparse.ArgumentParser();p.add_argument('--manifest');a=p.parse_args();c=json.loads(pathlib.Path(a.manifest).read_text());o=pathlib.Path(c['root'])/c['output'];(o/'PIPELINE.json').write_text(json.dumps({'stage':'RUNNING_object_review'}));time.sleep(120)\n")
        with sqlite3.connect(out/'governance.sqlite') as db:
            db.executescript('CREATE TABLE objects(origin TEXT,meta TEXT,reviewed INTEGER);CREATE TABLE events(reviewed INTEGER);')
            db.execute("INSERT INTO objects VALUES('B0','{}',1)")
        manifest=root/'MANIFEST.json';manifest.write_text(json.dumps(dict(root=str(root),output='out',source_root=str(source),compute_python=sys.executable)))
        proof=root/'MIGRATION.json';proof.write_text(json.dumps(dict(status='MIGRATED',manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())))
        cmd=[sys.executable,str(guard),'--manifest',str(manifest),'--migration-receipt',str(proof),'--interval','1']
        p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            for _ in range(30):
                if (out/'HEARTBEAT.json').exists():break
                if p.poll() is not None:raise RuntimeError(p.communicate())
                time.sleep(.2)
            h=json.loads((out/'HEARTBEAT.json').read_text());child=h['orchestrator_pid']
            assert g.live_status(out)['status']=='RUNNING'
            duplicate=subprocess.run(cmd,capture_output=True,text=True,timeout=15)
            assert duplicate.returncode!=0 and 'BlockingIOError' in duplicate.stderr
            p.send_signal(signal.SIGTERM);p.wait(timeout=15)
            assert g.process_identity(child) is None
            assert g.live_status(out)['status']=='STOPPED'
            print(json.dumps(dict(single_writer=True,heartbeat_running=True,termination_stops_children=True,stopped_visible=True,production_accessed=False)))
        finally:
            if p.poll() is None:p.kill();p.wait()


if __name__=='__main__':main()
