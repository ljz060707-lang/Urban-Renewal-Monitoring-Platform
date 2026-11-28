"""Original-source continuation followed by replay and full roof evaluation."""
import json
import subprocess
import sys
import traceback
from pathlib import Path
import train_duration_control as run

m=run.m
OUT=m.ROOT/'work/temporal_duration_pipeline_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        assert json.loads((m.ROOT/'work/temporal_duration_control_smoke_20261128_v1/control/RESULTS.json').read_text('utf8'))['passed']
        jobs=[('training','train_duration_control.py',['--arm','control'],'temporal_duration_control_20261128_v1/control'),('checkpoint_replay','audit_duration_control.py',[],'temporal_duration_control_audit_20261128_v1'),('roof','evaluate_duration_roof.py',['--arm','control'],'temporal_duration_roof_control_20261128_v1')]
        for label,script,args,folder in jobs:
            with (OUT/f'{label}.stdout.log').open('w',encoding='utf8') as stdout,(OUT/f'{label}.stderr.log').open('w',encoding='utf8') as stderr:
                process=subprocess.Popen([sys.executable,str(Path(__file__).with_name(script)),*args],cwd=m.ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                m.status(OUT,'running',job=label,child_pid=process.pid)
                code=process.wait()
                if code:raise RuntimeError(f'{label} exitcode{code}; no automatic restart')
            assert json.loads((m.ROOT/'work'/folder/'RESULTS.json').read_text('utf8'))['complete']
        m.save(OUT/'RESULTS.json',dict(complete=True,all_training_and_validation_complete=True,production_qualified=False));m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
