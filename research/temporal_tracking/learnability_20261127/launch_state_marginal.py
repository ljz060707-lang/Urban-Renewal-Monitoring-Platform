"""Original-source continuation followed by replay and full roof evaluation."""
import json
import subprocess
import sys
import traceback
from pathlib import Path
import train_state_marginal as run

m=run.m
OUT=m.ROOT/'work/temporal_state_marginal_pipeline_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        assert json.loads((m.ROOT/'work/temporal_state_marginal_smoke_20261128_v1/marginal/RESULTS.json').read_text('utf8'))['passed']
        jobs=[('training','train_state_marginal.py',['--arm','marginal'],'temporal_state_marginal_20261128_v1/marginal'),('checkpoint_replay','audit_state_marginal.py',[],'temporal_state_marginal_audit_20261128_v1'),('roof','evaluate_state_marginal_roof.py',['--arm','marginal'],'temporal_state_marginal_roof_marginal_20261128_v1')]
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
