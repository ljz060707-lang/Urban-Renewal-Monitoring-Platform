"""Original-source continuation followed by replay and full roof evaluation."""
import json
import subprocess
import sys
import traceback
from pathlib import Path
import train_translation_core as run

m=run.m
OUT=m.ROOT/'work/temporal_translation_core_pipeline_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        for arm in ['core_control','translated_core']:
            assert json.loads((m.ROOT/'work/temporal_translation_core_smoke_20261128_v1'/arm/'RESULTS.json').read_text('utf8'))['passed']
        jobs=[('control','train_translation_core.py',['--arm','core_control'],'temporal_translation_core_20261128_v1/core_control'),('translated','train_translation_core.py',['--arm','translated_core'],'temporal_translation_core_20261128_v1/translated_core'),('replay','audit_translation_core.py',[],'temporal_translation_core_audit_20261128_v1')]
        for label,script,args,folder in jobs:
            with (OUT/f'{label}.stdout.log').open('w',encoding='utf8') as stdout,(OUT/f'{label}.stderr.log').open('w',encoding='utf8') as stderr:
                process=subprocess.Popen([sys.executable,str(Path(__file__).with_name(script)),*args],cwd=m.ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                m.status(OUT,'running',job=label,child_pid=process.pid)
                code=process.wait()
                if code:raise RuntimeError(f'{label} exitcode{code}; no automatic restart')
            assert json.loads((m.ROOT/'work'/folder/'RESULTS.json').read_text('utf8'))['complete']
        m.save(OUT/'RESULTS.json',dict(complete=True,training_and_sn7_second_replays_complete=True,production_qualified=False));m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
