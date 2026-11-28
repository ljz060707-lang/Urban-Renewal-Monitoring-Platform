"""Sequential checkpoint replay and full BANDON endpoint evaluation; one GPU."""
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
import train_bandon_joint as run

m=run.m
OUT=m.ROOT/'work/temporal_bandon_validation_20261128_v1'


def main():
    assert json.loads((m.ROOT/'work/temporal_bandon_joint_20261128_v1/RESULTS.json').read_text('utf8'))['complete']
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    jobs=[('checkpoint_replay','audit_bandon_joint.py','temporal_bandon_joint_audit_20261128_v1'),
          ('bandon_endpoint','evaluate_bandon_roof_final.py','temporal_bandon_roof_final_20261128_v1')]
    try:
        shutil.copy2(__file__,OUT/'source.py')
        for label,script,folder in jobs:
            with (OUT/f'{label}.stdout.log').open('w',encoding='utf8') as stdout,(OUT/f'{label}.stderr.log').open('w',encoding='utf8') as stderr:
                process=subprocess.Popen([sys.executable,str(Path(__file__).with_name(script))],cwd=m.ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                m.status(OUT,'running',job=label,child_pid=process.pid)
                code=process.wait()
                if code:raise RuntimeError(f'{label} failed with exitcode{code}; no automatic restart')
            assert json.loads((m.ROOT/'work'/folder/'RESULTS.json').read_text('utf8'))['complete']
        m.save(OUT/'RESULTS.json',dict(complete=True,checkpoint_replay_complete=True,full_corrected_bandon_endpoint_complete=True,production_qualified=False))
        m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
