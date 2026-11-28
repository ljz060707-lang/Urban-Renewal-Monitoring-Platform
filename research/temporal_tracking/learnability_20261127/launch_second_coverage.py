"""Run both prespecified coverage arms sequentially on one GPU; no auto-retry."""
import json
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
import train_second_coverage as run

m=run.m
OUT=m.ROOT/'work/temporal_second_coverage_comparison_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        for arm in ['subset','expanded']:
            smoke=m.ROOT/f'work/temporal_second_coverage_{arm}_smoke_20261128_v1/RESULTS.json'
            assert json.loads(smoke.read_text('utf8'))['passed']
        m.save(OUT/'PROTOCOL.json',dict(arms=['subset','expanded'],steps_per_arm=1500,start=2000,end=3500,
            gpu_workers=1,source='same frozen2000 checkpoint plus optimizer/RNG',
            comparison='Original256 crops versus2668 crops covering all TRAIN source pairs; original256 receipts retained.',
            limitation='Fixed256 crops cover all source pairs, not every source pixel. Expansion changes source diversity and crop/event distribution together.',
            no_automatic_retry=True,production_qualified=False))
        shutil.copy2(__file__,OUT/'source.py')
        for arm in ['subset','expanded']:
            with (OUT/f'{arm}.stdout.log').open('w',encoding='utf8') as stdout,(OUT/f'{arm}.stderr.log').open('w',encoding='utf8') as stderr:
                process=subprocess.Popen([sys.executable,str(Path(run.__file__)),'--arm',arm],cwd=m.ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                m.status(OUT,'running_arm',arm=arm,child_pid=process.pid)
                code=process.wait()
                if code:raise RuntimeError(f'{arm} exited with code{code}; inspect preserved logs, no restart performed')
            result=json.loads((m.ROOT/f'work/temporal_second_coverage_{arm}_20261128_v1/RESULTS.json').read_text('utf8'))
            assert result['complete'] and result['final']['step']==3500
        m.save(OUT/'RESULTS.json',dict(complete=True,arms=['subset','expanded'],production_qualified=False,checkpoint_replay_audit_pending=True))
        m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
