"""Finite serial continuation: matched study, BN control, independent audit."""
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
import train_presence_detail_matched as study

OUT=study.run.m.ROOT/'work/temporal_presence_detail_finish_20261129_v1'


def main():
    OUT.mkdir(exist_ok=False);deadline=time.time()+7200
    while not (study.OUT/'RESULTS.json').exists():
        assert not list(study.OUT.glob('FAILURE_*.json')),'Matched experiment failed'
        assert time.time()<deadline,'Wait deadline exceeded; no automatic restart'
        time.sleep(2)
    assert json.loads((study.OUT/'RESULTS.json').read_text(encoding='utf-8'))['complete']
    for script in ('train_presence_adaptive_bn.py','audit_presence_detail_matched.py'):
        with (OUT/(script+'.stdout.log')).open('w') as out,(OUT/(script+'.stderr.log')).open('w') as err:
            p=subprocess.Popen([sys.executable,str(Path(__file__).with_name(script))],cwd=study.run.m.ROOT,
                stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW)
            study.run.m.status(OUT,'running',script=script,child_pid=p.pid)
            assert p.wait()==0,script+' failed; no automatic restart'
    study.run.m.save(OUT/'RESULTS.json',dict(complete=True,training_and_independent_audit_complete=True))
    study.run.m.status(OUT,'complete')


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);study.run.m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));raise
