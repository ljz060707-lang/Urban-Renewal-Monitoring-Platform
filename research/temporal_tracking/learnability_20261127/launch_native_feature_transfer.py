"""Serial matched feature-transfer training and independent endpoint replay."""
import json,subprocess,sys,traceback
from pathlib import Path
import train_native_feature_transfer as train
m=train.m
OUT=m.ROOT/'work/temporal_native_feature_transfer_pipeline_20261128_v1'

def main():
    OUT.mkdir(exist_ok=False);train.run.prior.base.safe_json.install(m)
    try:
        assert json.loads((m.ROOT/'work/temporal_native_feature_transfer_smoke_20261128_v1/RESULTS.json').read_text('utf8'))['passed']
        jobs=[('control','train_native_feature_transfer.py',['--arm','control'],'temporal_native_feature_transfer_20261128_v1/control'),('native','train_native_feature_transfer.py',['--arm','native'],'temporal_native_feature_transfer_20261128_v1/native'),('replay','audit_native_feature_transfer.py',[],'temporal_native_feature_transfer_audit_20261128_v1')]
        for name,script,args,folder in jobs:
            with (OUT/(name+'.stdout.log')).open('w',encoding='utf8') as stdout,(OUT/(name+'.stderr.log')).open('w',encoding='utf8') as stderr:
                child=subprocess.Popen([sys.executable,str(Path(__file__).with_name(script)),*args],cwd=m.ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                m.status(OUT,'running',job=name,child_pid=child.pid)
                code=child.wait()
                if code:raise RuntimeError(f'{name} exitcode{code}; no automatic restart')
            assert json.loads((m.ROOT/'work'/folder/'RESULTS.json').read_text('utf8'))['complete']
        m.save(OUT/'RESULTS.json',dict(complete=True,training_and_replays_complete=True,production_qualified=False));m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise

if __name__=='__main__':main()
