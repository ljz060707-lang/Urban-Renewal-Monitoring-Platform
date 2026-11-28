"""Sequential matched training and complete validation; never automatic restart."""
import json
import subprocess
import sys
import traceback
from pathlib import Path
import torch
import train_triplet_marginal_v2 as run

m=run.m
OUT=m.ROOT/'work/temporal_triplet_pipeline_20261128_v2'


def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        smoke=m.ROOT/'work/temporal_triplet_marginal_smoke_20261128_v2'
        reports={arm:json.loads((smoke/arm/'RESULTS.json').read_text('utf8')) for arm in ['control','consistency']}
        assert all(v['passed'] for v in reports.values())
        for key in ['sn7_loss','second_loss','bandon_loss','triplet_supervised','consistency','shared_valid_pixels']:
            assert reports['control']['updates'][0][key]==reports['consistency']['updates'][0][key]
        states=[torch.load(smoke/arm/'updated_state.pth',map_location='cpu',weights_only=True) for arm in ['control','consistency']]
        difference=max(float((states[0][k]-states[1][k]).abs().max()) for k in states[0]);assert difference>0
        m.save(OUT/'SMOKE_COMPARISON.json',dict(passed=True,identical_input_loss_components=True,intervention_update_max_difference=difference));del states
        jobs=[('train_control','train_triplet_marginal_v2.py',['--arm','control'],'temporal_triplet_marginal_20261128_v2/control'),('train_consistency','train_triplet_marginal_v2.py',['--arm','consistency'],'temporal_triplet_marginal_20261128_v2/consistency'),('checkpoint_replay','audit_triplet_training_v2.py',[],'temporal_triplet_marginal_audit_20261128_v2'),('roof_control','evaluate_triplet_roof_v2.py',['--arm','control'],'temporal_triplet_roof_control_20261128_v2'),('roof_consistency','evaluate_triplet_roof_v2.py',['--arm','consistency'],'temporal_triplet_roof_consistency_20261128_v2')]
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
