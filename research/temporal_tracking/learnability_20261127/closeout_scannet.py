"""Repair interrupted validation and audit the integrated inference backend.

Run only after the fixed training endpoint completes. No training or selection.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import continue_scannet_consistency as continuation

run = continuation.run
OUT = continuation.OUT
sys.path.insert(0, str(run.ROOT / 'src'))
from urban_monitor.change.models.scannet_adapter import SCanNetSecondAdapter, sha256


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_endpoints():
    results = {a: read(OUT/a/'RESULTS.json') for a in ('control', 'consistent')}
    protocols = {a: read(OUT/a/'PROTOCOL.json') for a in results}
    for arm, result in results.items():
        assert result['complete'] and result['step'] == 10000 and result['full_validation_replay_exact']
        assert sha256(OUT/arm/'last.pth') == result['checkpoint_sha256']
        p = protocols[arm]
        assert p['coefficient'] == (0 if arm == 'control' else 1)
        assert p['trainer_sha256'] == sha256(Path(continuation.__file__))
        assert p['base_trainer_sha256'] == sha256(Path(run.__file__))
        for key in ('arm', 'coefficient', 'source_sha256', 'parent_protocol_sha256'):
            p.pop(key)
    assert protocols['control'] == protocols['consistent']
    return results


def recover_validation():
    check_endpoints()
    _, val = run.setup()
    folder = OUT/'consistent'
    receipt = read(folder/'RECOVERY_CHECK.json')
    checkpoint = folder/'step_9000.pth'
    assert sha256(checkpoint) == receipt['step9000_sha256']
    model, opt = run.model_optimizer()
    assert run.restore(checkpoint, model, opt) == 9000
    metrics = run.evaluate(model, val)
    target = folder/'validation_9000.json'
    if target.exists():
        assert read(target) == metrics
    else:
        run.write(target, metrics)
    run.write(folder/'RECOVERED_VALIDATION.json', dict(
        complete=True, step=9000, checkpoint_sha256=receipt['step9000_sha256'],
        full_validation=True, metrics=metrics, original_failure_preserved=True))


def integrated_validation():
    results = check_endpoints()
    _, val = run.setup()
    review = run.REVIEW
    reports = {}
    for arm in ('control', 'consistent'):
        adapter = SCanNetSecondAdapter(
            source_root=review/'sources/SCanNet', source_receipt=review/'SOURCE_RECEIPT.json',
            dependency_path=review/'dependencies', checkpoint=OUT/arm/'last.pth',
            checkpoint_sha256=results[arm]['checkpoint_sha256'], device='cuda')
        counts = {k: np.zeros(4, dtype=np.int64) for k in ('new', 'dem', 'cd')}
        items = [(r,y,x) for r in val for y in (0,256) for x in (0,256)]
        for i in range(0,len(items),2):
            raw=[]
            for row,y,x in items[i:i+2]:
                with np.load(row['cache']) as z:
                    raw.append({k:z[k][y:y+256,x:x+256].copy() for k in ('a','b','valid','dv','new','dem','cd')})
            images = [torch.from_numpy(np.stack([r[k].transpose(2,0,1) for r in raw])) for k in ('a','b')]
            valid = torch.from_numpy(np.stack([r['valid']>0 for r in raw]))
            pred = adapter.predict_tiles(*images,valid)
            for k,name in [('new','new_building'),('dem','demolition'),('cd','binary_change')]:
                p = pred[name].cpu().numpy()
                v = np.stack([r['valid' if k=='cd' else 'dv']>0 for r in raw])
                t = np.stack([r[k]>0 for r in raw])
                counts[k] += [np.sum(p&t&v),np.sum(p&~t&v),np.sum(~p&t&v),np.sum(~p&~t&v)]
            if i%100==0:
                run.write(OUT/'INTEGRATION_STATUS.json',dict(arm=arm,windows=i+2,total=len(items),time=time.time()))
        for k,c in counts.items():
            assert c.tolist() == [results[arm]['metrics'][k][n] for n in ('tp','fp','fn','tn')], (arm,k,c)
        reports[arm] = dict(checkpoint_sha256=results[arm]['checkpoint_sha256'],
                            full1200_windows_counts_exact=True, counts={k:v.tolist() for k,v in counts.items()})
        del adapter
        torch.cuda.empty_cache()
    run.write(OUT/'INTEGRATION_AUDIT.json',dict(complete=True,arms=reports,
        adapter_sha256=sha256(run.ROOT/'src/urban_monitor/change/models/scannet_adapter.py'),
        ground_truth_passed_to_predictor=False,independent_test=False))


def finalize():
    results=check_endpoints()
    assert read(OUT/'consistent/RECOVERED_VALIDATION.json')['complete']
    assert read(OUT/'INTEGRATION_AUDIT.json')['complete']
    run.write(OUT/'RESULTS.json',dict(complete=True,matched_cumulative_contrast=True,
        arms=results,production_weights_replaced=False,recovery_completed=True,integration_verified=True))
    run.write(OUT/'STATUS.json',dict(stage='complete',time=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['recover9000','integration','finalize'])
    args=p.parse_args()
    {'recover9000':recover_validation,'integration':integrated_validation,'finalize':finalize}[args.action]()
