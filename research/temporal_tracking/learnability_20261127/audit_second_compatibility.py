"""Check real SECOND cached supervision against SN7 and partial-state losses."""
import json
import shutil
import torch
import numpy as np
import train_event_zoom as z
import second_partial_state as partial

e,t,m=z.e,z.t,z.m
OUT=m.ROOT/'work/temporal_second_compatibility_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(2)
    m.save(OUT/'LOSS_CHECK.json',partial.check())
    receipts=json.loads((m.ROOT/'work/temporal_second_diversity_20261128_v1/second/TRAIN_WINDOWS.json').read_text('utf8'))
    manifest={r['id']:r for r in json.loads((m.b.OLD/'manifest.json').read_text('utf8')) if r['dataset']=='second'}
    totals=dict(windows=0,new_valid_pixels=0,dem_valid_pixels=0,native_presence_known=0,stable_valid=0,joint_valid=0)
    first=None
    for receipt in receipts:
        row=manifest[receipt['id']];assert row['split']=='train'
        assert m.b.digest(row['cache'])==receipt['cache_sha256']
        with np.load(row['cache']) as arrays:
            y,x=receipt['y'],receipt['x'];sample={k:arrays[k][y:y+256,x:x+256].copy() for k in arrays.files}
        d=torch.utils.data.default_collate([m.e.recovery.slim_tensors(sample,row)])
        _,valid=t.r.j.targets(d);mask=(d['valid']>0)&(d['dv']>0)
        totals['windows']+=1;totals['joint_valid']+=int(valid.sum())
        for task in ['new','dem']:totals[task+'_valid_pixels']+=int(((d[task]==1)&mask).sum())
        totals['native_presence_known']+=sum(int(((d[k]==0)|(d[k]==1)).sum()) for k in ['presence1','presence2'])
        totals['stable_valid']+=int((d['sv']>0).sum())
        if first is None and bool(((d['new']==1)&mask).any()):first=d
    assert totals['windows']==256 and totals['joint_valid']==totals['native_presence_known']==totals['stable_valid']==0
    logits=torch.zeros(1,4,256,256,requires_grad=True)
    out=t.r.j.outputs(logits);out.update(presence1=torch.zeros(1,256,256,requires_grad=True),presence2=torch.zeros(1,256,256,requires_grad=True),paired=False)
    old=e.p.objective(out,first,torch.tensor([1.,20.,20.,5.816449642]))
    old_grad=torch.autograd.grad(old,logits,retain_graph=True)[0]
    new=partial.objective(out,first);new_grad=torch.autograd.grad(new,logits)[0]
    assert float(old)==0 and not old_grad.any() and float(new)>0 and new_grad.abs().sum()>0
    proof=dict(complete=True,totals=totals,real_crop_id=first['id'][0],sn7_objective_loss=float(old),sn7_state_gradient_l1=float(old_grad.abs().sum()),
        partial_objective_loss=float(new),partial_state_gradient_l1=float(new_grad.abs().sum()),
        gt_changed=False,model_updates=0,production_qualified=False,
        interpretation='Zero losses use neutral synthetic logits with real cached masks, proving missing supervision in the SN7-only objective, not measuring model accuracy. Recent SN7 experiments did not claim to train SECOND. Partial non-event label marginalizes states0 and3; no invented stable occupancy.')
    m.save(OUT/'RESULTS.json',proof);shutil.copy2(__file__,OUT/'source.py');shutil.copy2(partial.__file__,OUT/'second_partial_state.py');print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
