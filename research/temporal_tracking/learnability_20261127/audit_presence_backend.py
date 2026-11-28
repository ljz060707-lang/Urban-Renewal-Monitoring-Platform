"""Replay all896 internal validation windows through the standalone backend."""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage
import torch
import torchvision

from urban_monitor.change.models.presence_adapter import NativePresenceAdapter
import train_native_presence_encoder_v2 as run

OUT=run.m.ROOT/'docs/validation/stable_tiny_20261129/BACKEND_REPLAY.json'


@torch.no_grad()
def main():
    _,_,val=run.setup();config_path=run.m.ROOT/'configs/temporal/sn7_presence_detail_20261129.json'
    config=json.loads(config_path.read_text(encoding='utf-8'))
    assert config['status']=='research_candidate' and not config['production_default'] and not config['event_output']
    model=NativePresenceAdapter(checkpoint=config['checkpoint'],checkpoint_sha256=config['checkpoint_sha256'],architecture=config['architecture'],device='cuda')
    expected=json.loads((run.m.ROOT/'work/temporal_presence_detail_matched_20261129_v1/RESULTS.json').read_text(encoding='utf-8'))['detail']['final']
    counts={k:np.zeros(4,np.int64) for k in ('presence1','presence2','stable','new','dem')};tiny=np.zeros(4,np.int64)
    for batch in torch.utils.data.DataLoader(val,batch_size=2,num_workers=0):
        d=run.m.b.to_device(batch);preds={}
        for image,key in [('a','presence1'),('b','presence2')]:
            rgb=(batch[image]*255).round().byte();assert torch.equal(rgb.float()/255,batch[image])
            valid=(batch[key]==0)|(batch[key]==1)
            out=model.predict(rgb,valid)
            assert torch.isnan(out['probability'][~out['valid']]).all()
            preds[key]=out['logits']>=0
        a,b=preds['presence1'],preds['presence2'];preds.update(stable=a&b,new=~a&b,dem=a&~b)
        # Composed events below are audit-only, not an adapter capability.
        for k,p in preds.items():
            v=((d[k]==0)|(d[k]==1)) if k.startswith('presence') else d['sv' if k=='stable' else 'dv']>0
            g=d[k]==1
            counts[k]+=np.array([int((p&g&v).sum()),int((p&~g&v).sum()),int((~p&g&v).sum()),int((~p&~g&v).sum())])
        pp=preds['dem'].cpu().numpy();gg=((d['dem']==1)&(d['dv']>0)).cpu().numpy()
        for p,g in zip(pp,gg):
            labels,n=ndimage.label(g,np.ones((3,3)));sizes=np.bincount(labels.ravel());hits=np.bincount(labels[p],minlength=n+1)
            for k in range(1,n+1):
                if sizes[k]<=16:tiny+=[hits[k],sizes[k],1,int(hits[k]>0)]
    metrics={k:run.m.b.old.scores(v) for k,v in counts.items()}
    assert metrics==expected['metrics']
    tiny_result=dict(zip(('tp','pixels','fragments','hit_fragments'),map(int,tiny)));assert tiny_result==expected['tiny_dem']
    run.m.save(OUT,dict(complete=True,validation_windows=len(val),all_confusion_counts_exact=True,
        metrics=metrics,tiny_dem_audit=tiny_result,backend_source_sha256=run.m.b.digest(run.m.ROOT/'src/urban_monitor/change/models/presence_adapter.py'),
        config_sha256=run.m.b.digest(config_path),checkpoint_sha256=config['checkpoint_sha256'],torch_version=torch.__version__,torchvision_version=torchvision.__version__,
        research_training_imports_required_by_backend=False,automatic_weight_download=False,invalid_pixels_preserved_unknown=True,
        scope='Standalone per-date presence backend. Stable/new/dem composition here is audit-only; no event or physical identity outputs.'))
    print('Standalone backend: all896 validation counts and tiny-fragment audit exact')


if __name__=='__main__':main()
