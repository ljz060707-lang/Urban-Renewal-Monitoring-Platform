"""Read-only native-presence versus event-head error decomposition.

Fixed original train windows and full internal validation. No thresholds are
chosen, labels changed, or oracle outputs promoted as model performance.
"""
import collections
import json
from pathlib import Path
import traceback

import numpy as np
from scipy import ndimage
import torch
import native_feature_transfer as run

m=run.m
OUT=m.ROOT/'work/temporal_stable_tiny_bottlenecks_20261128_v1'


def read(p):return json.loads(p.read_text(encoding='utf-8'))


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    run.prior.base.safe_json.install(m)
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False
    torch.backends.cuda.matmul.allow_tf32=False;m.b.tensors=m.e.recovery.slim_tensors
    records=read(run.t.PREP)
    rows=read(m.b.OLD/'manifest.json')
    val=[r for r in rows if r['dataset']=='sn7' and r['split']=='validation']
    train_aois={r['receipt']['aoi'] for r in records}
    val_aois={r['id'].rsplit('_',6)[0] for r in val}
    assert not train_aois&val_aois
    loaders={'train':torch.utils.data.DataLoader(run.t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records]),batch_size=2,num_workers=0),
             'validation':torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation(val)),batch_size=2,num_workers=0)}
    model,opt,scaler=run.restore(False);del opt,scaler
    checkpoint=m.ROOT/'work/temporal_native_feature_transfer_20261128_v1/control/last.pth'
    digest=m.b.digest(checkpoint)
    assert digest==read(m.ROOT/'work/temporal_native_feature_transfer_audit_20261128_v1/RESULTS.json')['checkpoint_sha256']['control']
    ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model.head.load_state_dict(ck['head']);model.adapter.load_state_dict(ck['adapter']);del ck
    model.eval();before=m.tensor_digest(model)
    expected=read(m.ROOT/'work/temporal_native_feature_transfer_event_sizes_20261128_v1/RESULTS.json')['arms']['control']
    hashes={r['cache']:m.b.digest(r['cache']) for r in val}
    for r in records:
        path=r['row']['cache']
        if path not in hashes:hashes[path]=m.b.digest(path)
        assert hashes[path]==r['receipt']['cache_sha256']
    m.save(OUT/'PROTOCOL.json',dict(checkpoint_sha256=digest,source_sha256=m.b.digest(Path(__file__)),
        train_aoi_count=len(train_aois),validation_aoi_count=len(val_aois),cache_sha256=hashes,
        threshold=.5,gt_changed=False,scope='1024 fixed TRAIN windows and full896 internal validation windows; valid fragments are not independent buildings'))
    results={}
    for split,loader in loaders.items():
        counts=collections.Counter();task_counts=collections.defaultdict(lambda:np.zeros(4,np.int64))
        for i,batch in enumerate(loader):
            d=m.b.to_device(batch)
            with torch.autocast('cuda'):out=model(d['a'],d['b'])
            p1=(out['presence1'].float().sigmoid()>=.5).cpu().numpy()
            p2=(out['presence2'].float().sigmoid()>=.5).cpu().numpy()
            presence_state=2*p1.astype('uint8')+p2.astype('uint8')
            stable_pred=(out['stable'].float().sigmoid()>=.5).cpu().numpy()
            stable_gt=(d['stable']>0).cpu().numpy();sv=(d['sv']>0).cpu().numpy()
            for j,ident in enumerate(batch['id']):
                aoi=records[2*i+j]['receipt']['aoi'] if split=='train' else ident.rsplit('_',6)[0]
                groups=['all',aoi]
                for state,name in [(0,'neither_present'),(1,'only_after_present'),(2,'only_before_present'),(3,'both_present')]:
                    v=sv[j]&stable_gt[j]&(presence_state[j]==state)
                    for group in groups:
                        counts[f'{group}/stable_gt/{name}/pixels']+=int(v.sum())
                        counts[f'{group}/stable_gt/{name}/head_missed']+=int((v&~stable_pred[j]).sum())
                for group in groups:
                    counts[f'{group}/stable_false_positive']+=int((sv[j]&~stable_gt[j]&stable_pred[j]).sum())
                    counts[f'{group}/stable_true_positive']+=int((sv[j]&stable_gt[j]&stable_pred[j]).sum())
            for task in ('new','dem'):
                p=(out[task].float().sigmoid()>=.5).cpu().numpy()
                gt=(d[task]>0).cpu().numpy();v=(d['dv']>0).cpu().numpy()
                task_counts[task]+=np.array([(p&gt&v).sum(),(p&~gt&v).sum(),(~p&gt&v).sum(),(~p&~gt&v).sum()])
                for j,ident in enumerate(batch['id']):
                    aoi=records[2*i+j]['receipt']['aoi'] if split=='train' else ident.rsplit('_',6)[0]
                    labels,n=ndimage.label(gt[j]&v[j],np.ones((3,3)))
                    sizes=np.bincount(labels.ravel())
                    tiny=(sizes[labels]<=16)&(labels>0)
                    for size,mask in [('tiny',tiny),('larger',(labels>0)&~tiny)]:
                        for state in range(4):
                            area=mask&(presence_state[j]==state)
                            for group in ('all',aoi):
                                key=f'{group}/{task}/{size}/presence_state{state}'
                                counts[key+'/pixels']+=int(area.sum())
                                counts[key+'/head_missed']+=int((area&~p[j]).sum())
            if (i+1)%32==0:m.status(OUT,'audit',split=split,batches=i+1,total_batches=len(loader))
        for task in ('new','dem'):
            assert task_counts[task].tolist()==[expected[split]['counts'][task][k] for k in ('tp','fp','fn','tn')]
        results[split]=dict(partitions=dict(counts),event_counts={k:v.tolist() for k,v in task_counts.items()})
        m.save(OUT/(split+'.json'),results[split])
    assert m.tensor_digest(model)==before and m.b.digest(checkpoint)==digest
    assert all(m.b.digest(p)==h for p,h in hashes.items())
    m.save(OUT/'RESULTS.json',dict(complete=True,results=results,baseline_counts_exact=True,
        model_and_labels_unchanged=True,interpretation='Presence states0=absent/absent,1=absent/present,2=present/absent,3=present/present. Error decomposition is not a physical identity or causal attribution test.'))
    m.status(OUT,'complete')


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True)
        (OUT/'FAILURE.json').write_text(json.dumps({'traceback':traceback.format_exc()}),encoding='utf-8')
        raise
