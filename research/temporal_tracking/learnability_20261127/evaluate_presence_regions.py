"""Separate native known-label evaluation from historical direction-interior metrics."""
from pathlib import Path
import collections,importlib.util,json,shutil,traceback
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('features',Path(__file__).with_name('train_presence_features.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
m=t.m
WORK=m.ROOT/'work/temporal_presence_regions_20261128_v1'
RUNS={'control':'temporal_presence_features_20261128_v1','native_mask':'temporal_presence_native_mask_20261128_v1'}

@torch.no_grad()
def evaluate(model,loader,label):
    model.eval();counts=collections.defaultdict(lambda:np.zeros(4,np.int64))
    for i,batch in enumerate(loader):
        d=m.b.to_device(batch)
        with torch.autocast('cuda'):out=model(d['a'],d['b'])
        direction=d['valid']>0
        for task in ('presence1','presence2','stable'):
            known=((d[task]==0)|(d[task]==1)) if task!='stable' else d['sv']>0
            pred=out[task].float().sigmoid()>=.5;target=d[task]==1
            for region,mask in [('native',known),('direction_included',known&direction),('direction_excluded',known&~direction)]:
                c=np.array([int((pred&target&mask).sum()),int((pred&~target&mask).sum()),
                    int((~pred&target&mask).sum()),int((~pred&~target&mask).sum())])
                counts[task+'/'+region]+=c
        if (i+1)%64==0:m.status(WORK,'evaluating_regions',model=label,batches=i+1,total_batches=len(loader))
    for task in ('presence1','presence2','stable'):
        assert np.array_equal(counts[task+'/native'],counts[task+'/direction_included']+counts[task+'/direction_excluded'])
    return {k:m.b.old.scores(v) for k,v in counts.items()}

def main():
    # Require terminal complete runs before reading checkpoints, never race the trainer.
    for name in RUNS.values():
        assert json.loads((m.ROOT/'work'/name/'STATUS.json').read_text('utf8'))['stage']=='complete'
    WORK.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        assert m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        vals=m.b.old.expand_validation([v for v in rows if v['dataset']=='sn7' and v['split']=='validation'])
        loader=torch.utils.data.DataLoader(m.b.Pairs(vals),batch_size=2,num_workers=0)
        results={};receipts={}
        for label in ('parent',*RUNS):
            if label=='parent':model=m.load_parent();receipts[label]=m.a.PARENT_SHA
            else:
                path=m.ROOT/'work'/RUNS[label]/'trainable_fpn/last.pth'
                receipts[label]=m.b.digest(path)
                state=torch.load(path,map_location='cpu',weights_only=False)
                assert state['updates']==1000 and state['arm']=='trainable_fpn'
                model=t.PresenceFeatures(m.load_parent(),'trainable_fpn').cuda()
                model.head.load_state_dict(state['head']);model.private_single.load_state_dict(state['single'])
                model.private_presence.load_state_dict(state['presence']);del state
            result=evaluate(model,loader,label)
            source=m.ROOT/'work'/('temporal_presence_features_20261128_v1' if label=='parent' else RUNS[label])
            prior=json.loads((source/('PARENT.json' if label=='parent' else 'trainable_fpn/RESULTS.json')).read_text('utf8'))
            old=prior['metrics'] if label=='parent' else prior['final']['validation']['metrics']
            for task in ('presence1','presence2'):
                assert result[task+'/direction_included']==old['sn7/'+task]
            assert result['stable/native']==old['sn7/stable']
            results[label]=result;m.save(WORK/(label+'.json'),result)
            del model;m.e.recovery.release()
        shutil.copy2(__file__,WORK/'source.py')
        m.save(WORK/'RESULTS.json',dict(complete=True,metrics=results,checkpoint_sha256=receipts,
            original_metrics_exact_replay=True,source_sha256=m.b.digest(Path(__file__)),
            threshold=.5,validation_windows=len(vals),test_images_read=0,evaluation_images_read=0,
            note='Diagnostic strata, not changed historical acceptance metrics. Direction-excluded includes boundary and identity ambiguity; do not call all excluded pixels pure boundaries.'))
        m.status(WORK,'complete',production_qualified=False)
    except Exception:
        m.save(WORK/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(WORK,'failed');raise

if __name__=='__main__':main()
