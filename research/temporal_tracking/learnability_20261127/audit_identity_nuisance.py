"""TRAIN-only same-image controls; brightness perturbation is synthetic, not an event."""
from pathlib import Path
import collections,importlib.util,json,shutil,traceback
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('features',Path(__file__).with_name('train_presence_features.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
m=t.m
OUT=m.ROOT/'work/temporal_identity_nuisance_20261128_v1'
PREP=m.ROOT/'work/temporal_sn7_diversity_preparation_20261128_v1/WINDOWS.json'
SOURCE=m.ROOT/'work/temporal_native_stable_20261128_v1'

@torch.no_grad()
def main():
    assert json.loads((SOURCE/'STATUS.json').read_text('utf8'))['stage']=='complete'
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        records=json.loads(PREP.read_text('utf8'))
        for r in records:
            assert r['row']['split']=='train' and r['row']['dataset']=='sn7'
            assert m.b.digest(r['row']['cache'])==r['receipt']['cache_sha256']
        ds=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records])
        loader=torch.utils.data.DataLoader(ds,batch_size=2,num_workers=0)
        m.save(OUT/'PROTOCOL.json',dict(train_windows=256,windows_sha256=m.b.digest(PREP),
            conditions={'identity':'T1,T1','brightness08':'T1,0.8*T1','brightness12':'T1,clip(1.2*T1,0,1)'},
            supervision='synthetic zero physical change; stable GT is original known presence1; no cache/GT mutation',
            masks='native known presence1 and historical direction-valid intersection reported separately',
            validation_images_read=0,test_images_read=0,evaluation_images_read=0,optimizer_updates=0,
            note='controlled TRAIN stress test only; not temporal validation or realism certification'))
        results={}
        for label in ('parent','candidate'):
            checkpoint=m.a.PARENT if label=='parent' else SOURCE/'trainable_fpn/last.pth'
            if label=='parent':model=m.load_parent().eval()
            else:
                ck=torch.load(checkpoint,map_location='cpu',weights_only=False);assert ck['updates']==1000
                model=t.PresenceFeatures(m.load_parent(),'trainable_fpn').cuda().eval()
                model.head.load_state_dict(ck['head']);model.private_single.load_state_dict(ck['single']);model.private_presence.load_state_dict(ck['presence']);del ck
            counts=collections.defaultdict(lambda:np.zeros(4,np.int64));window_counts=[]
            for i,batch in enumerate(loader):
                d=m.b.to_device(batch);known=(d['presence1']==0)|(d['presence1']==1)
                for condition,factor in [('identity',1.),('brightness08',.8),('brightness12',1.2)]:
                    second=(d['a']*factor).clamp(0,1)
                    with torch.autocast('cuda'):out=model(d['a'],second)
                    for region,valid in [('known',known),('direction_included',known&(d['valid']>0))]:
                        for task in ('new','dem','stable'):
                            pred=out[task].float().sigmoid()>=.5
                            target=(d['presence1']==1) if task=='stable' else torch.zeros_like(valid)
                            c=np.array([int((pred&target&valid).sum()),int((pred&~target&valid).sum()),
                                int((~pred&target&valid).sum()),int((~pred&~target&valid).sum())])
                            counts[condition+'/'+region+'/'+task]+=c
                        event=(out['new'].float().sigmoid()>=.5)|(out['dem'].float().sigmoid()>=.5)
                        for j,ident in enumerate(batch['id']):
                            window_counts.append(dict(id=ident,condition=condition,region=region,
                                event_pixels=int((event[j]&valid[j]).sum()),valid_pixels=int(valid[j].sum())))
                if (i+1)%32==0:m.status(OUT,'identity_audit',model=label,batches=i+1,total_batches=len(loader))
            results[label]=dict(checkpoint_sha256=m.b.digest(checkpoint),metrics={k:m.b.old.scores(v) for k,v in counts.items()})
            m.save(OUT/(label+'.json'),results[label]);m.save(OUT/(label+'_windows.json'),window_counts)
            del model;m.e.recovery.release()
        m.save(OUT/'RESULTS.json',dict(complete=True,models=results,optimizer_updates=0,gt_changed=False))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete',production_qualified=False)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise

if __name__=='__main__':main()
