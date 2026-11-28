"""TRAIN-only CPU oracle attribution, never reported as achievable model accuracy."""
from pathlib import Path
import collections, importlib.util, json
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('invariant',Path(__file__).with_name('direction_invariants.py'))
d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
m=d.m
OUT=m.ROOT/'work/temporal_presence_attribution_20261128_v1'
PREP=m.ROOT/'work/temporal_sn7_diversity_preparation_20261128_v1/WINDOWS.json'


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(1)
    records=json.loads(PREP.read_text('utf8'))
    assert all(r['row']['split']=='train' and r['row']['dataset']=='sn7' for r in records)
    m.save(OUT/'PROTOCOL.json',dict(device='cpu',precision='float32',scope='256 fixed SN7 TRAIN windows across32 AOIs',
        parent_sha256=m.b.digest(m.a.PARENT),windows_sha256=m.b.digest(PREP),test_images_read=0,evaluation_images_read=0,
        validation_images_read=0,oracle='GT replacements are attribution controls, not model predictions or independent accuracy'))
    model=d.cpu_parent();counts=collections.defaultdict(lambda:np.zeros(4,np.int64));causes=collections.Counter()
    def add(key,pred,target,valid):
        pred=pred.bool();target=target.bool();valid=valid.bool()
        counts[key]+=np.array([int((pred&target&valid).sum()),int((pred&~target&valid).sum()),int((~pred&target&valid).sum()),int((~pred&~target&valid).sum())])
    with torch.no_grad():
        for i,r in enumerate(records):
            row,receipt=r['row'],r['receipt'];arrays=m.b.load_arrays(row);y,x=receipt['y'],receipt['x']
            arrays={k:v[y:y+256,x:x+256] for k,v in arrays.items()}
            data=torch.utils.data.default_collate([m.e.recovery.slim_tensors(arrays,row)])
            out=model(data['a'],data['b']);p1=out['presence1'].sigmoid();p2=out['presence2'].sigmoid()
            known=(data['presence1']!=255)&(data['presence2']!=255)
            valid=(data['valid']>0)&(data['dv']>0)&known
            g1=(data['presence1']==1).float();g2=(data['presence2']==1).float()
            region=receipt['aoi']
            for name,t1,t2 in [('predicted_presence',p1,p2),('oracle_t1',g1,p2),('oracle_t2',p1,g2),('oracle_both',g1,g2)]:
                for task,prob in [('new',(1-t1)*t2),('dem',t1*(1-t2))]:
                    add(name+'/'+task,prob>=.5,data[task]>0,valid)
                    add('aoi/'+region+'/'+name+'/'+task,prob>=.5,data[task]>0,valid)
            for task in ('new','dem'):
                add('direction_head/'+task,out[task]>=0,data[task]>0,valid)
            for task,bad1,bad2 in [('new',p1>=.5,p2<.5),('dem',p1<.5,p2>=.5)]:
                positive=(data[task]>0)&valid
                causes[task+'/positive_pixels']+=int(positive.sum())
                causes[task+'/only_t1_presence_wrong']+=int((positive&bad1&~bad2).sum())
                causes[task+'/only_t2_presence_wrong']+=int((positive&~bad1&bad2).sum())
                causes[task+'/both_presence_wrong']+=int((positive&bad1&bad2).sum())
                causes[task+'/both_presence_correct_at05']+=int((positive&~bad1&~bad2).sum())
            sv=(data['sv']>0)&known
            add('stable_head',out['stable']>=0,data['stable']>0,sv)
            add('stable_presence_product',p1*p2>=.5,data['stable']>0,sv)
            if (i+1)%16==0:
                print('ATTRIBUTION',i+1,len(records),flush=True)
                m.save(OUT/'STATUS.json',dict(stage='running',processed=i+1,total=len(records)))
    metrics={k:m.b.old.scores(v) for k,v in counts.items()}
    for task in ('new','dem'):
        oracle=metrics['oracle_both/'+task]
        assert oracle['fp']==0 and oracle['fn']==0,'GT construction consistency failed'
    m.save(OUT/'RESULTS.json',dict(complete=True,metrics=metrics,presence_error_causes=dict(causes),
        interpretation='TRAIN-only diagnostic; oracle_both matches labels by construction, not accuracy gain'))
    m.save(OUT/'STATUS.json',dict(stage='complete',processed=len(records),production_qualified=False))


if __name__=='__main__':main()
