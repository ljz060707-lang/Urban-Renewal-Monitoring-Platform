"""Cross-AOI and persistent-chain audit of the completed presence experiment."""
import collections
import json
import re
import numpy as np
import torch
import train_native_presence_encoder_v2 as run

OUT=run.m.ROOT/'work/temporal_native_presence_encoder_audit_20261129_v2'


@torch.no_grad()
def main():
    result=json.loads((run.OUT/'RESULTS.json').read_text(encoding='utf-8'));assert result['complete']
    OUT.mkdir(exist_ok=False);records,train,val=run.setup();reports={}
    for arm in ('baseline','decoder_only','full_encoder'):
        model,parent=run.build(arm=='full_encoder');del parent
        if arm=='baseline':
            expected=result['decoder_only']['initial']['metrics']
        else:
            path=run.OUT/arm/'last.pth'
            assert run.m.b.digest(path)==result[arm]['checkpoint_sha256']
            ck=torch.load(path,map_location='cpu',weights_only=False);model.load_state_dict(ck['model']);del ck
            expected=result[arm]['final']['metrics']
        train_metrics=run.evaluate(model,train)
        sequences=collections.defaultdict(list);counts=collections.defaultdict(lambda:np.zeros(4,np.int64))
        for batch in torch.utils.data.DataLoader(val,batch_size=2,num_workers=0):
            d=run.m.b.to_device(batch)
            with torch.autocast('cuda'):a=model(d['a'])>=0;b=model(d['b'])>=0
            preds=dict(presence1=a,presence2=b,stable=a&b,new=~a&b,dem=a&~b)
            for j,ident in enumerate(batch['id']):
                match=re.fullmatch(r'(.+)_(\d{4}_\d{2})_(\d{4}_\d{2})_(\d+)_(\d+)',ident);assert match
                aoi,t1,t2,y,x=match.groups()
                sequences[(aoi,y,x,int(batch['quadrant'][j]))].append((t1,t2,a[j].cpu().numpy(),b[j].cpu().numpy(),((d['stable'][j]>0)&(d['sv'][j]>0)).cpu().numpy()))
                for task,p in preds.items():
                    v=((d[task][j]==0)|(d[task][j]==1)) if task.startswith('presence') else d['sv' if task=='stable' else 'dv'][j]>0
                    g=d[task][j]==1;p=p[j]
                    c=np.array([int((p&g&v).sum()),int((p&~g&v).sum()),int((~p&g&v).sum()),int((~p&~g&v).sum())])
                    counts[aoi+'/'+task]+=c;counts['all/'+task]+=c
        for task in preds:assert counts['all/'+task].tolist()==[expected[task][k] for k in ('tp','fp','fn','tn')]
        flips,missing,groups=run.m.b.old.temporal_stability_counts(sequences)
        reports[arm]=dict(train=train_metrics,validation={k:run.m.b.old.scores(v) for k,v in counts.items()},
            persistent_chain_groups=groups,flicker_rate=int(flips[1])/max(1,int(flips.sum())),
            persistent_missing_rate=int(missing[1])/max(1,int(missing.sum())),
            flicker_counts=flips.tolist(),missing_counts=missing.tolist())
        run.m.save(OUT/(arm+'.json'),reports[arm]);del model;torch.cuda.empty_cache()
    run.m.save(OUT/'RESULTS.json',dict(complete=True,arms=reports,full_validation_replayed=True,
        scope='Existing SN7 development AOIs and GT persistent pixels. Monthly order, not exact acquisition dates. No identity model or physical demolition qualification.'))


if __name__=='__main__':main()
