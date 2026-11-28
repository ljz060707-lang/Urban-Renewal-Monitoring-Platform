"""Independent endpoint replay, per-AOI counts, and true persistent chains."""
import collections
import json
import re
import traceback

import numpy as np
import torch
import train_presence_detail_matched as study
import native_presence_detail as detail
import train_presence_adaptive_bn as bn

run=study.run
OUT=run.m.ROOT/'work/temporal_presence_detail_audit_20261129_v1'


@torch.no_grad()
def main():
    results=json.loads((study.OUT/'RESULTS.json').read_text(encoding='utf-8'));assert results['complete']
    results['adaptive_bn']=json.loads((bn.OUT/'RESULTS.json').read_text(encoding='utf-8'));assert results['adaptive_bn']['complete']
    control_protocol=json.loads((study.OUT/'native/PROTOCOL.json').read_text(encoding='utf-8'))
    bn_protocol=json.loads((bn.OUT/'PROTOCOL.json').read_text(encoding='utf-8'))
    assert bn_protocol.pop('same_batch_retry_restores_bn')
    assert bn_protocol.pop('comparator_trainer_sha256')==control_protocol['trainer_sha256']
    assert not bn_protocol['bn_statistics_frozen'];bn_protocol['bn_statistics_frozen']=True
    for p in (control_protocol,bn_protocol):
        for key in ('arm','trainer_sha256'):p.pop(key)
    assert control_protocol==bn_protocol
    original=json.loads((run.OUT/'full_encoder/PROTOCOL.json').read_text(encoding='utf-8'))
    assert run.m.b.digest(run.prior.SOURCE)==original['source_model_sha256']
    OUT.mkdir(exist_ok=False);_,train,val=run.setup();reports={}
    for arm in ('baseline','native','detail','adaptive_bn'):
        model,parent=detail.build() if arm=='detail' else run.build(True);del parent
        expected=results['native']['initial'] if arm=='baseline' else results[arm]['final']
        if arm!='baseline':
            path=(bn.OUT if arm=='adaptive_bn' else study.OUT/arm)/'last.pth'
            assert run.m.b.digest(path)==results[arm]['checkpoint_sha256']
            ck=torch.load(path,map_location='cpu');model.load_state_dict(ck['model']);del ck
        train_metrics=run.evaluate(model,train)
        assert run.evaluate(model,val)==expected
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
        for task in preds:assert counts['all/'+task].tolist()==[expected['metrics'][task][k] for k in ('tp','fp','fn','tn')]
        flips,missing,groups=run.m.b.old.temporal_stability_counts(sequences)
        reports[arm]=dict(train=train_metrics,validation=expected,per_aoi={k:run.m.b.old.scores(v) for k,v in counts.items()},
            persistent_chain_groups=groups,flicker_rate=int(flips[1])/max(1,int(flips.sum())),
            persistent_missing_rate=int(missing[1])/max(1,int(missing.sum())),flicker_counts=flips.tolist(),missing_counts=missing.tolist())
        run.m.save(OUT/(arm+'.json'),reports[arm]);del model;torch.cuda.empty_cache()
    base=reports['baseline'];candidate=reports['detail'];control=reports['native']
    def gates(reference,candidate=candidate):
        return dict(stable_f1=candidate['validation']['metrics']['stable']['f1']>reference['validation']['metrics']['stable']['f1'],
            persistent_missing=candidate['persistent_missing_rate']<reference['persistent_missing_rate'],
            flicker=candidate['flicker_rate']<=reference['flicker_rate'],
            tiny_dem_hits=candidate['validation']['tiny_dem']['tp']>reference['validation']['tiny_dem']['tp'],
            demolition_f1=candidate['validation']['metrics']['dem']['f1']>reference['validation']['metrics']['dem']['f1'],
            demolition_false_positives=candidate['validation']['metrics']['dem']['fp']<=reference['validation']['metrics']['dem']['fp'])
    run.m.save(OUT/'RESULTS.json',dict(complete=True,arms=reports,versus_baseline=gates(base),versus_matched_control=gates(control),
        adaptive_bn_versus_baseline=gates(base,reports['adaptive_bn']),adaptive_bn_versus_matched_control=gates(control,reports['adaptive_bn']),
        adaptive_bn_matched_except_normalization=True,initial_parent_sha256=original['source_model_sha256'],
        full_validation_replayed=True,production_promoted=False,
        scope='Development AOIs only. Presence-composed states are diagnostic, not event-head or physical identity performance. No deployment threshold selection.'))


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);run.m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));raise
