"""CPU-only TRAIN probes for time reversal and identical-image false alarms."""
from pathlib import Path
import importlib.util, json, gc
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('learnability',Path(__file__).with_name('run.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
OUT=m.ROOT/'work/temporal_direction_invariants_20261128_v1'
CANDIDATE=m.ROOT/'work/temporal_second_diversity_20261128_v1/second/decoder/last.pth'


def cpu_parent():
    model=m.b.old.StateModel('factorized',pretrained=False)
    payload=torch.load(m.a.PARENT,map_location='cpu',weights_only=False)
    model.load_state_dict({k[8:]:v for k,v in payload['model'].items() if k.startswith('student.')},strict=True)
    model.eval()
    for p in model.parameters():p.requires_grad=False
    return model


def main():
    OUT.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
    lookup={(r['dataset'],r['id']):r for r in rows if r['split']=='train'}
    samples=[];receipts=[]
    for source in ('second','sn7'):
        records=json.loads((m.ROOT/'work/temporal_learnability_20261127_v1'/source/'TRAIN_WINDOWS.json').read_text('utf8'))
        # Predeclared deterministic probes, independent of validation errors.
        for index in (0,8,16,24):
            record=records[index];row=lookup[(source,record['id'])]
            sample,receipt=m.fixed_crop(row,record['target'])
            samples.append(torch.utils.data.default_collate([sample]));receipts.append(receipt)
    m.save(OUT/'PROTOCOL.json',dict(device='cpu',precision='float32',train_windows=8,
        parent_sha256=m.a.PARENT_SHA,candidate_sha256=m.b.digest(CANDIDATE),
        scope='four deterministic preselected TRAIN crops per source, not population accuracy',
        test_images_read=0,evaluation_images_read=0,validation_images_read=0))
    m.save(OUT/'WINDOWS.json',receipts)
    for name in ('parent','second_decoder'):
        model=cpu_parent()
        if name=='second_decoder':
            model=m.DirectionModel(model,'decoder')
            payload=torch.load(CANDIDATE,map_location='cpu',weights_only=False)
            model.head.load_state_dict(payload['head']);model.decoder.load_state_dict(payload['decoder']);del payload
        model.eval();results=[]
        with torch.no_grad():
            for i,data in enumerate(samples):
                a,b=data['a'],data['b'];valid=((data['valid']>0)&(data['dv']>0))
                event=((data['new']>0)|(data['dem']>0))&valid
                ab=model(a,b);ba=model(b,a);aa=model(a,a);bb=model(b,b)
                assert all(torch.isfinite(out[k]).all() for out in (ab,ba,aa,bb) for k in ('new','dem'))
                differences=[(ab[k].sigmoid()-ba[rev].sigmoid()).abs() for k,rev in (('new','dem'),('dem','new'))]
                swap_disagree=((ab['new']>=0)!=(ba['dem']>=0))|((ab['dem']>=0)!=(ba['new']>=0))
                def mean_mask(value,mask):return float(value[mask].mean()) if bool(mask.any()) else None
                entry=dict(id=receipts[i]['id'],dataset=receipts[i]['dataset'],valid_pixels=int(valid.sum()),
                    event_pixels=int(event.sum()),swap_probability_mae=sum(mean_mask(v,valid) for v in differences)/2,
                    swap_probability_mae_on_gt_events=sum(mean_mask(v,event) for v in differences)/2 if bool(event.any()) else None,
                    swap_disagreement_pixels=int((swap_disagree&valid).sum()),
                    identical_t1_event_pixels=int((((aa['new']>=0)|(aa['dem']>=0))&valid).sum()),
                    identical_t2_event_pixels=int((((bb['new']>=0)|(bb['dem']>=0))&valid).sum()))
                results.append(entry)
                m.save(OUT/(name+'.json'),dict(complete=False,windows=results))
                print('PROBE',name,i+1,'of',len(samples),flush=True)
                del ab,ba,aa,bb
        m.save(OUT/(name+'.json'),dict(complete=True,windows=results))
        del model;gc.collect()
    m.save(OUT/'STATUS.json',dict(stage='complete',cpu_only=True,production_qualified=False))


if __name__=='__main__':main()
