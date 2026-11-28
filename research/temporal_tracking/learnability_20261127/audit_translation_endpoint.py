"""Synchronous integer crop shifts with identical central TRAIN target pixels."""
import argparse
import collections
import json
import shutil
import traceback
import numpy as np
import torch
from torch.nn import functional as F
import train_duration_control as run

m=run.m
OUT=None
SOURCE=None
ARM=None
OFFSETS=[(0,0),(0,1),(1,0),(1,1),(-1,0),(0,-1),(4,4),(-4,-4)]


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m);shutil.copy2(__file__,OUT/'source.py')
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        records=json.loads(run.t.PREP.read_text('utf8'))
        selection=json.loads((m.ROOT/'work/temporal_train_context_phase_20261128_v1/RESULTS.json').read_text('utf8'))['rows']
        source=m.b.digest(SOURCE)
        audit=json.loads((m.ROOT/'work/temporal_translation_core_audit_20261128_v1/RESULTS.json').read_text('utf8'))
        assert audit['both_endpoint_replays_exact']
        assert audit['checkpoint_sha256'][ARM]['4000']==source
        m.save(OUT/'PROTOCOL.json',dict(checkpoint_sha256=source,offsets=OFFSETS,central_pixels='original16:240,16:240, identical images and GT for all offsets',
            selection='Same32 TRAIN demolition-enriched crops as context audit; no validation or test',
            transformation='Both dates shifted together by integer crop origin; reflection padding4 at outer boundary; predictions inverse-indexed. No rescaling or inter-date misregistration.',
            caveat='Boundary contents change under shifts; diagnosis does not isolate pure downsampling phase.',optimizer_updates=0))
        model,opt,scaler=run.restore();del opt,scaler
        ck=torch.load(SOURCE,map_location='cpu',weights_only=False);assert ck['updates']==4000
        for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
        del ck;model.eval();before=m.tensor_digest(model)
        totals=collections.defaultdict(lambda:np.zeros(4,np.int64));changes=collections.defaultdict(lambda:np.zeros(4,np.float64));windows=[]
        for i,selection_row in enumerate(selection):
            r=records[selection_row['index']];row,receipt=r['row'],r['receipt'];assert row['split']=='train'
            digest=m.b.digest(row['cache']);assert digest==receipt['cache_sha256']
            arrays=m.b.load_arrays(row);y,x=receipt['y'],receipt['x']
            arrays={k:v[y:y+256,x:x+256] for k,v in arrays.items()}
            d=m.b.to_device(torch.utils.data.default_collate([m.e.recovery.slim_tensors(arrays,row)]))
            padded={k:F.pad(d[k],(4,4,4,4),mode='reflect') for k in ['a','b']}
            reference={};window={}
            for dy,dx in OFFSETS:
                label=f'{dy},{dx}';inputs={k:v[...,4+dy:260+dy,4+dx:260+dx] for k,v in padded.items()}
                for key in inputs:assert torch.equal(inputs[key][...,16-dy:240-dy,16-dx:240-dx],d[key][...,16:240,16:240])
                with torch.autocast('cuda'):out=model(inputs['a'],inputs['b'])
                window[label]={}
                for task,mask in [('new','dv'),('dem','dv'),('stable','sv')]:
                    prob=out[task].float().sigmoid()[...,16-dy:240-dy,16-dx:240-dx]
                    target=d[task][...,16:240,16:240]>0;valid=d[mask][...,16:240,16:240]>0;pred=prob>=.5
                    c=np.array([int((pred&target&valid).sum()),int((pred&~target&valid).sum()),int((~pred&target&valid).sum()),int((~pred&~target&valid).sum())])
                    totals[label+'/'+task]+=c;window[label][task]=m.b.old.scores(c)
                    if label=='0,0':reference[task]=prob
                    diff=(prob-reference[task]).abs();flips=(pred!=(reference[task]>=.5))
                    for region,v in [('all',valid),('positive',valid&target)]:
                        changes[label+'/'+task+'/'+region]+=np.array([int(v.sum()),float(diff[v].sum()),int((flips&v).sum()),float(diff[v].max()) if v.any() else 0])
            assert m.b.digest(row['cache'])==digest
            windows.append(dict(index=selection_row['index'],aoi=receipt['aoi'],metrics=window))
            m.status(OUT,'translation_diagnostic',completed=i+1,total=len(selection))
        assert m.tensor_digest(model)==before and m.b.digest(SOURCE)==source
        for task in ['new','dem','stable']:
            assert len({int(v[0]+v[2]) for k,v in totals.items() if k.endswith('/'+task)})==1
        summary={k:dict(pixels=int(v[0]),mean_abs_probability_change=float(v[1]/max(v[0],1)),prediction_flip_pixels=int(v[2]),prediction_flip_rate=float(v[2]/max(v[0],1))) for k,v in changes.items()}
        m.save(OUT/'RESULTS.json',dict(complete=True,metrics={k:m.b.old.scores(v) for k,v in totals.items()},changes=summary,windows=windows,model_unchanged=True,same_central_image_pixels=True,production_qualified=False))
        m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['core_control','translated_core'],required=True);args=parser.parse_args()
    ARM=args.arm
    OUT=m.ROOT/('work/temporal_translation_endpoint_'+ARM+'_20261128_v1')
    SOURCE=m.ROOT/'work/temporal_translation_core_20261128_v1'/ARM/'last.pth'
    main()
