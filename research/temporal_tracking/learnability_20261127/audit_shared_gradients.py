"""Fixed TRAIN-only FPN parameter-gradient decomposition; no optimizer updates."""
import collections
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback
import numpy as np
import torch
import train_event_zoom as z

e,t,m=z.e,z.t,z.m
OUT=m.ROOT/'work/temporal_shared_gradients_20261128_v1'
SOURCE=m.ROOT/'work/temporal_native_detail_20261128_v1/control/last.pth'


def main():
    OUT.mkdir(exist_ok=False)
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        m.b.tensors=m.e.recovery.slim_tensors
        records=json.loads(t.PREP.read_text('utf8'));regions=collections.defaultdict(list)
        for r in records:
            assert r['row']['split']=='train';regions[r['receipt']['aoi']].append(r)
        selected=[]
        for region,rows in sorted(regions.items()):
            chosen=sorted(rows,key=lambda r:hashlib.sha256((str(m.SEED)+'shared-gradient'+r['row']['id']).encode()).hexdigest())[:2]
            selected.append(dict(aoi=region,records=chosen))
        assert len(selected)==32
        # Persist selection before loading model or inspecting gradients.
        m.save(OUT/'SELECTION.json',selected)
        source_hash=m.b.digest(SOURCE)
        m.save(OUT/'PROTOCOL.json',dict(selection='Two distinct fixed TRAIN windows per AOI, SHA256(seed + shared-gradient + id) ordering; no label/error-based selection.',
            batches=32,windows=64,paired_views=128,precision='FP32 forward/backward; deterministic FPN interpolation',
            parameters='All private_single FPN parameters only',optimizer_updates=0,checkpoint_sha256=source_hash,
            scope='Diagnostic sample; correlated tasks/windows. Negative cosine alone does not establish harmful training or a remedy.',production_qualified=False))
        model,opt,scaler=z.restore();del opt,scaler
        ck=torch.load(SOURCE,map_location='cpu',weights_only=False);assert ck['updates']==2500
        for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
        model.weights=ck['class_weights'].cuda();del ck
        before=m.tensor_digest(model);params=list(model.private_single.parameters());details=[]
        pairs=[('joint','stable_aux'),('joint','presence'),('stable_aux','presence')]
        for i,selection in enumerate(selected):
            for r in selection['records']:assert m.b.digest(r['row']['cache'])==r['receipt']['cache_sha256']
            samples=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in selection['records']])
            data=m.b.to_device(torch.utils.data.default_collate([samples[0],samples[1]]));paired=t.p.paired_data(data,True)
            model.train();out=model(data['a'],data['b'])
            joint=t.r.j.objective(out,paired,model.weights)
            known=(paired['sv']>0)&((paired['stable']==0)|(paired['stable']==1))
            stable=.5*m.b.old.binary_loss(out['stable'],(paired['stable']==1).float(),known)
            losses=[]
            for key in ['presence1','presence2']:
                mask=(paired[key]==0)|(paired[key]==1)
                losses.append(m.b.old.binary_loss(out[key],(paired[key]==1).float(),mask))
            presence=.5*torch.stack(losses).mean()
            components=dict(joint=joint,stable_aux=stable,presence=presence)
            full=e.p.objective(out,data,model.weights);torch.testing.assert_close(full,sum(components.values()),rtol=1e-6,atol=1e-6)
            grads={k:torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss,params,retain_graph=True)]) for k,loss in components.items()}
            whole=torch.cat([g.reshape(-1) for g in torch.autograd.grad(full,params)])
            combined=sum(grads.values());relative=float((whole-combined).norm()/whole.norm().clamp_min(1e-12));assert relative<1e-4
            norms={k:float(g.norm()) for k,g in grads.items()}
            cos={a+'/'+b:float(torch.dot(grads[a],grads[b])/(grads[a].norm()*grads[b].norm()).clamp_min(1e-30)) for a,b in pairs}
            details.append(dict(aoi=selection['aoi'],ids=[r['row']['id'] for r in selection['records']],loss={k:float(v) for k,v in components.items()},
                gradient_l2=norms,cosine=cos,decomposition_relative_l2_error=relative,
                valid_new_pixels=int(((paired['new']==1)&(paired['dv']>0)).sum()),valid_dem_pixels=int(((paired['dem']==1)&(paired['dv']>0)).sum())))
            m.save(OUT/'BATCHES.json',details);m.status(OUT,'auditing_shared_gradients',batches=i+1,total_batches=32)
            del out,grads,whole,combined,joint,stable,presence,components,full,losses
        assert m.tensor_digest(model)==before and m.b.digest(SOURCE)==source_hash
        summary={}
        for a,b in pairs:
            key=a+'/'+b;values=[r['cosine'][key] for r in details]
            summary[key]=dict(negative_batches=sum(v<0 for v in values),batches=len(values),mean=float(np.mean(values)),median=float(np.median(values)),minimum=min(values),maximum=max(values))
        m.save(OUT/'RESULTS.json',dict(complete=True,summary=summary,median_gradient_l2={k:float(np.median([r['gradient_l2'][k] for r in details])) for k in ['joint','stable_aux','presence']},
            model_unchanged=True,checkpoint_unchanged=True,source_sha256=source_hash,optimizer_updates=0,production_qualified=False,
            limitation='Shared FPN parameter gradients at one checkpoint, fixed32 TRAIN batches, FP32 diagnostic. Does not establish whole-training conflicts, optimizer update interference or benefit of gradient projection.'))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete');print(json.dumps(summary),flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
