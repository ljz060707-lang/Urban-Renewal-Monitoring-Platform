"""Fixed TRAIN exposures: component gradients, no optimizer updates or validation."""
import json
import os
import shutil
import traceback
import numpy as np
import torch
import train_bandon_joint as run

base,e,t,m=run.base,run.e,run.t,run.m
OUT=m.ROOT/'work/temporal_bandon_component_gradients_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);base.safe_json.install(m)
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
        torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        m.b.tensors=m.e.recovery.slim_tensors
        records=json.loads(t.PREP.read_text('utf8'))
        bandon=json.loads((m.ROOT/'work/temporal_bandon_fixed_preparation_20261128_v1/WINDOWS.json').read_text('utf8'))
        receipts=json.loads((m.ROOT/'work/temporal_second_full_preparation_20261128_v1/WINDOWS.json').read_text('utf8'))
        byid={r['id']:r for r in json.loads((m.b.OLD/'manifest.json').read_text('utf8')) if r['dataset']=='second'}
        datasets={'sn7':records,'bandon':bandon,'second':[dict(row=byid[r['id']],receipt=r) for r in receipts]}
        exposures=json.loads((m.ROOT/'work/temporal_bandon_joint_20261128_v1/EXPOSURES.json').read_text('utf8'))
        offsets=[int(i*1499/31)*2 for i in range(32)]
        selections=[{k:[datasets[k][n] for n in exposures[k][offset:offset+2]] for k in datasets} for offset in offsets]
        m.save(OUT/'SELECTION.json',selections)
        for batch in selections:
            for rows in batch.values():
                for r in rows:
                    assert r['row']['split']=='train'
                    assert m.b.digest(r['row']['cache'])==r['receipt']['cache_sha256']
        sources={'initial2000':base.SOURCE/'frozen/last.pth','final3500':m.ROOT/'work/temporal_bandon_joint_20261128_v1/last.pth'}
        hashes={k:m.b.digest(p) for k,p in sources.items()}
        m.save(OUT/'PROTOCOL.json',dict(checkpoints=hashes,batches_per_checkpoint=32,selection='32 evenly spaced actual training batch offsets, fixed before gradients; no label selection',precision='FP32',parameters='private_single FPN and head, separately',optimizer_updates=0,validation_images_read=0,scope='Local raw-gradient diagnostic, not Adam update simulation or causal proof'))
        details=[]
        for checkpoint,path in sources.items():
            model,opt,scaler=base.restore();del opt,scaler
            ck=torch.load(path,map_location='cpu',weights_only=False)
            for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
            model.weights=ck['class_weights'].cuda();del ck
            before=m.tensor_digest(model);model.train()
            groups={'fpn':list(model.private_single.parameters()),'head':list(model.head.parameters())}
            params=groups['fpn']+groups['head'];split=len(groups['fpn'])
            def gradient(loss,retain=False):
                grads=torch.autograd.grad(loss,params,retain_graph=retain,allow_unused=True)
                grads=[torch.zeros_like(p) if g is None else g for p,g in zip(params,grads)]
                return {k:torch.cat([g.detach().reshape(-1) for g in part]) for k,part in [('fpn',grads[:split]),('head',grads[split:])]}
            for i,selection in enumerate(selections):
                gradients={};loss_values={}
                for source,rows in selection.items():
                    ds=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in rows])
                    data=m.b.to_device(torch.utils.data.default_collate([ds[0],ds[1]]))
                    paired=t.p.paired_data(data,True);out=model(data['a'],data['b'])
                    if source=='sn7':components={'sn7_full':e.p.objective(out,data,model.weights)}
                    elif source=='second':components={'second_partial':.5*run.partial.objective(dict(out,paired=False),paired)}
                    else:
                        joint=t.r.j.objective(out,paired,model.weights)
                        known=(paired['sv']>0)&((paired['stable']==0)|(paired['stable']==1))
                        stable=.5*m.b.old.binary_loss(out['stable'],(paired['stable']==1).float(),known)
                        presence=.5*torch.stack([m.b.old.binary_loss(out[key],(paired[key]==1).float(),(paired[key]==0)|(paired[key]==1)) for key in ['presence1','presence2']]).mean()
                        torch.testing.assert_close(joint+stable+presence,e.p.objective(out,data,model.weights),rtol=1e-6,atol=1e-6)
                        components={'bandon_joint':.5*joint,'bandon_stable':.5*stable,'bandon_presence':.5*presence}
                    for j,(name,loss) in enumerate(components.items()):
                        loss_values[name]=float(loss.detach());gradients[name]=gradient(loss,j<len(components)-1)
                    del components,out,data,paired
                gradients['original_total']={k:gradients['sn7_full'][k]+gradients['second_partial'][k] for k in groups}
                gradients['bandon_total']={k:sum(gradients[n][k] for n in ['bandon_joint','bandon_stable','bandon_presence']) for k in groups}
                row=dict(checkpoint=checkpoint,batch=i,loss=loss_values,groups={})
                for group in groups:
                    norms={name:float(g[group].norm()) for name,g in gradients.items()};comparisons={}
                    for reference in ['sn7_full','second_partial','original_total']:
                        for name in ['bandon_joint','bandon_stable','bandon_presence','bandon_total']:
                            denom=norms[reference]*norms[name]
                            dot=float(torch.dot(gradients[reference][group],gradients[name][group]))
                            comparisons[reference+'/'+name]=dict(dot=dot,cosine=dot/denom if denom>0 else None)
                    row['groups'][group]=dict(norms=norms,comparisons=comparisons)
                details.append(row);m.save(OUT/'BATCHES.json',details)
                m.status(OUT,'gradient_audit',checkpoint=checkpoint,batches=i+1,total_batches=32)
                del gradients
            assert m.tensor_digest(model)==before
            del model;m.e.recovery.release()
        assert all(m.b.digest(sources[k])==v for k,v in hashes.items())
        summary={}
        for checkpoint in sources:
            summary[checkpoint]={}
            for group in groups:
                subset=[r['groups'][group] for r in details if r['checkpoint']==checkpoint]
                summary[checkpoint][group]={}
                for key in subset[0]['comparisons']:
                    values=[r['comparisons'][key]['cosine'] for r in subset if r['comparisons'][key]['cosine'] is not None]
                    summary[checkpoint][group][key]=dict(nonzero_batches=len(values),negative_batches=sum(v<0 for v in values),mean=float(np.mean(values)) if values else None)
        m.save(OUT/'RESULTS.json',dict(complete=True,summary=summary,optimizer_updates=0,model_unchanged=True,checkpoint_unchanged=True,production_qualified=False,limitation='32 matched TRAIN batches at two checkpoints. Raw gradient conflicts do not establish causal harm or benefits of removing a loss. SN7 reference includes presence/stable; SECOND partial includes no-change.'))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
