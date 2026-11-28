"""Read-only exposure and output-logit gradient audit on fixed TRAIN windows."""
import collections
import json
import shutil
import traceback
import numpy as np
import torch
from scipy import ndimage
import train_event_zoom as z

e,t,m=z.e,z.t,z.m
OUT=m.ROOT/'work/temporal_training_signal_20261128_v1'
CHECKPOINT=m.ROOT/'work/temporal_native_detail_20261128_v1/control/last.pth'


def main():
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;m.b.tensors=m.e.recovery.slim_tensors
        records=json.loads(t.PREP.read_text('utf8'));samples=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records])
        order=z.c.order_for(2500,len(samples));exposures=collections.Counter(order);recent=collections.Counter(order[4000:5000])
        components=json.loads((m.ROOT/'work/temporal_train_dem_regions_20261128_v1/COMPONENTS.json').read_text('utf8'))
        index={r['row']['id']:i for i,r in enumerate(records)};exposure={}
        for size in ['1-16','17-64','65-256','257+']:
            rows=[r for r in components if r['size_bin']==size]
            exposure[size]=dict(fragments=len(rows),pixels=sum(r['pixels'] for r in rows),
                base_direction_pixel_exposures=sum(r['pixels']*exposures[index[r['id']]] for r in rows),
                latest500_pixel_exposures=sum(r['pixels']*recent[index[r['id']]] for r in rows))
        m.save(OUT/'EXPOSURE.json',dict(full2500_window_exposure_histogram=dict(collections.Counter(exposures.get(i,0) for i in range(1024))),
            latest500_window_exposure_histogram=dict(collections.Counter(recent.get(i,0) for i in range(1024))),demolition=exposure,
            interpretation='Original-direction exposure. Paired reversal also trains each original demolition as new in the reversed view. Excludes pre-existing warm-start training history.'))
        source_hash=m.b.digest(CHECKPOINT);model,opt,scaler=z.restore();del opt,scaler
        ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False);assert ck['updates']==2500
        for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
        model.weights=ck['class_weights'].cuda();del ck;model.eval()
        loader=torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0)
        groups=collections.defaultdict(lambda:collections.Counter());loss_totals=collections.Counter();max_error=0.;dot=normj=norms=0.
        for i,batch in enumerate(loader):
            data=m.b.to_device(batch);paired=t.p.paired_data(data,True)
            with torch.no_grad(),torch.autocast('cuda'):
                predicted=model(torch.cat([data['a'],data['b']]),torch.cat([data['b'],data['a']]))
            logits=predicted['state_logits'].detach().float().requires_grad_(True)
            out=t.r.j.outputs(logits);out.update(presence1=predicted['presence1'].detach(),presence2=predicted['presence2'].detach(),paired=True)
            joint=t.r.j.objective(out,paired,model.weights)
            validstable=(paired['sv']>0)&((paired['stable']==0)|(paired['stable']==1))
            stable=.5*m.b.old.binary_loss(out['stable'],(paired['stable']==1).float(),validstable)
            presence=[]
            for key in ['presence1','presence2']:
                known=(paired[key]==0)|(paired[key]==1)
                presence.append(m.b.old.binary_loss(out[key],(paired[key]==1).float(),known))
            presence=.5*torch.stack(presence).mean()
            full=e.p.objective(out,data,model.weights)
            torch.testing.assert_close(full,joint+stable+presence,rtol=1e-6,atol=1e-6)
            gj=torch.autograd.grad(joint,logits,retain_graph=True)[0]
            gs=torch.autograd.grad(stable,logits,retain_graph=True)[0]
            total=torch.autograd.grad(full,logits)[0]
            error=float((total-gj-gs).abs().max());max_error=max(max_error,error);assert error<1e-6
            dot+=float((gj*gs).sum());normj+=float(gj.square().sum());norms+=float(gs.square().sum())
            target,valid=t.r.j.targets(paired);gt=target.cpu().numpy();vv=valid.cpu().numpy()
            # Every output pixel belongs to exactly one partition; valid fragments use the joint supervision mask.
            partition=np.full(gt.shape,-1,np.int16);partition[vv&(gt==0)]=0;partition[vv&(gt==3)]=1
            names={-1:'outside_joint',0:'background',1:'stable'}
            for task,label,base in [('new',1,2),('dem',2,6)]:
                for j in range(len(gt)):
                    labels,n=ndimage.label(vv[j]&(gt[j]==label),np.ones((3,3)))
                    sizes=np.bincount(labels.ravel())
                    for k in range(1,n+1):
                        b=0 if sizes[k]<=16 else 1 if sizes[k]<=64 else 2 if sizes[k]<=256 else 3
                        partition[j][labels==k]=base+b
                for b,size in enumerate(['1-16','17-64','65-256','257+']):names[base+b]=task+'/'+size
            part=torch.from_numpy(partition).to(logits.device)
            for code,name in names.items():
                mask=part==code;count=int(mask.sum())
                if not count:continue
                rec=groups[name];rec['pixels']+=count
                for key,grad in [('joint_gradient_l1',gj),('stable_aux_gradient_l1',gs),('total_gradient_l1',total)]:rec[key]+=float(grad.abs().sum(1)[mask].sum())
                rec['joint_stable_dot']+=float((gj*gs).sum(1)[mask].sum())
                if name.startswith(('new/','dem/')):
                    label=1 if name.startswith('new/') else 2;rec['target_logit_negative_gradient_pixels']+=int((total[:,label][mask]<0).sum())
            for key,value in [('joint',joint),('stable_aux',stable),('native_presence',presence),('total',full)]:loss_totals[key]+=float(value)
            if (i+1)%64==0:m.status(OUT,'auditing_gradients',batches=i+1,total_batches=len(loader))
        assert m.b.digest(CHECKPOINT)==source_hash
        m.save(OUT/'RESULTS.json',dict(complete=True,checkpoint_sha256=source_hash,groups=dict(groups),mean_loss={k:v/len(loader) for k,v in loss_totals.items()},
            output_gradient_decomposition_max_error=max_error,joint_stable_output_gradient_cosine=dot/max(1e-30,(normj*norms)**.5),
            train_windows=1024,paired_views=2048,optimizer_updates=0,gt_changed=False,production_qualified=False,
            interpretation='Output-logit gradients at frozen endpoint, one deterministic paired TRAIN pass. These are NOT shared-parameter gradient conflicts or historical optimizer contributions; presence gradient reaches shared features but not these detached state logits. L1 mass depends on counts and batch normalization of loss.'))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete');print(json.dumps(dict(groups=groups,losses=loss_totals)),flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
