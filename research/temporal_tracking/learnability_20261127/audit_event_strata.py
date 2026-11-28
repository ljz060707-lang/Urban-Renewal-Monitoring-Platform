"""Diagnostic component-size and invalid-observation proximity recall audit."""
import argparse
import collections
import json
import shutil
import traceback
import numpy as np
import torch
from scipy import ndimage
from review_native_stable import t, m

SOURCE=m.ROOT/'work/temporal_brightness_long_20261128_v1'
OUT=m.ROOT/'work/temporal_event_strata_20261128_v1'


@torch.no_grad()
def main():
    global SOURCE,OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',default=str(SOURCE));parser.add_argument('--out',default=str(OUT))
    args=parser.parse_args();SOURCE=type(SOURCE)(args.source);OUT=type(OUT)(args.out)
    assert json.loads((SOURCE/'RESULTS.json').read_text('utf8'))['complete']
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        ckpath=SOURCE/'last.pth';sha=m.b.digest(ckpath)
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        assert ck['updates']==5000
        model=t.PresenceFeatures(m.load_parent(),'trainable_fpn').cuda().eval()
        for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence')]:
            module.load_state_dict(ck[key])
        del ck
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        windows=m.b.old.expand_validation([r for r in rows if r['dataset']=='sn7' and r['split']=='validation'])
        loader=torch.utils.data.DataLoader(m.b.Pairs(windows),batch_size=2,num_workers=0)
        counts=collections.defaultdict(lambda:np.zeros(4,dtype=np.int64))
        strata=collections.defaultdict(lambda:np.zeros(2,dtype=np.int64));details=[]
        predicted_strata=collections.defaultdict(lambda:np.zeros(2,dtype=np.int64));predicted_details=[]
        presence_diagnostics=collections.defaultdict(lambda:np.zeros(4,dtype=np.int64))
        occupancy_confusions={name:np.zeros((4,4),dtype=np.int64) for name in ('native_known','joint_valid')}
        for i,batch in enumerate(loader):
            d=m.b.to_device(batch)
            with torch.autocast('cuda'):out=model(d['a'],d['b'])
            joint_target,joint_valid=t.r.j.targets(d)
            p1=out['presence1'].float().sigmoid()>=.5;p2=out['presence2'].float().sigmoid()>=.5
            g1=d['presence1']==1;g2=d['presence2']==1
            native_known=((d['presence1']==0)|(d['presence1']==1))&((d['presence2']==0)|(d['presence2']==1))
            occupancy_prediction=2*p1.long()+p2.long()
            for scope,mask in [('native_known',native_known),('joint_valid',joint_valid)]:
                occupancy_confusions[scope]+=torch.bincount((joint_target[mask]*4+occupancy_prediction[mask]),minlength=16).reshape(4,4).cpu().numpy()
            variants={'predicted_presence':(p1,p2),'GT_first_date':(g1,p2),'GT_second_date':(p1,g2),'GT_both_dates':(g1,g2)}
            for task,label in [('new',1),('dem',2),('stable',3)]:
                target=joint_target==label
                for variant,(first,second) in variants.items():
                    prediction=(2*first.long()+second.long())==label
                    presence_diagnostics[variant+'/'+task]+=np.array([int((prediction&target&joint_valid).sum()),int((prediction&~target&joint_valid).sum()),int((~prediction&target&joint_valid).sum()),int((~prediction&~target&joint_valid).sum())])
                prediction=out[task].float().sigmoid()>=.5
                presence_diagnostics['learned_state_head/'+task]+=np.array([int((prediction&target&joint_valid).sum()),int((prediction&~target&joint_valid).sum()),int((~prediction&target&joint_valid).sum()),int((~prediction&~target&joint_valid).sum())])
            for task in ('new','dem'):
                pred=(out[task].float().sigmoid()>=.5).cpu().numpy()
                gt=(d[task]==1).cpu().numpy();valid=(d['dv']>0).cpu().numpy()
                # Known in both dates; direction mask excluded boundaries are NOT nodata.
                observed=(((d['presence1']==0)|(d['presence1']==1))&((d['presence2']==0)|(d['presence2']==1))).cpu().numpy()
                for j,ident in enumerate(batch['id']):
                    pp,gg,vv=pred[j],gt[j],valid[j]
                    counts[task]+=np.array([(pp&gg&vv).sum(),(pp&~gg&vv).sum(),(~pp&gg&vv).sum(),(~pp&~gg&vv).sum()])
                    labels,n=ndimage.label(gg&vv,structure=np.ones((3,3)))
                    # Explicit zero padding is not used: image border is a separate flag.
                    near=ndimage.binary_dilation(~observed[j],iterations=3)
                    for k in range(1,n+1):
                        mask=labels==k;size=int(mask.sum());tp=int((mask&pp).sum())
                        size_bin='1-16' if size<=16 else '17-64' if size<=64 else '65-256' if size<=256 else '257+'
                        edge=bool((mask&near).any());border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
                        for group in ('size/'+size_bin,'nodata/'+str(edge),'crop_border/'+str(border)):
                            strata[task+'/'+group]+=np.array([tp,size-tp])
                        details.append(dict(id=ident,quadrant=int(batch['quadrant'][j]),task=task,pixels=size,tp=tp,near_unknown=edge,crop_border=border))
                    predicted_labels,predicted_n=ndimage.label(pp&vv,structure=np.ones((3,3)))
                    for k in range(1,predicted_n+1):
                        mask=predicted_labels==k;size=int(mask.sum());tp=int((mask&gg).sum())
                        size_bin='1-16' if size<=16 else '17-64' if size<=64 else '65-256' if size<=256 else '257+'
                        edge=bool((mask&near).any());border=bool(mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
                        for group in ('size/'+size_bin,'nodata/'+str(edge),'crop_border/'+str(border)):
                            predicted_strata[task+'/'+group]+=np.array([tp,size-tp])
                        predicted_details.append(dict(id=ident,quadrant=int(batch['quadrant'][j]),task=task,pixels=size,tp=tp,fp=size-tp,near_unknown=edge,crop_border=border))
            if (i+1)%64==0:m.status(OUT,'auditing',batches=i+1,total_batches=len(loader))
        expected=json.loads((SOURCE/'RESULTS.json').read_text('utf8'))['final']['validation']['metrics']
        for task,c in counts.items():
            assert c.tolist()==[expected['sn7/'+task][k] for k in ('tp','fp','fn','tn')]
            for axis in ('size','nodata','crop_border'):
                total=sum((v for k,v in strata.items() if k.startswith(task+'/'+axis+'/')),np.zeros(2,dtype=np.int64))
                assert total.tolist()==[int(c[0]),int(c[2])]
                predicted_total=sum((v for k,v in predicted_strata.items() if k.startswith(task+'/'+axis+'/')),np.zeros(2,dtype=np.int64))
                assert predicted_total.tolist()==[int(c[0]),int(c[1])]
        result={k:dict(tp=int(v[0]),fn=int(v[1]),recall=float(v[0]/max(v.sum(),1))) for k,v in strata.items()}
        predicted_result={k:dict(tp=int(v[0]),fp=int(v[1]),precision=float(v[0]/max(v.sum(),1))) for k,v in predicted_strata.items()}
        assert m.b.digest(ckpath)==sha
        m.save(OUT/'RESULTS.json',dict(complete=True,strata=result,predicted_strata=predicted_result,exact_global_replay=True,checkpoint_sha256=sha,
            scope='Internal validation only. 8-connected GT event fragments after original direction mask, not full building instances; crop edges flagged. Proximity means within 3 pixels of unknown presence, not geometric registration error.',test_images_read=0,gt_changed=False))
        m.save(OUT/'COMPONENTS.json',details);shutil.copy2(__file__,OUT/'source.py')
        m.save(OUT/'PREDICTED_COMPONENTS.json',predicted_details)
        for task in ('new','dem','stable'):
            assert presence_diagnostics['GT_both_dates/'+task][1:3].tolist()==[0,0]
            supports=[(int(v[0]+v[2]),int(v.sum())) for k,v in presence_diagnostics.items() if k.endswith('/'+task)]
            assert len(set(supports))==1
        m.save(OUT/'PRESENCE_DIAGNOSTIC.json',dict(metrics={k:m.b.old.scores(v) for k,v in presence_diagnostics.items()},
            mask='same joint known+valid+dv+sv for all variants; differs from full stable evaluation',
            interpretation='Presence-derived binary transitions with optional GT substitution. Learned state head shown separately on identical mask; GT variants do not modify learned-head outputs. GT-both is perfect by construction, not model accuracy.',
            production_qualified=False))
        for task,label in [('new',1),('dem',2),('stable',3)]:
            assert int(occupancy_confusions['joint_valid'][label,label])==int(presence_diagnostics['predicted_presence/'+task][0])
        m.save(OUT/'OCCUPANCY_CONFUSION.json',dict(rows_gt_columns_prediction={k:v.tolist() for k,v in occupancy_confusions.items()},
            state_order=['both_absent','only_second_present','only_first_present','both_present'],
            interpretation='On GT both-present row, columns0/1/2/3 distinguish both missed, first missed, second missed, both detected. Lower disagreement can coincide with more jointly wrong predictions.',
            native_known_mask='Both native presence labels in {0,1}; no direction boundary mask',production_qualified=False))
        m.status(OUT,'complete',components=len(details),production_qualified=False)
        print(json.dumps(result),flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
