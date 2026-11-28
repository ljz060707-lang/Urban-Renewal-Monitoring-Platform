"""TRAIN-only native-presence versus joint-state confusion; no model updates."""
import collections
import json
import shutil
import traceback
import numpy as np
import torch
import audit_duration_scores as prior

run,m = prior.run,prior.m
OUT=m.ROOT/'work/temporal_train_state_confusion_20261128_v1'


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    shutil.copy2(__file__,OUT/'source.py')
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False
        torch.backends.cuda.matmul.allow_tf32=False;m.b.tensors=m.e.recovery.slim_tensors
        records=json.loads(run.t.PREP.read_text('utf8'))
        assert len(records)==1024
        hashes={}
        for r in records:
            assert r['row']['split']=='train'
            path=r['row']['cache']
            if path not in hashes:hashes[path]=m.b.digest(path)
            assert hashes[path]==r['receipt']['cache_sha256']
        loader=torch.utils.data.DataLoader(run.t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records]),batch_size=2,num_workers=0)
        m.save(OUT/'PROTOCOL.json',dict(train_windows=1024,arms=prior.SPECS,cache_sha256=hashes,
            masks='valid & dv & sv & both native presence labels known; state2*p1+p2',
            note='Matrices index GT state, joint argmax state, native threshold0.5 state. Joint argmax differs from event probability0.5.',
            optimizer_updates=0,validation_images_read=0,test_images_read=0))
        model,opt,scaler=run.restore();del opt,scaler
        results={}
        for arm,folder in prior.SPECS.items():
            path=m.ROOT/'work'/folder/'last.pth';digest=m.b.digest(path)
            ck=torch.load(path,map_location='cpu',weights_only=False)
            for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
            del ck;model.eval()
            matrices=collections.defaultdict(lambda:np.zeros((4,4,4),np.int64))
            probabilities=collections.defaultdict(list)
            for i,batch in enumerate(loader):
                d=m.b.to_device(batch)
                with torch.autocast('cuda'):out=model(d['a'],d['b'])
                valid=((d['valid']>0)&(d['dv']>0)&(d['sv']>0)&((d['presence1']==0)|(d['presence1']==1))&((d['presence2']==0)|(d['presence2']==1))).cpu().numpy()
                gt=(2*d['presence1'].long()+d['presence2'].long()).cpu().numpy()
                joint=out['state_logits'].argmax(1).cpu().numpy()
                p1=out['presence1'].float().sigmoid().cpu().numpy();p2=out['presence2'].float().sigmoid().cpu().numpy()
                native=2*(p1>=.5).astype('int64')+(p2>=.5).astype('int64')
                event=out['dem'].float().sigmoid().cpu().numpy()
                for j in range(len(batch['id'])):
                    region=records[i*2+j]['receipt']['aoi'];v=valid[j]
                    mat=np.bincount((16*gt[j][v]+4*joint[j][v]+native[j][v]),minlength=64).reshape(4,4,4)
                    mask=v&(gt[j]==2)
                    assert np.all((d['dem'][j].cpu().numpy()[mask])==1)
                    probs=np.stack([p1[j][mask],p2[j][mask],event[j][mask]],axis=1)
                    for key in ['all',region]:matrices[key]+=mat;probabilities[key].append(probs)
                if (i+1)%64==0:m.status(OUT,'train_state_confusion',arm=arm,batches=i+1,total_batches=len(loader))
            assert np.array_equal(sum(v for k,v in matrices.items() if k!='all'),matrices['all'])
            report={}
            for key,mat in matrices.items():
                dem=mat[2];support=int(dem.sum());probs=np.concatenate(probabilities[key])
                assert len(probs)==support
                report[key]=dict(matrix=mat.tolist(),demolition_support=support,
                    demolition_native_correct=int(dem[:,2].sum()),demolition_joint_correct=int(dem[2,:].sum()),
                    demolition_native_correct_joint_wrong=int(dem[:,2].sum()-dem[2,2]),
                    demolition_joint_correct_native_wrong=int(dem[2,:].sum()-dem[2,2]),
                    demolition_both_wrong=int(support-dem[:,2].sum()-dem[2,:].sum()+dem[2,2]),
                    demolition_probability_quantiles=np.quantile(probs,[0,.25,.5,.75,1],axis=0).tolist() if support else None)
            assert m.b.digest(path)==digest
            results[arm]=dict(checkpoint_sha256=digest,regions=report)
            m.save(OUT/(arm+'.json'),results[arm])
        assert all(m.b.digest(p)==v for p,v in hashes.items())
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        m.save(OUT/'RESULTS.json',dict(complete=True,arms=results,cache_unchanged=True,optimizer_updates=0,production_qualified=False))
        m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
