"""Real frozen-checkpoint TRAIN probe for nontrivial joint-marginal consistency."""
import hashlib
import json
import os
import traceback
import torch
import train_bandon_joint as run
import triplet_marginal_consistency as consistency

base,e,t,m=run.base,run.e,run.t,run.m
OUT=m.ROOT/'work/temporal_triplet_model_signal_20261128_v1'
SOURCE=m.ROOT/'work/temporal_bandon_without_joint_20261128_v1/last.pth'


def main():
    OUT.mkdir(exist_ok=False);base.safe_json.install(m)
    try:
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
        m.b.tensors=m.e.recovery.slim_tensors
        inventory=m.ROOT/'work/temporal_train_triplet_cache_full_20261128_v1/RESULTS.json'
        checked=json.loads(inventory.read_text('utf8'));assert checked['complete'] and checked['all_middle_rgb_equal'] and checked['all_shared_known_middle_presence_equal']
        selection=json.loads((m.ROOT/'work/temporal_train_triplet_cache_20261128_v1/SELECTION.json').read_text('utf8'))
        rows={r['id']:r for r in json.loads((m.b.OLD/'manifest.json').read_text('utf8')) if r['dataset']=='sn7' and r['split']=='train'}
        for chain in selection:
            digest=hashlib.sha256((chain['left_id']+'|'+chain['right_id']+'crop').encode()).digest()
            chain['crop']={'y':int.from_bytes(digest[:4],'big')%257,'x':int.from_bytes(digest[4:8],'big')%257}
        m.save(OUT/'SELECTION.json',selection)
        source_hash=m.b.digest(SOURCE)
        model,opt,scaler=base.restore();del opt,scaler
        ck=torch.load(SOURCE,map_location='cpu',weights_only=False);assert ck['updates']==3500
        for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
        model.weights=ck['class_weights'].cuda();del ck
        model.eval();before=m.tensor_digest(model)
        params=list(model.head.parameters())+list(model.private_single.parameters())
        details=[]
        for i,chain in enumerate(selection):
            data=[]
            for key in ['left_id','right_id']:
                row=rows[chain[key]];assert m.b.digest(row['cache'])==checked['cache_sha256'][row['cache']]
                ds=t.r.x.FixedWindows([(row,chain['crop'])])
                data.append(m.b.to_device(torch.utils.data.default_collate([ds[0]])))
            left,right=data;assert torch.equal(left['b'],right['a'])
            out1=model(left['a'],left['b']);out2=model(right['a'],right['b'])
            assert not out1['paired'] and not out2['paired']
            _,v1=t.r.j.targets(left);_,v2=t.r.j.targets(right)
            valid=v1&v2&(left['presence2']==right['presence1'])
            loss=consistency.penalty(out1['state_logits'],out2['state_logits'],left['presence2'],valid)
            supervised=.5*(e.p.objective(out1,left,model.weights)+e.p.objective(out2,right,model.weights))
            def grad(value,retain):return torch.cat([g.detach().reshape(-1) for g in torch.autograd.grad(value,params,retain_graph=retain)])
            g=grad(loss,True);s=grad(supervised,False);assert torch.isfinite(g).all() and torch.isfinite(s).all()
            p=out1['state_logits'].detach().softmax(1);q=out2['state_logits'].detach().softmax(1)
            p=p[:,1]+p[:,3];q=q[:,2]+q[:,3];gt=left['presence2']==1
            first_wrong=(p>=.5)!=gt;second_wrong=(q>=.5)!=gt
            native_delta=float((out1['presence2']-out2['presence1']).detach().abs().max())
            den=float(g.norm()*s.norm())
            details.append(dict(aoi=chain['aoi'],valid_pixels=int(valid.sum()),middle_building_pixels=int((valid&gt).sum()),consistency_loss=float(loss.detach()),gradient_l2=float(g.norm()),supervised_gradient_l2=float(s.norm()),gradient_cosine=float(torch.dot(g,s))/den if den else None,marginal_disagreement_pixels=int((valid&((p>=.5)!=(q>=.5))).sum()),both_wrong_pixels=int((valid&first_wrong&second_wrong).sum()),mean_absolute_disagreement=float((p-q).abs()[valid].mean()) if bool(valid.any()) else None,native_presence_max_difference=native_delta))
            m.save(OUT/'BATCHES.json',details);m.status(OUT,'probing',chains=i+1,total_chains=len(selection))
            del out1,out2,loss,supervised,g,s,data
        assert m.tensor_digest(model)==before and m.b.digest(SOURCE)==source_hash
        summary=dict(chains=len(details),nonzero_gradient_chains=sum(v['gradient_l2']>0 for v in details),negative_gradient_cosine_chains=sum(v['gradient_cosine'] is not None and v['gradient_cosine']<0 for v in details),valid_pixels=sum(v['valid_pixels'] for v in details),marginal_disagreement_pixels=sum(v['marginal_disagreement_pixels'] for v in details),both_wrong_pixels=sum(v['both_wrong_pixels'] for v in details),native_presence_max_difference=max(v['native_presence_max_difference'] for v in details))
        m.save(OUT/'RESULTS.json',dict(complete=True,summary=summary,source_sha256=source_hash,model_unchanged=True,optimizer_updates=0,scope='32 fixed TRAIN crops; FP32 chronological eval-mode gradient probe. Agreement can still be jointly wrong. Nonzero gradients do not prove training benefit; paired reversal and matched exposure controls need smoke tests.'))
        m.status(OUT,'complete');print(json.dumps(summary),flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
