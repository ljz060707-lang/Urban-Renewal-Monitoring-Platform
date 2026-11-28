"""Actual-batch initial equality, deterministic updates, frozen outputs and resume test."""
import json
import os
import shutil
import torch
import native_feature_transfer as run
m=run.m
OUT=m.ROOT/'work/temporal_native_feature_transfer_smoke_20261128_v1'

def states(model):
    return {k:v.cpu().clone() for k,v in model.state_dict().items() if k.startswith(('head.','adapter.'))}

def main():
    OUT.mkdir(exist_ok=False);run.prior.base.safe_json.install(m);shutil.copy2(__file__,OUT/'source.py')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
    m.b.tensors=m.e.recovery.slim_tensors
    records,datasets,orders=run.data()
    for k,items in records.items():
        for i in orders[k][:6]:
            row,receipt=items[i];assert row['split']=='train' and m.b.digest(row['cache'])==receipt['cache_sha256']
    d=m.b.to_device(torch.utils.data.default_collate([datasets['sn7'][i] for i in orders['sn7'][:2]]))
    model,opt,scaler=run.prior.restore();ck=torch.load(run.SOURCE,map_location='cpu',weights_only=False)
    for module,k in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[k])
    del ck;model.eval()
    with torch.no_grad(),torch.autocast('cuda'):out=model(d['a'],d['b'])
    initial={k:v.cpu().clone() for k,v in out.items() if torch.is_tensor(v)}
    del model,opt,scaler,out;m.e.recovery.release()
    details=[];ends={}
    for arm,enabled in [('control',False),('native',True)]:
        repeated=[];loss_repeats=[]
        for repeat in range(2):
            model,opt,scaler=run.restore(enabled);frozen=run.frozen_digests(model);model.eval()
            with torch.no_grad(),torch.autocast('cuda'):out=model(d['a'],d['b'])
            for k,v in initial.items():torch.testing.assert_close(v,out[k].cpu(),rtol=0,atol=0)
            del out;losses=[];grads=[]
            for step in [4001,4002]:
                losses.append(run.update(model,opt,scaler,datasets,orders,step))
                grads.append(sum(float(p.grad.abs().sum()) for p in model.adapter.parameters() if p.grad is not None))
            assert all(x['updated'] and not x['fp32_retry'] for x in losses) and all(x>0 for x in grads)
            assert run.frozen_digests(model)==frozen
            model.eval()
            with torch.no_grad(),torch.autocast('cuda'):out=model(d['a'],d['b'])
            for k in ['presence1','presence2']:torch.testing.assert_close(initial[k],out[k].cpu(),rtol=0,atol=0)
            del out
            repeated.append(states(model));loss_repeats.append(losses)
            details.append(dict(arm=arm,repeat=repeat,updates=losses,adapter_gradient_l1=grads))
            if arm=='native' and repeat==1:
                opt.zero_grad(set_to_none=True)
                torch.save(dict(head=model.head.state_dict(),adapter=model.adapter.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state()),OUT/'nonzero_checkpoint.pth')
                continuous=run.update(model,opt,scaler,datasets,orders,4003);expected=states(model)
            del model,opt,scaler;m.e.recovery.release()
        assert loss_repeats[0]==loss_repeats[1]
        assert all(torch.equal(repeated[0][k],repeated[1][k]) for k in repeated[0])
        ends[arm]=repeated[0]
    intervention=max(float((ends['native'][k]-ends['control'][k]).abs().max()) for k in ends['control'])
    assert intervention>0
    model,opt,scaler=run.restore(True);frozen=run.frozen_digests(model)
    ck=torch.load(OUT/'nonzero_checkpoint.pth',map_location='cpu',weights_only=False)
    model.head.load_state_dict(ck['head']);model.adapter.load_state_dict(ck['adapter'])
    opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);m.e.recovery.restore_rng(ck['rng']);del ck
    resumed=run.update(model,opt,scaler,datasets,orders,4003)
    assert resumed==continuous and all(torch.equal(expected[k],v) for k,v in states(model).items())
    assert run.frozen_digests(model)==frozen
    steps=[sorted(set(float(opt.state[p]['step']) for p in g['params'])) for g in opt.param_groups]
    assert steps==[[4003.0],[3.0]]
    m.save(OUT/'RESULTS.json',dict(passed=True,original_initial_outputs_exact=True,repeated_two_updates_exact=True,nonzero_resume_exact=True,native_presence_outputs_unchanged=True,frozen_modules_unchanged=True,intervention_max_difference=intervention,optimizer_steps=steps,proof=details,source_sha256=m.b.digest(run.SOURCE),auxiliary_sha256=m.b.digest(run.AUX),production_qualified=False))
    print(json.dumps(dict(passed=True,intervention_max_difference=intervention)))

if __name__=='__main__':main()
