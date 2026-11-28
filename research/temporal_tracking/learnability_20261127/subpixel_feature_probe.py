"""Zero-initialized learned2x2 feature restoration, no new RGB encoder."""
import json,os,shutil
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import train_duration_control as run
m=run.m
OUT=m.ROOT/'work/temporal_subpixel_feature_smoke_20261128_v1'

def install(model,enabled):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(m.SEED)
        model.subpixel=nn.Conv2d(32,128,3,padding=1).cuda()
        nn.init.zeros_(model.subpixel.weight);nn.init.zeros_(model.subpixel.bias)
    for p in model.subpixel.parameters():p.requires_grad=enabled
    cache={}
    def capture(module,args,output):cache['low']=output
    def restore(module,args,output):
        low=cache.pop('low')
        if not enabled:return output
        residual=F.pixel_shuffle(model.subpixel(low),2)
        assert residual.shape==output.shape
        return output+residual.to(output.dtype)
    model.private_single.refine.register_forward_hook(capture)
    model.private_single.register_forward_hook(restore)
    return model

def restore(enabled):
    model,opt,scaler=run.restore();install(model,enabled)
    if enabled:opt.add_param_group(dict(params=list(model.subpixel.parameters()),lr=1e-4,weight_decay=1e-4))
    return model,opt,scaler

def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m);shutil.copy2(__file__,OUT/'source.py')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;m.b.tensors=m.e.recovery.slim_tensors
    source=m.b.digest(run.SOURCE/'last.pth')
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));byid={r['id']:r for r in rows if r['dataset']=='second'}
    sn7=json.loads(run.t.PREP.read_text('utf8'));bandon=json.loads((run.SOURCE/'BANDON_WINDOWS.json').read_text('utf8'));second=json.loads((run.SOURCE/'SECOND_WINDOWS.json').read_text('utf8'))
    records={'sn7':[(r['row'],r['receipt']) for r in sn7],'bandon':[(r['row'],r['receipt']) for r in bandon],'second':[(byid[r['id']],r) for r in second]}
    orders=json.loads((m.ROOT/'work/temporal_duration_control_20261128_v1/control/EXPOSURES.json').read_text('utf8'))
    for name,items in records.items():
        for i in orders[name][:4]:
            row,receipt=items[i];assert row['split']=='train' and m.b.digest(row['cache'])==receipt['cache_sha256']
    datasets={k:run.t.r.x.FixedWindows(v) for k,v in records.items()}
    proof=[];initial=None;endstates={}
    for arm,enabled in [('control',False),('subpixel',True)]:
        repeats=[]
        for repeat in range(2):
            model,opt,scaler=restore(enabled);parent=m.tensor_digest(model.student);layer=m.tensor_digest(model.private_layer4)
            d=m.b.to_device(torch.utils.data.default_collate([datasets['sn7'][i] for i in orders['sn7'][:2]]));model.eval()
            with torch.no_grad(),torch.autocast('cuda'):out=model(d['a'],d['b'])
            current={k:v.cpu().clone() for k,v in out.items() if torch.is_tensor(v)}
            if initial is None:initial=current
            else:
                for k in initial:torch.testing.assert_close(initial[k],current[k],rtol=0,atol=0)
            losses=[];grads=[]
            for step in [3501,3502]:
                losses.append(run.update(model,opt,scaler,datasets,orders,step,'control'))
                grads.append(sum(float(p.grad.abs().sum()) for p in model.subpixel.parameters() if p.grad is not None))
            assert all(v['updated'] and not v['fp32_retry'] for v in losses)
            assert (all(g>0 for g in grads) if enabled else all(g==0 for g in grads))
            assert m.tensor_digest(model.student)==parent and m.tensor_digest(model.private_layer4)==layer
            repeats.append({k:v.cpu().clone() for k,v in model.state_dict().items() if not k.startswith('student.')})
            proof.append(dict(arm=arm,repeat=repeat,updates=losses,subpixel_gradient_l1=grads))
            del model,opt,scaler;m.e.recovery.release()
        difference=max(float((repeats[0][k]-repeats[1][k]).abs().max()) for k in repeats[0]);assert difference==0
        endstates[arm]=repeats[0]
    intervention=max(float((endstates['subpixel'][k]-endstates['control'][k]).abs().max()) for k in endstates['control']);assert intervention>0
    assert m.b.digest(run.SOURCE/'last.pth')==source
    m.save(OUT/'RESULTS.json',dict(passed=True,initial_outputs_exact=True,two_update_restore_difference=0,intervention_max_difference=intervention,proof=proof,source_sha256=source,frozen_unchanged=True,training_started=False,production_qualified=False))
    print(json.dumps(dict(passed=True,intervention_max_difference=intervention)))

if __name__=='__main__':main()
