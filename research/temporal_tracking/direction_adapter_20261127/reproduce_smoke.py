"""Replay sealed spatial smoke and preserve a numerical diagnosis."""
from pathlib import Path
import importlib.util,json,sys
import torch
spec=importlib.util.spec_from_file_location('sealed_adapter',Path(__file__).with_name('train.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
fixed='--fixed' in sys.argv
if fixed:
    fixed_spec=importlib.util.spec_from_file_location('fixed_adapter',Path(__file__).with_name('spatial_retry.py'))
    precise=importlib.util.module_from_spec(fixed_spec);fixed_spec.loader.exec_module(precise)
    a.Model=precise.PreciseResidualModel
out=a.ROOT/'work/temporal_spatial_smoke_diagnostic_20261127'
out.mkdir(exist_ok=True)
torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=True
a.b.tensors=a.e.recovery.slim_tensors;a.b.old.seed_all(a.e.SEED)
rows=json.loads((a.b.OLD/'manifest.json').read_text(encoding='utf-8'));train=[r for r in rows if r['split']=='train']
pools=a.e.pools_for(train);dataset=a.e.EventPairs(train,True)
model=a.load_model('spatial');opt=torch.optim.AdamW(model.adapter.parameters(),lr=1e-4,weight_decay=1e-4)
scaler=torch.cuda.amp.GradScaler(init_scale=512.)
items=[(pools[('sn7',key)][0],key,a.e.SEED+j) for j,key in enumerate(('new','dem'))]
batch=a.b.to_device(a.e.recovery.materialize(dataset,items));model.train()
weights={k:p.detach().clone() for k,p in model.adapter.named_parameters()}
with torch.no_grad(),torch.autocast('cuda'):before=model(batch['a'],batch['b'])
result=a.update(model,opt,scaler,batch)
with torch.no_grad(),torch.autocast('cuda'):after=model(batch['a'],batch['b'])
changed=any(not torch.equal(before[k],after[k]) for k in ('new','dem'))
report=dict(original_smoke_passed=changed,result=result,output_dtype=str(after['new'].dtype),
    parameter_max_changes={k:float((p-weights[k]).abs().max()) for k,p in model.adapter.named_parameters()},
    residual_max=float(after['delta'].abs().max()),residual_nonzero=int(torch.count_nonzero(after['delta'])),
    fp32_addition_changed=bool(torch.any(before['new'].float()+after['delta'][:,0].float()!=before['new'].float())),
    max_logit=float(before['new'].abs().max()))
(out/('FIXED_REPRODUCTION.json' if fixed else 'REPRODUCTION.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report),flush=True)
assert changed,'Reproduced original smoke failure: no observable fused FP16 direction delta'
