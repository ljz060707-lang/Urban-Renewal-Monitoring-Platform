"""Split FPN checkpoint/optimizer roundtrip and resumed-update equality."""
import json,os,shutil
import torch
import split_presence_probe as probe
run,m=probe.run,probe.m
OUT=m.ROOT/'work/temporal_split_presence_roundtrip_20261128_v1'

def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m);shutil.copy2(__file__,OUT/'source.py')
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';torch.use_deterministic_algorithms(True);torch.set_num_threads(2)
    torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;m.b.tensors=m.e.recovery.slim_tensors
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));byid={r['id']:r for r in rows if r['dataset']=='second'}
    sn7=json.loads(run.t.PREP.read_text('utf8'));bandon=json.loads((run.SOURCE/'BANDON_WINDOWS.json').read_text('utf8'));second=json.loads((run.SOURCE/'SECOND_WINDOWS.json').read_text('utf8'))
    records={'sn7':[(r['row'],r['receipt']) for r in sn7],'bandon':[(r['row'],r['receipt']) for r in bandon],'second':[(byid[r['id']],r) for r in second]}
    orders=json.loads((m.ROOT/'work/temporal_duration_control_20261128_v1/control/EXPOSURES.json').read_text('utf8'))
    for name,items in records.items():
        for i in orders[name][:6]:
            row,r=items[i];assert row['split']=='train' and m.b.digest(row['cache'])==r['cache_sha256']
    datasets={k:run.t.r.x.FixedWindows(v) for k,v in records.items()}
    data=m.b.to_device(torch.utils.data.default_collate([datasets['sn7'][i] for i in orders['sn7'][:2]]))
    original,opt,scaler=run.restore();original.eval()
    with torch.no_grad(),torch.autocast('cuda'):raw=original(data['a'],data['b'])
    initial={k:v.cpu() for k,v in raw.items() if torch.is_tensor(v)}
    del original,opt,scaler,raw;m.e.recovery.release()
    model,opt,scaler=probe.restore(True);model.eval()
    with torch.no_grad(),torch.autocast('cuda'):raw=model(data['a'],data['b'])
    for k,v in initial.items():torch.testing.assert_close(v,raw[k].cpu(),rtol=0,atol=0)
    del raw,initial
    model.train();out=model(data['a'],data['b'])
    paired=run.t.p.paired_data(data,True)
    presence=.5*torch.stack([m.b.old.binary_loss(out[k],(paired[k]==1).float(),(paired[k]==0)|(paired[k]==1)) for k in ['presence1','presence2']]).mean()
    joint=run.t.r.j.objective(out,paired,model.weights)
    assert all(g is None for g in torch.autograd.grad(presence,list(model.private_single.parameters()),retain_graph=True,allow_unused=True))
    assert all(g is None for g in torch.autograd.grad(joint,list(model.presence_single.parameters()),allow_unused=True))
    del out,paired,presence,joint
    for step in [3501,3502]:run.update(model,opt,scaler,datasets,orders,step,'control')
    opt.zero_grad(set_to_none=True)
    torch.save(dict(head=model.head.state_dict(),single=model.private_single.state_dict(),presence=model.private_presence.state_dict(),layer4=model.private_layer4.state_dict(),presence_single=model.presence_single.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=m.e.recovery.rng_state()),OUT/'nonzero_checkpoint.pth')
    first=run.update(model,opt,scaler,datasets,orders,3503,'control')
    expected={k:v.cpu().clone() for k,v in model.state_dict().items() if not k.startswith('student.')}
    del model,opt,scaler;m.e.recovery.release()
    model,opt,scaler=probe.restore(True);ck=torch.load(OUT/'nonzero_checkpoint.pth',map_location='cpu',weights_only=False)
    for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4'),(model.presence_single,'presence_single')]:module.load_state_dict(ck[key])
    opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);m.e.recovery.restore_rng(ck['rng']);del ck
    second=run.update(model,opt,scaler,datasets,orders,3503,'control')
    difference=max(float((v.cpu()-expected[k]).abs().max()) for k,v in model.state_dict().items() if not k.startswith('student.'))
    assert difference==0 and first==second and not first['fp32_retry']
    m.save(OUT/'RESULTS.json',dict(passed=True,original_initial_outputs_exact=True,gradient_routes_disjoint=True,nonzero_checkpoint_restored=True,resumed_update_difference=difference,losses_exact=True,optimizer_steps=[sorted(set(float(opt.state[p]['step']) for p in group['params'] if p in opt.state)) for group in opt.param_groups],production_qualified=False))
    print('Nonzero checkpoint and resumed update exact')

if __name__=='__main__':main()
