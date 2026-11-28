"""CPU real-mask check of current losses on BANDON, without model updates."""
import json
import shutil
import torch
import train_second_joint_unweighted as run

m,t,e=run.m,run.t,run.e
OUT=m.ROOT/'work/temporal_bandon_objective_check_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(2)
    prepared=m.ROOT/'work/temporal_bandon_fixed_preparation_20261128_v1'
    assert json.loads((prepared/'RESULTS.json').read_text('utf8'))['complete']
    records=json.loads((prepared/'WINDOWS.json').read_text('utf8'))[:8]
    samples=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records])
    ck=torch.load(run.base.SOURCE/'frozen/last.pth',map_location='cpu',weights_only=False);weights=ck['class_weights'];del ck
    checks=[]
    for i in range(len(samples)):
        data=torch.utils.data.default_collate([samples[i]])
        logits=torch.zeros(1,4,256,256,requires_grad=True)
        out=t.r.j.outputs(logits);out.update(paired=False,presence1=torch.zeros(1,256,256,requires_grad=True),presence2=torch.zeros(1,256,256,requires_grad=True))
        targets,valid=t.r.j.targets(data)
        assert not ((data['cd']==1)&valid).any()
        assert set(targets[valid].unique().tolist()).issubset({0,3})
        joint=t.r.j.objective(out,data,weights)
        gradient=torch.autograd.grad(joint,logits,retain_graph=True)[0]
        assert not gradient.permute(0,2,3,1)[~valid].any()
        full=e.p.objective(out,data,weights)
        full.backward();assert torch.isfinite(full) and float(full)>0
        for field in ['presence1','presence2']:
            known=(data[field]==0)|(data[field]==1)
            assert not out[field].grad[~known].any()
            assert out[field].grad[known].abs().sum()>0
        checks.append(dict(id=data['id'][0],loss=float(full),joint_loss=float(joint),joint_gradient_l1=float(gradient.abs().sum()),
            full_state_gradient_l1=float(logits.grad.abs().sum()),presence_gradient_l1=sum(float(out[k].grad.abs().sum()) for k in ['presence1','presence2']),
            joint_valid=int(valid.sum()),stable_positive=int(((data['stable']==1)&(data['sv']>0)).sum())))
    assert sum(r['joint_gradient_l1'] for r in checks)>0 and sum(r['stable_positive'] for r in checks)>0
    m.save(OUT/'RESULTS.json',dict(passed=True,checks=checks,changed_excluded_from_joint=True,unknown_presence_gradient_zero=True,
        optimizer_updates=0,gt_changed=False,
        scope='Neutral synthetic logits with8 real TRAIN masks prove loss compatibility, not model accuracy. Stable auxiliary may supervise provided changed regions as nonstable; it is not directional GT or identity tracking.'))
    shutil.copy2(__file__,OUT/'source.py');print('BANDON objective mask/gradient checks passed')


if __name__=='__main__':main()
