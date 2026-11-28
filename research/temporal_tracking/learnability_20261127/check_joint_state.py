"""CPU invariants for four-state masks, outputs, and loss gradients."""
from pathlib import Path
import importlib.util,json
import torch

spec=importlib.util.spec_from_file_location('joint',Path(__file__).with_name('joint_state.py'))
j=importlib.util.module_from_spec(spec);spec.loader.exec_module(j)


def main():
    torch.set_num_threads(1)
    p=torch.tensor([[[0,0,1,1,255,0]]]);q=torch.tensor([[[0,1,0,1,0,1]]])
    mask=torch.ones_like(p);mask[0,0,-1]=0
    data=dict(presence1=p,presence2=q,valid=mask,dv=torch.ones_like(p),sv=torch.ones_like(p))
    labels,valid=j.targets(data)
    assert labels[0,0,:4].tolist()==[0,1,2,3]
    assert valid[0,0].tolist()==[True,True,True,True,False,False]
    reversed_labels,_=j.targets({**data,'presence1':q,'presence2':p})
    assert reversed_labels[0,0,:4].tolist()==[0,2,1,3]
    logits=torch.randn(1,4,1,6,requires_grad=True)
    out=j.outputs(logits);prob=logits.softmax(1)
    for name,index in [('new',1),('dem',2),('stable',3)]:
        torch.testing.assert_close(out[name].sigmoid(),prob[:,index])
    assert bool((torch.stack([out[k].sigmoid()>.5 for k in ('new','dem','stable')]).sum(0)<=1).all())
    loss=j.objective(out,data,torch.ones(4));loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum()>0
    assert torch.count_nonzero(logits.grad[:,:,:,-2:])==0
    empty={**data,'valid':torch.zeros_like(mask)}
    z=torch.randn(1,4,1,6,requires_grad=True)
    j.objective(j.outputs(z),empty,torch.ones(4)).backward()
    assert torch.isfinite(z.grad).all() and torch.count_nonzero(z.grad)==0
    result=dict(passed=True,checks=['label mapping','temporal reversal labels','unknown and invalid exclusion',
        'categorical to binary probabilities','exclusive probabilities above0.5','finite real gradients',
        'masked pixels zero gradients','all-invalid differentiable zero loss'],
        scope='synthetic CPU invariants; real GPU update and trained same-image behavior not yet tested',
        source_sha256=j.m.b.digest(Path(__file__).with_name('joint_state.py')))
    j.m.save(j.m.ROOT/'work/temporal_joint_state_audit_20261128_v1/UNIT_CHECKS.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
