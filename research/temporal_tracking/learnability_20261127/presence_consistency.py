"""Known equal-occupancy consistency; never smooth true transitions or unknown GT."""
import torch


def penalty(first,second,g1,g2):
    difference=(first.float().sigmoid()-second.float().sigmoid()).square()
    terms=[]
    for value in (0,1):
        mask=(g1==value)&(g2==value)
        if bool(mask.any()):terms.append(difference[mask].mean())
    return torch.stack(terms).mean() if terms else difference.sum()*0


def build(records):
    assert all(v['row']['split']=='train' for v in records)
    a=torch.tensor([[[1.,1.,1.,1.,1.]]],requires_grad=True)
    b=torch.tensor([[[-1.,-1.,-1.,-1.,-1.]]],requires_grad=True)
    g1=torch.tensor([[[0,1,0,1,255]]]);g2=torch.tensor([[[0,1,1,0,0]]])
    loss=penalty(a,b,g1,g2);reverse=penalty(b,a,g2,g1)
    torch.testing.assert_close(loss,reverse)
    loss.backward()
    assert bool((a.grad[0,0,:2]>0).all()) and bool((b.grad[0,0,:2]<0).all())
    assert bool((a.grad[0,0,2:]==0).all()) and bool((b.grad[0,0,2:]==0).all())
    assert float(penalty(a,a,g1,g2))==0
    return dict(coefficient=.5),dict(mask='native known equal occupancy separately averaged for background and building',
        true_change_and_unknown_gradient_zero=True,both_dates_receive_gradient=True,reversal_invariant=True,
        caveat='Occupancy consistency is not identity tracking; no postprocessing or GT replacement at inference')


def wrap(base_objective,paired_data,targets,settings):
    def objective(out,data,weights):
        total=base_objective(out,data,weights)
        if out['paired']:data=paired_data(data,True)
        return total+settings['coefficient']*penalty(out['presence1'],out['presence2'],data['presence1'],data['presence2'])
    return objective
