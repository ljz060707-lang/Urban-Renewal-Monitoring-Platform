"""CPU scope, algebra and gradient checks for marginal occupancy supervision."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from state_marginal_supervision import objective


def main():
    torch.manual_seed(20261128)
    z=torch.randn(2,4,3,5,dtype=torch.float32,requires_grad=True)
    d={'presence1':torch.randint(0,2,(2,3,5)), 'presence2':torch.randint(0,2,(2,3,5))}
    loss=objective(z,d);p=z.softmax(1)
    reference=.5*(F.binary_cross_entropy(p[:,2]+p[:,3],d['presence1'].float())+F.binary_cross_entropy(p[:,1]+p[:,3],d['presence2'].float()))
    torch.testing.assert_close(loss,reference,rtol=1e-6,atol=1e-7)
    loss.backward();assert torch.isfinite(z.grad).all() and z.grad.abs().sum()>0
    swapped=objective(z.detach()[:,[0,2,1,3]],{'presence1':d['presence2'],'presence2':d['presence1']})
    torch.testing.assert_close(loss.detach(),swapped,rtol=1e-6,atol=1e-7)
    unknown={k:torch.full_like(v,255) for k,v in d.items()}
    u=z.detach().clone().requires_grad_();zero=objective(u,unknown);zero.backward()
    assert zero.item()==0 and torch.count_nonzero(u.grad)==0
    one={k:v.clone() for k,v in unknown.items()};one['presence1'][0,0,0]=1
    u=z.detach().clone().requires_grad_();partial=objective(u,one);partial.backward()
    allowed=torch.zeros_like(u.grad,dtype=torch.bool);allowed[0,:,0,0]=True
    assert u.grad[allowed].abs().sum()>0 and torch.count_nonzero(u.grad[~allowed])==0
    # Correct occupancy for all four states approaches zero loss.
    gt=torch.arange(4).reshape(1,1,4)
    good=F.one_hot(gt,4).permute(0,3,1,2).float()*30
    correct=objective(good,{'presence1':gt//2,'presence2':gt%2})
    assert correct.item()<1e-6
    out=Path(__file__).resolve().parents[3]/'work/temporal_state_marginal_checks_20261128_v1'
    out.mkdir(exist_ok=False)
    (out/'RESULTS.json').write_text(json.dumps(dict(passed=True,softmax_reference=True,date_reversal=True,unknown_zero=True,partial_label_gradient_scope=True,all_four_states=True,training_run=False),indent=2),encoding='utf8')
    print('All marginal supervision algebra and gradient scope checks passed')


if __name__=='__main__':main()
