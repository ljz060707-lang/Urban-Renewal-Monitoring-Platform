"""CPU checks against pinned official math and supervision invariants."""
import hashlib
import importlib.util
import json
from pathlib import Path
import torch
from semantic_consistency_compatible import compatible_similarity

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_scannet_recipe_review_20261128_v1'


def main():
    source=OUT/'official_loss.py'
    receipt=json.loads((OUT/'SOURCE.json').read_text())
    assert hashlib.sha256(source.read_bytes()).hexdigest()==receipt['sha256']
    spec=importlib.util.spec_from_file_location('pinned_official_losses',source)
    official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
    torch.manual_seed(20261128)
    a=torch.randn(1,7,2,3,dtype=torch.float64,requires_grad=True)
    b=torch.randn_like(a,requires_grad=True)
    # Compatible data: changed semantic pairs all differ; unchanged semantics unknown.
    d=dict(valid=torch.ones(1,2,3,dtype=torch.uint8),cd=torch.tensor([[[0,1,0],[1,0,1]]]),
           sem1=torch.tensor([[[255,5,255],[1,255,2]]]),sem2=torch.tensor([[[255,1,255],[5,255,3]]]))
    loss,_=compatible_similarity(a,b,d)
    reference=official.ChangeSimilarity()(a[:,1:],b[:,1:],d['cd'])
    torch.testing.assert_close(loss,reference,rtol=1e-12,atol=1e-12)
    gradients=torch.autograd.grad(loss,(a,b),retain_graph=True)
    expected=torch.autograd.grad(reference,(a,b),retain_graph=True)
    for x,y in zip(gradients,expected):torch.testing.assert_close(x,y,rtol=1e-12,atol=1e-12)
    swapped=dict(d,sem1=d['sem2'],sem2=d['sem1'])
    swapped_loss,_=compatible_similarity(b,a,swapped)
    torch.testing.assert_close(loss,swapped_loss,rtol=0,atol=0)
    d['sem2'][0,0,1]=5  # Changed but same semantic; must have zero consistency gradient.
    d['valid'][0,1,1]=0
    snapshots={k:v.clone() for k,v in d.items()}
    masked,counts=compatible_similarity(a,b,d)
    grads=torch.autograd.grad(masked,(a,b),retain_graph=True)
    for g in grads:
        assert torch.count_nonzero(g[0,:,0,1])==0
        assert torch.count_nonzero(g[0,:,1,1])==0
        assert torch.count_nonzero(g[:,0])==0
    assert int(counts['changed_same_excluded'])==1
    assert all(torch.equal(d[k],v) for k,v in snapshots.items())
    empty=dict(d,valid=torch.zeros_like(d['valid']))
    zero,_=compatible_similarity(a,b,empty)
    assert zero.item()==0
    for g in torch.autograd.grad(zero,(a,b)):assert torch.count_nonzero(g)==0
    result=dict(complete=True,cpu_float64_reference_loss_and_gradient_match=True,
                swap_invariant=True,same_class_changed_zero_gradient=True,
                invalid_zero_gradient=True,unknown_class_logit_excluded=True,
                empty_mask_finite_zero=True,gt_unmodified=True,training_executed=False,
                official_source_sha256=receipt['sha256'])
    (OUT/'CONSISTENCY_CHECK.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
