"""Block direct SECOND head gradients, retaining FPN and normal SN7 gradients."""
import torch


def forward(model,a,b):
    params=list(model.head.parameters())
    flags=[p.requires_grad for p in params]
    try:
        for p in params:p.requires_grad_(False)
        return model(a,b)
    finally:
        for p,flag in zip(params,flags):p.requires_grad_(flag)


def check(model,sn7,second,run):
    m,t,e=run.m,run.t,run.e
    batch=m.b.to_device(torch.utils.data.default_collate([second[0],second[1]]))
    labels=t.p.paired_data(batch,True);model.train()
    normal=model(batch['a'],batch['b']);routed=forward(model,batch['a'],batch['b'])
    torch.testing.assert_close(normal['state_logits'],routed['state_logits'],rtol=0,atol=0)
    loss=run.partial.objective(dict(routed,paired=False),labels)
    head=list(model.head.parameters());features=list(model.private_single.parameters())
    grads=torch.autograd.grad(loss,head+features,allow_unused=True)
    assert all(g is None for g in grads[:len(head)])
    norm=sum(float(g.abs().sum()) for g in grads[len(head):] if g is not None);assert norm>0
    del normal,routed,loss,grads
    batch=m.b.to_device(torch.utils.data.default_collate([sn7[0],sn7[1]]))
    loss=e.p.objective(model(batch['a'],batch['b']),batch,model.weights)
    grads=torch.autograd.grad(loss,head+features)
    head_norm=sum(float(g.abs().sum()) for g in grads[:len(head)])
    feature_norm=sum(float(g.abs().sum()) for g in grads[len(head):])
    assert head_norm>0 and feature_norm>0
    return dict(passed=True,second_forward_unchanged=True,second_head_gradient_absent=True,
                second_fpn_gradient_l1=norm,sn7_head_gradient_l1=head_norm,sn7_fpn_gradient_l1=feature_norm)
