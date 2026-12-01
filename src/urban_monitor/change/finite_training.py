"""Finite same-batch updates and BN rollback, retained from completed experiments."""
import torch
import torch.nn.functional as F

def finite_step(loss_function,optimizer,scaler,parameters):
    """No optimizer mutation unless both loss and unscaled gradient are finite."""
    parameters=list(parameters)
    for amp in (True,False):
        optimizer.zero_grad(set_to_none=True)
        loss,metadata=loss_function(amp)
        if torch.isfinite(loss):
            if amp:
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
            else:loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(parameters,5.)
            if torch.isfinite(norm):
                if amp:scaler.step(optimizer);scaler.update()
                else:optimizer.step()
                return dict(metadata,loss=float(loss.detach()),updated=True,fp32_retry=not amp)
            if amp:scaler.update()
        elif amp:
            # Initialize the scaler before its explicit reset; no gradient step.
            scaler.scale(loss)
            if scaler.is_enabled():scaler.update(new_scale=max(1.,scaler.get_scale()/2))
        if not amp:
            optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError('Same batch remains nonfinite in FP32; checkpoint retained')

def binary_loss(logits,target,valid,pos_weight=2.):
    valid=valid.float();target=target.float();den=valid.sum()
    if not bool(den):return logits.sum()*0
    bce=(F.binary_cross_entropy_with_logits(logits.float(),target,reduction='none',pos_weight=torch.tensor(pos_weight,device=logits.device))*valid).sum()/den
    p=logits.float().sigmoid()*valid;t=target*valid
    dice=1-(2*(p*t).sum()+1)/(p.sum()+t.sum()+1)
    return bce+dice

def update(model,opt,scaler,d):
    model.train()
    # A failed AMP pass must not advance BN buffers before same-batch retry.
    buffers={k:v.detach().clone() for k,v in model.named_buffers()}
    def forward(amp):
        with torch.no_grad():
            for k,v in model.named_buffers():v.copy_(buffers[k])
        with torch.autocast('cuda',enabled=amp):
            losses=[]
            for image,label in [('a','presence1'),('b','presence2')]:
                logits=model(d[image]);known=(d[label]==0)|(d[label]==1)
                losses.append(binary_loss(logits,(d[label]==1).float(),known))
            loss=torch.stack(losses).mean()
        return loss,{}
    try:return finite_step(forward,opt,scaler,model.parameters())
    except Exception:
        with torch.no_grad():
            for k,v in model.named_buffers():v.copy_(buffers[k])
        raise
