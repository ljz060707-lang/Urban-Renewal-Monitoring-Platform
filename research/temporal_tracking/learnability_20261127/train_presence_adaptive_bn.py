"""Single-variable BN-statistics control, matched to native 3000-update arm."""
import json
import os
from pathlib import Path
import traceback

import numpy as np
import torch
import train_presence_detail_matched as study

run=study.run
OUT=run.m.ROOT/'work/temporal_presence_adaptive_bn_20261129_v1'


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
                losses.append(run.m.b.old.binary_loss(logits,(d[label]==1).float(),known))
            loss=torch.stack(losses).mean()
        return loss,{}
    try:return run.m.a.r.finite_step(forward,opt,scaler,model.parameters())
    except Exception:
        with torch.no_grad():
            for k,v in model.named_buffers():v.copy_(buffers[k])
        raise


def main():
    OUT.mkdir(exist_ok=False);_,train,val=run.setup();model,parent=run.build(True);del parent
    initial=run.evaluate(model,val)
    protocol=json.loads((study.OUT/'native/PROTOCOL.json').read_text(encoding='utf-8'))
    assert initial==json.loads((study.OUT/'native/initial.json').read_text(encoding='utf-8'))
    order=np.random.default_rng(20261129).integers(0,len(train),size=2*study.END).tolist();assert order==protocol['order']
    protocol.update(arm='adaptive_bn',bn_statistics_frozen=False,trainer_sha256=run.m.b.digest(Path(__file__)),
                    comparator_trainer_sha256=protocol['trainer_sha256'],same_batch_retry_restores_bn=True)
    run.m.save(OUT/'PROTOCOL.json',protocol);run.m.save(OUT/'initial.json',initial)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=study.END,eta_min=3e-5)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.);retries=0;history=[]
    for step in range(1,study.END+1):
        d=run.m.b.to_device(torch.utils.data.default_collate([train[k] for k in order[2*(step-1):2*step]]))
        result=update(model,opt,scaler,d);retries+=int(result['fp32_retry']);scheduler.step()
        if step%100==0:run.m.status(OUT,'training',step=step,end=study.END,loss=result['loss'],fp32_retries=retries)
        if step%1000==0:
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),
                scaler=scaler.state_dict(),step=step,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()),OUT/'last.tmp')
            os.replace(OUT/'last.tmp',OUT/'last.pth');model.eval()
            scores=run.evaluate(model,val);history.append(dict(step=step,evaluation=scores));run.m.save(OUT/'history.json',history)
    model.eval();final=history[-1]['evaluation']
    state=torch.load(OUT/'last.pth',map_location='cpu');model.load_state_dict(state['model']);del state
    assert run.evaluate(model,val)==final
    run.m.save(OUT/'RESULTS.json',dict(complete=True,initial=initial,final=final,
        checkpoint_sha256=run.m.b.digest(OUT/'last.pth'),checkpoint_replay_exact=True,fp32_retries=retries,
        production_weights_replaced=False,scope='Same native architecture/order/budget/optimizer; only training BN statistics differ'))
    run.m.status(OUT,'complete')


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);run.m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));raise
