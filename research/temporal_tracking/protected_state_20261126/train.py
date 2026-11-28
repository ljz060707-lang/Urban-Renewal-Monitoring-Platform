"""Isolate state adaptation from the frozen binary change representation."""
from pathlib import Path
import argparse, copy, importlib.util, json, os, shutil, traceback
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[3]
spec=importlib.util.spec_from_file_location('event_ablation',ROOT/'research/temporal_tracking/event_balance_20261126/train.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
b=e.b
original_load=b.load_model
WORK=ROOT/'work/temporal_protected_state_20261126_v1'
ARM='isolated_state'
STEPS=128


def freeze_representation(student):
    for p in student.base.parameters():p.requires_grad=False
    # These were frozen by the predecessor and remain so.
    for p in student.base.binary_change_head.parameters():p.requires_grad=False


class ProtectedModel(nn.Module):
    def __init__(self, student, staged=False):
        super().__init__();self.student=student;self.variant=student.variant
        freeze_representation(student)
        self.teacher=nn.ModuleDict({k:copy.deepcopy(getattr(student.base,name)) for k,name in [('new','new_building_head'),('dem','demolition_head')]})
        for p in self.teacher.parameters():p.requires_grad=False
        self.staged=staged;self.update_count=0;self.feature=None
        student.base.binary_change_head.register_forward_pre_hook(self.capture)

    def capture(self,module,inputs):self.feature=inputs[0].detach()

    def configure_stage(self):
        adaptive=self.staged and self.update_count>=2*STEPS
        for head in (self.student.base.new_building_head,self.student.base.demolition_head):
            for p in head.parameters():p.requires_grad=adaptive
        return adaptive

    def forward(self,a,c):
        out=self.student(a,c)
        with torch.no_grad():
            out['teacher']={k:head(self.feature)[:,0] for k,head in self.teacher.items()}
        self.feature=None
        return out


def load_model():
    model=ProtectedModel(original_load(),staged=ARM=='staged_anchored').cuda()
    # Include tiny directional heads in the optimizer from the outset, but
    # prevent their updates until the warmup boundary.
    if model.staged:
        for head in (model.student.base.new_building_head,model.student.base.demolition_head):
            for p in head.parameters():p.requires_grad=True
    return model


def set_training(model):
    model.train()
    # No dropout or running-buffer drift in the frozen representation.
    model.student.base.eval();model.teacher.eval()
    for layer in model.modules():
        if isinstance(layer,nn.modules.batchnorm._BatchNorm):layer.eval()


def anchor_loss(out,batch):
    valid=(batch['dv']>0)&(batch['valid']>0)
    if not valid.any():return out['new'].sum()*0
    return sum(((out[k].float()-out['teacher'][k].float()).square()[valid]).mean() for k in ('new','dem'))/2


def update(model,optimizer,scaler,data,weight):
    adaptive=model.configure_stage()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda'):
        out=model(data['a'],data['b'])
        base,_=b.old.loss_function(out,data,'factorized')
        extra=e.state_loss(out,data)
        anchor=anchor_loss(out,data)
        loss=base+.25*extra+2.*anchor
    if not torch.isfinite(loss):raise ValueError('nonfinite loss')
    scaler.scale(loss).backward();scaler.unscale_(optimizer)
    norm=nn.utils.clip_grad_norm_(model.parameters(),5.)
    if not torch.isfinite(norm):raise ValueError('nonfinite gradient')
    previous=scaler.get_scale();scaler.step(optimizer);scaler.update()
    updated=scaler.get_scale()>=previous
    model.update_count+=int(updated)
    return dict(loss=float(loss.detach()),state_loss=float(extra.detach()),anchor=float(anchor.detach()),adaptive_direction_heads=adaptive,updated=updated)


def smoke(train,pools):
    model=load_model();set_training(model)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=2e-5)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.)
    dataset=e.EventPairs(train,True)
    items=[(pools[('sn7',key)][0],key,e.SEED+j) for j,key in enumerate(('new','dem'))]
    batch=b.to_device(e.recovery.materialize(dataset,items))
    model.eval()
    with torch.no_grad(),torch.autocast('cuda'):
        before=model(batch['a'],batch['b'])['cd'].clone()
    presence=model.student.presence.weight.detach().clone()
    set_training(model);result=update(model,opt,scaler,batch,.25)
    model.eval()
    with torch.no_grad(),torch.autocast('cuda'):
        after=model(batch['a'],batch['b'])['cd']
    assert torch.equal(before,after),'Frozen change logits changed'
    assert not torch.equal(presence,model.student.presence.weight),'No state update'
    assert all(p.grad is None for p in model.student.base.parameters())
    b.SAVE(WORK/'SMOKE.json',dict(result=result,binary_change_logits_exactly_equal=True,shared_base_gradients_absent=True,presence_parameters_updated=True))
    del model,opt,scaler,batch,before,after,presence;e.recovery.release()


def main():
    global WORK,ARM,STEPS
    p=argparse.ArgumentParser();p.add_argument('--rounds',type=int,default=6);p.add_argument('--steps',type=int,default=128);p.add_argument('--output',type=Path,default=WORK);args=p.parse_args()
    WORK=args.output.resolve();STEPS=args.steps;e.WORK=WORK;b.WORK=WORK
    WORK.mkdir(parents=True,exist_ok=True)
    if (WORK/'PROTOCOL.json').exists():raise FileExistsError('Existing protocol; do not overwrite')
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=True
    b.tensors=e.recovery.slim_tensors;b.load_model=load_model;b.set_training=set_training;e.update=update
    assert b.digest(b.PARENT)==b.PARENT_SHA and b.digest(b.OLD/'manifest.json')==b.MANIFEST_SHA
    e.status('preparing_protected_state')
    rows=json.loads((b.OLD/'manifest.json').read_text(encoding='utf-8'));train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='validation']
    monitor=b.old.expand_validation([r for r in val if r['dataset']!='sn7'],24)+b.old.expand_validation([r for r in val if r['dataset']=='sn7'])
    reference=json.loads((ROOT/'work/temporal_continuation_20261126_v7/PARENT_MONITOR.json').read_text(encoding='utf-8'))
    pools=e.pools_for(train)
    files=[Path(__file__),ROOT/'research/temporal_tracking/event_balance_20261126/train.py',ROOT/'research/temporal_tracking/continuation_20261126/train.py',ROOT/'research/temporal_tracking/continuation_20261126/recover.py',ROOT/'research/temporal_tracking/overnight_20261125/train.py',ROOT/'src/urban_monitor/change/models/siamese_unet.py',ROOT/'src/urban_monitor/change/models/temporal_scan.py']
    hashes={}
    for path in files:
        target=WORK/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target);hashes[str(path.relative_to(ROOT))]=b.digest(path)
    b.SAVE(WORK/'PROTOCOL.json',dict(args=vars(args)|{'output':str(WORK)},seed=e.SEED,parent_sha256=b.PARENT_SHA,manifest_sha256=b.MANIFEST_SHA,source_hashes=hashes,
        arms=['isolated_state','staged_anchored'],freeze='entire base encoder/decoder and binary head; base always eval',
        trainable='single-date semantic FPN/presence/semantic/stable; staged arm enables new/dem heads after2*steps updates',
        loss='old supervised loss + .25 balanced state +2 directional teacher logit MSE on source-valid direction pixels',
        selection='unchanged event-balance gates and fixed .5 thresholds; epoch0 fallback',
        exposure='identical event-balanced source/crop plan in both arms;6x128 batch2 each',
        limitations=['no new multi-date architecture','source directions are not certified physical events','historical parent exposure','validation used for selection; no independent city acceptance'],test_images_read=0,production_qualified=False))
    smoke(train,pools)
    for arm in ('isolated_state','staged_anchored'):
        ARM=arm;e.train_arm(arm,.25,train,pools,monitor,reference,args)
    e.status('full_validation');results={}
    for arm in ('isolated_state','staged_anchored'):
        ARM=arm;model=load_model();payload=torch.load(WORK/arm/'best.pth',map_location='cpu',weights_only=False);model.load_state_dict(payload['model']);epoch=payload['epoch'];del payload
        results[arm]=dict(selected_epoch=epoch,sha256=b.digest(WORK/arm/'best.pth'),validation=b.evaluate(model,b.old.expand_validation(val)))
        b.SAVE(WORK/'RESULTS.json',results);del model;e.recovery.release()
    columns=['s2looking/cd','second/new','second/dem','bandon/cd','sn7/stable','sn7/new','sn7/dem']
    text='<meta charset="utf-8"><h1>状态分支隔离与分阶段训练</h1><p>内部验证集内选结果；不是独立城市精度。epoch0表示保留父模型。</p><table border="1"><tr><th>组别</th><th>入选轮次</th>'+''.join('<th>'+k+' F1</th>' for k in columns)+'</tr>'
    for arm,r in results.items():text+='<tr><td>'+arm+'</td><td>'+str(r['selected_epoch'])+'</td>'+''.join('<td>%.4f</td>'%r['validation'][k]['f1'] for k in columns)+'</tr>'
    text+='</table><p>完整指标、分母及每轮拒绝原因见RESULTS.json和history.json。原始资产及城市生产模型未替换。</p>'
    (WORK/'report/训练报告.html').write_text(text,encoding='utf-8')
    e.status('complete',report=str(WORK/'report/训练报告.html'),production_qualified=False)


if __name__=='__main__':
    try:main()
    except Exception:
        e.status('failed',traceback=traceback.format_exc());raise
