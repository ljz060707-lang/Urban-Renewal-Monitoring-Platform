"""TRAIN-only memorization diagnostic; never a model-selection experiment."""
import json
import traceback
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
import train_native_presence_encoder_v2 as run

import native_presence_detail as detail
OUT=run.m.ROOT/'work/temporal_presence_subset_detail_20261129_v1'


def choose(records,train):
    chosen=[];aois=set()
    for i,r in enumerate(records):
        if r['receipt']['aoi'] in aois:continue
        d=train[i]
        if int(((d['dem']>0)&(d['dv']>0)).sum())<3:continue
        if int((d['stable']>0).sum())<256:continue
        chosen.append(i);aois.add(r['receipt']['aoi'])
        if len(chosen)==4:return chosen
    raise ValueError('Not enough distinct TRAIN AOIs with both supervision types')


@torch.no_grad()
def panel(model,samples,path):
    model.eval();canvas=Image.new('RGB',(256*4,280*len(samples)),'white');draw=ImageDraw.Draw(canvas)
    for i,d in enumerate(samples):
        x=d['a'][None].cuda()
        with torch.autocast('cuda'):p=(model(x)[0]>=0).cpu().numpy()
        rgb=(d['a'].permute(1,2,0).numpy()*255).round().astype('uint8')
        g=d['presence1'].numpy()==1;known=d['presence1'].numpy()!=255
        mask=np.zeros_like(rgb);mask[g]=[255,255,255];mask[~known]=[80,80,80]
        errors=np.zeros_like(rgb);errors[p&g&known]=[70,170,70];errors[p&~g&known]=[255,80,40];errors[~p&g&known]=[70,110,255]
        overlay=rgb.copy();overlay[g]=(.4*rgb[g]+.6*np.array([255,210,0])).astype('uint8')
        for j,(im,title) in enumerate([(rgb,'RGB'),(overlay,'GT overlay'),(mask,'GT'),(errors,'TP green FP red FN blue')]):
            canvas.paste(Image.fromarray(im),(j*256,i*280+24));draw.text((j*256+4,i*280+4),title,fill='black')
    canvas.save(path)


def main():
    OUT.mkdir(exist_ok=False)
    records,train,_=run.setup();indices=choose(records,train);samples=[train[k] for k in indices]
    model,parent=detail.build(True)
    sample=run.m.b.to_device(torch.utils.data.default_collate(samples[:2]))
    parent.eval()
    with torch.no_grad(),torch.autocast('cuda'):
        original=parent(sample['a'],sample['b'])
        for image,key in [('a','presence1'),('b','presence2')]:
            assert torch.equal(model(sample[image]),original[key])
    del parent
    initial=run.evaluate(model,samples);panel(model,samples,OUT/'initial.png')
    run.m.save(OUT/'PROTOCOL.json',dict(indices=indices,records=[records[k] for k in indices],updates=800,
        lr=3e-4,source_sha256=run.m.b.digest(run.prior.SOURCE),trainer_sha256=run.m.b.digest(Path(__file__)),
        detail_source_sha256=run.m.b.digest(Path(detail.__file__)),purpose='TRAIN-only fit diagnostic; no validation selection or production claim',bn_frozen=True))
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    scaler=torch.cuda.amp.GradScaler(init_scale=512.);history=[];retries=0
    for step in range(1,801):
        ids=[(2*(step-1)+j)%len(samples) for j in range(2)]
        d=run.m.b.to_device(torch.utils.data.default_collate([samples[k] for k in ids]))
        r=run.update(model,opt,scaler,d);retries+=int(r['fp32_retry'])
        if step%100==0:
            scores=run.evaluate(model,samples);history.append(dict(step=step,loss=r['loss'],evaluation=scores))
            run.m.status(OUT,'fitting',step=step,end=800,presence_f1=[scores['metrics'][k]['f1'] for k in ('presence1','presence2')],fp32_retries=retries)
    final=run.evaluate(model,samples);panel(model,samples,OUT/'final.png')
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),step=800),OUT/'last.pth')
    state=torch.load(OUT/'last.pth',map_location='cpu');model.load_state_dict(state['model'])
    assert run.evaluate(model,samples)==final
    run.m.save(OUT/'RESULTS.json',dict(complete=True,initial=initial,final=final,history=history,
        fit_gate_passed=all(final['metrics'][k]['f1']>=.95 for k in ('presence1','presence2')),
        fp32_retries=retries,checkpoint_replay_exact=True,scope='Four TRAIN windows only; not generalization'))
    run.m.status(OUT,'complete')


if __name__=='__main__':
    try:main()
    except Exception:
        OUT.mkdir(exist_ok=True);run.m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));raise
