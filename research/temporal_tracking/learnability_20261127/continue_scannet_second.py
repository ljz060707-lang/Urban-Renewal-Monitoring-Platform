"""Fixed-budget duration continuation; no changes to the SCanNet pilot objective."""
import argparse
import hashlib
import json
import os
import pathlib
import time
import traceback
import torch
import train_scannet_second as run

SOURCE=run.ROOT/'work/temporal_scannet_second_20261128_v1'
OUT=run.ROOT/'work/temporal_scannet_duration_20261128_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    audit=json.loads((SOURCE/'audit/RESULTS.json').read_text(encoding='utf-8'))
    assert audit['complete'] and audit['full_validation_replay_exact']
    assert sha(SOURCE/'last.pth')==audit['checkpoint_sha256']
    original=json.loads((SOURCE/'PROTOCOL.json').read_text(encoding='utf-8'))
    assert sha(pathlib.Path(run.__file__))==original['trainer_sha256']
    train,val=run.setup(); exposures=run.schedule(train,6000)
    assert original['exposures']==[dict(id=r['id'],cache=r['cache'],y=y,x=x) for r,y,x in exposures[:2000]]
    model,opt=run.model_optimizer()
    assert run.restore(SOURCE/'last.pth',model,opt)==1000
    OUT.mkdir(exist_ok=True)
    if args.check:
        items=exposures[2000:2002]
        loss=run.update(model,opt,items)
        expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        run.restore(SOURCE/'last.pth',model,opt)
        repeated=run.update(model,opt,items)
        assert loss==repeated
        assert all(torch.equal(v,model.state_dict()[k].cpu()) for k,v in expected.items())
        run.write(OUT/'CONTINUATION_CHECK.json',dict(complete=True,step1001_replayed_exact=True,
            source_sha256=audit['checkpoint_sha256'],loss=loss,source_exposure_prefix_exact=True))
        print('Step1001 exact continuation check passed',flush=True)
        return
    check=json.loads((OUT/'CONTINUATION_CHECK.json').read_text(encoding='utf-8'))
    assert check['step1001_replayed_exact'] and check['source_sha256']==audit['checkpoint_sha256']
    assert not (OUT/'COMPLETE.json').exists()
    protocol=dict(start=1000,end=6000,source_sha256=audit['checkpoint_sha256'],
        source_protocol_sha256=sha(SOURCE/'PROTOCOL.json'),base_trainer_sha256=sha(pathlib.Path(run.__file__)),
        continuation_sha256=sha(pathlib.Path(__file__)),only_training_duration_changes=True,
        lr=1e-4,batch_size=2,crop=256,all_parameters_trainable=True,
        exposures=[dict(id=r['id'],cache=r['cache'],y=y,x=x) for r,y,x in exposures[2000:]])
    if (OUT/'PROTOCOL.json').exists():
        assert json.loads((OUT/'PROTOCOL.json').read_text(encoding='utf-8'))==protocol
    else: run.write(OUT/'PROTOCOL.json',protocol)
    initial=json.loads((SOURCE/'validation_1000.json').read_text(encoding='utf-8'))
    run.write(OUT/'validation_1000.json',initial)
    step=run.restore(OUT/'last.pth',model,opt) if (OUT/'last.pth').exists() else 1000
    for i in range(step,6000):
        loss=run.update(model,opt,exposures[2*i:2*i+2])
        if (i+1)%25==0:
            run.write(OUT/'STATUS.json',dict(stage='training',step=i+1,end=6000,loss=loss,pid=os.getpid(),time=time.time()))
            print(f'step={i+1} loss={loss:.6f}',flush=True)
        if (i+1)%250==0:
            run.save(OUT/'last.pth',model,opt,i+1)
        if (i+1)%1000==0:
            run.save(OUT/f'step_{i+1}.pth',model,opt,i+1)
            run.write(OUT/'STATUS.json',dict(stage='validation',step=i+1,end=6000,pid=os.getpid(),time=time.time()))
            run.write(OUT/f'validation_{i+1}.json',run.evaluate(model,val))
    run.write(OUT/'COMPLETE.json',dict(complete=True,step=6000,production_weights_replaced=False))
    run.write(OUT/'STATUS.json',dict(stage='complete',step=6000,end=6000,pid=os.getpid(),time=time.time()))


if __name__=='__main__':
    try:
        main()
    except Exception:
        OUT.mkdir(exist_ok=True)
        run.write(OUT/'FAILURE.json',dict(time=time.time(),traceback=traceback.format_exc()))
        raise
