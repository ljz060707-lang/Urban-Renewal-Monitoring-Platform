"""Predeclared TRAIN-class-weight correction; no validation threshold search."""
from pathlib import Path
import collections,importlib.util,json,traceback
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('runner',Path(__file__).with_name('train_joint_state.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
m=r.m
OUT=m.ROOT/'work/temporal_prior_correction_audit_20261128_v1'
SOURCES={
    'paired500':m.ROOT/'work/temporal_reversal_20261128_v1/reverse_pairs',
    'expanded2500':m.ROOT/'work/temporal_reversal_1024_20261128_v1',
}


def correction(logits,weights):
    return logits.float()-weights.to(logits.device).float().log()[None,:,None,None]


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA and m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        # Algebra check with synthetic known natural class probabilities.
        natural=torch.tensor([.8,.02,.03,.15])[None,:,None,None]
        weights=torch.tensor([1.,20.,20.,5.8])
        weighted=(natural*weights[None,:,None,None]);weighted=weighted/weighted.sum(1,keepdim=True)
        torch.testing.assert_close(correction(weighted.log(),weights).softmax(1),natural)
        m.save(OUT/'PROTOCOL.json',dict(checkpoints={k:str(v/'last.pth') for k,v in SOURCES.items()},
            rule='logits minus log(TRAIN class weights), then softmax; no fitted parameter',threshold=.5,
            caveat='inverse weighted-CE posterior heuristic; Dice in training means exact calibration is not guaranteed',
            validation='all SN7 internal validation, same task masks',source_sha256=m.b.digest(Path(__file__)),
            synthetic_algebra_check=True,optimizer_updates=0,test_images_read=0,evaluation_images_read=0,promotion_allowed=False))
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        val=m.b.old.expand_validation([v for v in rows if v['dataset']=='sn7' and v['split']=='validation'])
        loader=torch.utils.data.DataLoader(m.b.Pairs(val),batch_size=2,num_workers=0)
        results={}
        for label,folder in SOURCES.items():
            ck=torch.load(folder/'last.pth',map_location='cpu',weights_only=False)
            model=r.j.JointStateModel(m.load_parent(),'ordered_single').cuda().eval();model.head.load_state_dict(ck['head'])
            weights=ck['class_weights'].cuda();del ck
            counts={name:collections.defaultdict(lambda:np.zeros(4,np.int64)) for name in ('raw','corrected')}
            for batch_index,batch in enumerate(loader):
                data=m.b.to_device(batch)
                with torch.autocast('cuda'):raw=model(data['a'],data['b'])['state_logits']
                for name,logits in [('raw',raw.float()),('corrected',correction(raw,weights))]:
                    out=r.j.outputs(logits)
                    for task,mask in [('new','dv'),('dem','dv'),('stable','sv')]:
                        pred=out[task].sigmoid()>=.5;target=data[task]>0;valid=data[mask]>0
                        for k,identity in enumerate(batch['id']):
                            c=np.array([int((pred[k]&target[k]&valid[k]).sum()),int((pred[k]&~target[k]&valid[k]).sum()),
                                int((~pred[k]&target[k]&valid[k]).sum()),int((~pred[k]&~target[k]&valid[k]).sum())])
                            for key in ['sn7/'+task,'aoi/'+identity.rsplit('_',6)[0]+'/'+task]:counts[name][key]+=c
                    event=(out['new'].sigmoid()>=.5)|(out['dem'].sigmoid()>=.5)
                    stable=(data['stable']>0)&(data['sv']>0)
                    counts[name]['sn7/stable_event_false_alarm']+=np.array([0,int((event&stable).sum()),0,int((~event&stable).sum())])
                if (batch_index+1)%64==0:
                    m.status(OUT,'auditing_prior_correction',checkpoint=label,batches=batch_index+1,total_batches=len(loader))
                    print('PRIOR_AUDIT',label,batch_index+1,flush=True)
            metrics={name:{k:m.b.old.scores(v) for k,v in c.items()} for name,c in counts.items()}
            original=json.loads((folder/'RESULTS.json').read_text('utf8'))['final']['validation']['metrics']
            assert metrics['raw']==original,'Original metric replay mismatch'
            results[label]=dict(checkpoint_sha256=m.b.digest(folder/'last.pth'),class_weights=weights.tolist(),
                raw_replay_matches=True,metrics=metrics,batches=len(loader))
            m.save(OUT/(label+'.json'),results[label])
            del model;m.e.recovery.release()
        m.save(OUT/'RESULTS.json',dict(complete=True,checkpoints=results,promotion_allowed=False))
        m.status(OUT,'complete',optimizer_updates=0,production_qualified=False)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
