"""TRAIN-only final-checkpoint loss-gradient attribution, without optimizer updates."""
from pathlib import Path
import collections,importlib.util,json
import numpy as np
import torch
from torch.nn import functional as F

spec=importlib.util.spec_from_file_location('runner',Path(__file__).with_name('train_joint_state.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
m=r.m
OUT=m.ROOT/'work/temporal_joint_gradient_audit_20261128_v1'
SOURCE=m.ROOT/'work/temporal_joint_state_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);torch.set_num_threads(2);torch.backends.cudnn.enabled=False
    records=json.loads(r.PREP.read_text('utf8'))
    assert all(v['row']['split']=='train' for v in records)
    samples=r.x.FixedWindows([(v['row'],v['receipt']) for v in records])
    loader=torch.utils.data.DataLoader(samples,batch_size=2,shuffle=False,num_workers=0)
    protocol=json.loads((SOURCE/'PROTOCOL.json').read_text('utf8'))
    weights=torch.tensor(protocol['class_weights'],device='cuda')
    support=np.array(protocol['class_counts']);mass=support*np.array(protocol['class_weights'])
    m.save(OUT/'PROTOCOL.json',dict(windows_sha256=m.b.digest(r.PREP),scope='all256 TRAIN windows; no validation images or optimizer steps',
        source_sha256=m.b.digest(Path(__file__)),class_counts=support.tolist(),class_weights=weights.tolist(),
        weighted_ce_label_mass_fraction=(mass/mass.sum()).tolist(),
        caveat='final-checkpoint logit gradients under fixed batch2 ordering; not accumulated optimizer gradients or causal proof'))
    results={}
    for arm in ('change_only','ordered_single'):
        path=SOURCE/arm/'last.pth';ck=torch.load(path,map_location='cpu',weights_only=False)
        model=r.j.JointStateModel(m.load_parent(),arm).cuda().eval();model.head.load_state_dict(ck['head'])
        del ck
        count=np.zeros(4,np.int64);confusion=np.zeros((4,4),np.int64);prob_sum=np.zeros(4)
        grad={key:np.zeros(4) for key in ('weighted_ce','dice','total')}
        losses=collections.Counter()
        for index,batch in enumerate(loader):
            data=m.b.to_device(batch)
            with torch.no_grad(),torch.autocast('cuda'):
                raw=model(data['a'],data['b'])['state_logits']
            logits=raw.detach().float().requires_grad_(True);target,valid=r.j.targets(data)
            probs=logits.softmax(1);pred=probs.argmax(1)
            ce_map=F.cross_entropy(logits,target,weight=weights,reduction='none')
            ce=ce_map[valid].sum()/weights[target][valid].sum().clamp_min(1)
            total=r.j.objective(r.j.outputs(logits),data,weights);dice=total-ce
            for name,loss in [('weighted_ce',ce),('dice',dice),('total',total)]:
                g=torch.autograd.grad(loss,logits,retain_graph=True)[0].abs().sum(1)
                for state in range(4):grad[name][state]+=float(g[(target==state)&valid].sum())
                losses[name]+=float(loss.detach())
            for state in range(4):
                mask=(target==state)&valid;count[state]+=int(mask.sum())
                prob_sum[state]+=float(probs[:,state][mask].sum())
                for predicted in range(4):confusion[state,predicted]+=int((mask&(pred==predicted)).sum())
            if (index+1)%32==0:
                m.save(OUT/'STATUS.json',dict(stage='running',arm=arm,batches=index+1,total_batches=len(loader)))
                print('GRADIENT_AUDIT',arm,index+1,flush=True)
        results[arm]=dict(checkpoint_sha256=m.b.digest(path),class_counts=count.tolist(),
            argmax_confusion_rows_gt_cols_prediction=confusion.tolist(),mean_true_class_probability=(prob_sum/np.maximum(count,1)).tolist(),
            absolute_logit_gradient_mass={k:v.tolist() for k,v in grad.items()},
            absolute_logit_gradient_fraction={k:(v/max(v.sum(),1e-12)).tolist() for k,v in grad.items()},
            mean_loss={k:v/len(loader) for k,v in losses.items()})
        m.save(OUT/(arm+'.json'),results[arm])
        del model;m.e.recovery.release()
    m.save(OUT/'RESULTS.json',dict(complete=True,states=['background','new','dem','stable'],arms=results))
    m.save(OUT/'STATUS.json',dict(stage='complete',optimizer_updates=0))


if __name__=='__main__':main()
