"""Matched repeated-view versus reversed-view training for directional confusion."""
from pathlib import Path
import argparse,importlib.util,json,shutil,time,traceback
import torch

spec=importlib.util.spec_from_file_location('runner',Path(__file__).with_name('train_joint_state.py'))
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
m=r.m
BaseModel=r.j.JointStateModel
base_objective=r.j.objective
SWAP={'a':'b','b':'a','presence1':'presence2','presence2':'presence1',
      'sem1':'sem2','sem2':'sem1','new':'dem','dem':'new'}


def paired_data(data,reverse):
    result={}
    for key,value in data.items():
        other=data[SWAP.get(key,key)] if reverse else value
        if isinstance(value,torch.Tensor):result[key]=torch.cat([value,other],dim=0)
        elif isinstance(value,list):result[key]=value+other
        else:result[key]=value
    return result


class PairedModel(BaseModel):
    def __init__(self,student,arm):
        if arm not in ('repeat_control','reverse_pairs'):raise ValueError(arm)
        super().__init__(student,'ordered_single');self.pair_arm=arm

    def forward(self,first,second):
        if self.training and torch.is_grad_enabled():
            reverse=self.pair_arm=='reverse_pairs'
            a=torch.cat([first,second if reverse else first],dim=0)
            b=torch.cat([second,first if reverse else second],dim=0)
            out=super().forward(a,b);out['paired_reverse']=reverse;return out
        return super().forward(first,second)


def paired_objective(out,data,weights):
    return base_objective(out,paired_data(data,out['paired_reverse']),weights)


def check_pairs(sample):
    original=torch.utils.data.default_collate([sample])
    paired=paired_data(original,True)
    for key,value in original.items():
        if isinstance(value,torch.Tensor):
            torch.testing.assert_close(paired[key][:1],value)
            torch.testing.assert_close(paired[key][1:],original[SWAP.get(key,key)])
    first,valid=r.j.targets(original);all_labels,all_valid=r.j.targets(paired)
    mapping=first.new_tensor([0,2,1,3])
    torch.testing.assert_close(all_labels[1:],mapping[first]);torch.testing.assert_close(all_valid[1:],valid)
    return dict(passed=True,checks=['all tensor fields paired correctly','four-state reversal permutation',
        'known and valid masks preserved','stable and CD kept unchanged'],source_sha256=m.b.digest(Path(__file__)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    stem='temporal_reversal_smoke_20261128_v1' if args.smoke else 'temporal_reversal_20261128_v1'
    work=m.ROOT/'work'/stem;work.mkdir(exist_ok=False)
    try:
        if time.time()>=r.CUTOFF-1800:raise RuntimeError('Insufficient time before cutoff')
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA and m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        if not args.smoke:
            assert json.loads((m.ROOT/'work/temporal_reversal_smoke_20261128_v1/STATUS.json').read_text('utf8'))['stage']=='complete'
        records=json.loads(r.PREP.read_text('utf8'))
        for item in records:
            assert item['row']['split']=='train' and item['row']['dataset']=='sn7'
            assert m.b.digest(item['row']['cache'])==item['receipt']['cache_sha256']
        samples=r.x.FixedWindows([(v['row'],v['receipt']) for v in (records[:4] if args.smoke else records)])
        checks=[check_pairs(samples[k]) for k in range(4)]
        m.save(work/'PAIR_CHECKS.json',checks)
        protocol=json.loads((m.ROOT/'work/temporal_joint_state_20261128_v1/PROTOCOL.json').read_text('utf8'))
        weights=torch.tensor(protocol['class_weights'],device='cuda');steps=2 if args.smoke else 500
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        vals=m.b.old.expand_validation([v for v in rows if v['dataset']=='sn7' and v['split']=='validation'])
        if args.smoke:vals=vals[:4]
        val=torch.utils.data.DataLoader(m.b.Pairs(vals),batch_size=2,num_workers=0)
        m.save(work/'PROTOCOL.json',dict(smoke=args.smoke,arms=['repeat_control','reverse_pairs'],steps_per_arm=steps,
            train_windows=len(samples),validation_windows=len(vals),base_batch=2,effective_view_batch=4,seed=m.SEED,lr=3e-4,
            source_parent=m.a.PARENT_SHA,manifest_sha256=m.b.MANIFEST_SHA,windows_sha256=m.b.digest(r.PREP),
            same_as_joint_state='fresh ordered_single head, frozen parent, fixed window order, optimizer, weights and loss',
            variable='second half of each batch repeats AB or reverses BA with corresponding labels',
            exposure='both arms have four views per update; compared with prior experiment both double views and share Dice across4 views',
            class_weights=weights.tolist(),reversal=['a/b','presence1/2','sem1/2','new/dem'],unchanged=['stable','cd','valid','dv','sv'],
            test_images_read=0,evaluation_images_read=0,promotion_allowed=False,cutoff_unix=r.CUTOFF))
        names=json.loads((m.ROOT/'work/temporal_joint_state_20261128_v1/SOURCE_RECEIPT.json').read_text('utf8'))
        paths={m.ROOT/name for name in names}|{Path(__file__)};receipt={}
        for path in paths:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dst);receipt[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',receipt)
        r.j.JointStateModel=PairedModel;r.j.objective=paired_objective
        for arm in ('repeat_control','reverse_pairs'):r.train(work,arm,samples,val,weights,steps)
        m.status(work,'complete',total_updates=steps*2,production_qualified=False)
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise


if __name__=='__main__':main()
