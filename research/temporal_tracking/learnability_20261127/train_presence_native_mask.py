"""Matched intervention: use the native known-label mask for presence only."""
from pathlib import Path
import argparse,importlib.util,json,shutil,time,traceback
import torch

spec=importlib.util.spec_from_file_location('features',Path(__file__).with_name('train_presence_features.py'))
t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
m=t.m

def objective(out,data,weights):
    if out['paired']:data=t.p.paired_data(data,True)
    state=t.r.j.objective(out,data,weights)
    losses=[]
    for key in ('presence1','presence2'):
        known=(data[key]==0)|(data[key]==1)
        losses.append(m.b.old.binary_loss(out[key],(data[key]==1).float(),known))
    return state+.5*torch.stack(losses).mean()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    work=m.ROOT/'work'/('temporal_presence_native_mask_smoke_20261128_v1' if args.smoke else 'temporal_presence_native_mask_20261128_v1')
    work.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        assert time.time()<t.r.CUTOFF-1800
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA and m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        if not args.smoke:
            assert json.loads((m.ROOT/'work/temporal_presence_native_mask_smoke_20261128_v1/STATUS.json').read_text('utf8'))['stage']=='complete'
        records=json.loads(t.PREP.read_text('utf8'))
        for v in records:
            assert v['row']['dataset']=='sn7' and v['row']['split']=='train'
            assert m.b.digest(v['row']['cache'])==v['receipt']['cache_sha256']
        samples=t.r.x.FixedWindows([(v['row'],v['receipt']) for v in (records[:4] if args.smoke else records)])
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        vals=m.b.old.expand_validation([v for v in rows if v['dataset']=='sn7' and v['split']=='validation'])
        if args.smoke:vals=vals[:4]
        val=torch.utils.data.DataLoader(m.b.Pairs(vals),batch_size=2,num_workers=0)
        weights=torch.load(t.HEAD_SOURCE,map_location='cpu',weights_only=False)['class_weights'].cuda()
        # Known boundary pixels must contribute; unavailable labels must not.
        z=torch.zeros(3,device='cuda',requires_grad=True)
        gt=torch.tensor([1,0,255],device='cuda');known=(gt==0)|(gt==1)
        m.b.old.binary_loss(z,(gt==1).float(),known).backward()
        assert z.grad[0]!=0 and z.grad[1]!=0 and z.grad[2]==0
        m.save(work/'MASK_CHECK.json',dict(known_gradients_nonzero=True,unknown_gradient_zero=True))
        m.save(work/'PROTOCOL.json',dict(control='work/temporal_presence_features_20261128_v1/trainable_fpn',
            intervention='presence supervision known GT {0,1} without direction-valid intersection',
            unchanged='initialization, TRAIN1024, paired order, fresh optimizer, lr1e-4, weights, four-state masks/loss, evaluation masks and threshold',
            updates=2 if args.smoke else 1000,seed=m.SEED,gt_changed=False,
            head_source_sha256=m.b.digest(t.HEAD_SOURCE),parent_sha256=m.a.PARENT_SHA,
            windows_sha256=m.b.digest(t.PREP),test_images_read=0,evaluation_images_read=0,promotion_allowed=False,
            evaluation_note='presence pixel metrics retain prior interior-only mask for matched comparison; temporal chain metrics retain full stable mask'))
        receipt=json.loads((m.ROOT/'work/temporal_presence_features_20261128_v1/SOURCE_RECEIPT.json').read_text('utf8'))
        for path in [m.ROOT/k for k in receipt]+[Path(__file__)]:
            rel=path.relative_to(m.ROOT);dst=work/'source'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,dst);receipt[str(rel)]=m.b.digest(path)
        m.save(work/'SOURCE_RECEIPT.json',receipt)
        t.objective=objective
        t.train(work,'trainable_fpn',samples,val,weights,2 if args.smoke else 1000)
        m.status(work,'complete',production_qualified=False)
    except Exception:
        m.save(work/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(work,'failed');raise

if __name__=='__main__':main()
