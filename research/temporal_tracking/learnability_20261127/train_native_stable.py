"""Controlled stable supervision on its original sv mask; no new labels."""
from pathlib import Path
import argparse,importlib.util,json,shutil,time,traceback
import torch

spec=importlib.util.spec_from_file_location('native',Path(__file__).with_name('train_presence_native_mask.py'))
n=importlib.util.module_from_spec(spec);spec.loader.exec_module(n)
t,m=n.t,n.m

def objective(out,data,weights):
    loss=n.objective(out,data,weights)
    if out['paired']:data=t.p.paired_data(data,True)
    known=(data['sv']>0)&((data['stable']==0)|(data['stable']==1))
    return loss+.5*m.b.old.binary_loss(out['stable'],(data['stable']==1).float(),known)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    work=m.ROOT/'work'/('temporal_native_stable_smoke_20261128_v1' if args.smoke else 'temporal_native_stable_20261128_v1')
    work.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;m.b.tensors=m.e.recovery.slim_tensors
        assert time.time()<t.r.CUTOFF-1800
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA and m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
        if not args.smoke:
            assert json.loads((m.ROOT/'work/temporal_native_stable_smoke_20261128_v1/STATUS.json').read_text('utf8'))['stage']=='complete'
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
        # Stable categorical log-odds must propagate gradient across the four states.
        z=torch.zeros(1,4,1,3,device='cuda',requires_grad=True)
        targets=torch.tensor([[[1,0,1]]],device='cuda');mask=torch.tensor([[[1,1,0]]],device='cuda')
        m.b.old.binary_loss(t.r.j.outputs(z)['stable'],targets,mask).backward()
        assert bool((z.grad[:,:,:,0].abs()>0).all()) and bool((z.grad[:,:,:,1].abs()>0).all())
        assert bool((z.grad[:,:,:,2]==0).all())
        m.save(work/'MASK_CHECK.json',dict(stable_and_nonstable_gradients_nonzero=True,invalid_gradient_zero=True))
        m.save(work/'PROTOCOL.json',dict(control='work/temporal_presence_native_mask_20261128_v1/trainable_fpn',
            intervention='add0.5 original BCE(pos_weight2)+Dice on categorical stable output and original sv mask',
            unchanged='initialization, TRAIN1024, paired order, fresh AdamW, lr1e-4, four-state loss/mask, native presence loss, evaluation and threshold',
            updates=2 if args.smoke else 1000,seed=m.SEED,gt_changed=False,
            head_source_sha256=m.b.digest(t.HEAD_SOURCE),parent_sha256=m.a.PARENT_SHA,
            windows_sha256=m.b.digest(t.PREP),test_images_read=0,evaluation_images_read=0,promotion_allowed=False,
            rationale='Stable is directly observed on sv even where directional transition labels are excluded. Retain direction ambiguity mask; supervise stable-vs-other only there.'))
        receipt=json.loads((m.ROOT/'work/temporal_presence_native_mask_20261128_v1/SOURCE_RECEIPT.json').read_text('utf8'))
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
