"""Same-pixel TRAIN context diagnostic, no rescaling or optimizer updates."""
import collections
import json
import shutil
import traceback
import numpy as np
import torch
from torch.nn import functional as F
import train_duration_control as run

m=run.m
OUT=m.ROOT/'work/temporal_train_context_phase_20261128_v1'


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m);shutil.copy2(__file__,OUT/'source.py')
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        m.b.tensors=m.e.recovery.slim_tensors
        records=json.loads(run.t.PREP.read_text('utf8'))
        groups=collections.defaultdict(list)
        for i,r in enumerate(records):
            assert r['row']['split']=='train';groups[r['receipt']['aoi']].append((i,r))
        selected=[sorted(v,key=lambda ir:(-ir[1]['receipt']['valid_event_pixels']['dem'],ir[0]))[0] for _,v in sorted(groups.items())]
        assert len(selected)==32
        m.save(OUT/'PROTOCOL.json',dict(selection='One largest valid-demolition crop per TRAIN AOI; tie original index. Diagnostic enrichment, not prevalence or validation.',windows=32,
            comparison='Original256 crop versus same pixels in native full cache context. No image resize; reflect-pad bottom/right to multiple32 when necessary, padding separately recorded. Third arm adds top/left reflection so original crop origin aligns modulo32; this also changes outer padding and does not isolate context perfectly.',
            checkpoint=str(run.SOURCE/'last.pth'),checkpoint_sha256=m.b.digest(run.SOURCE/'last.pth'),optimizer_updates=0,validation_images_read=0,test_images_read=0))
        model,opt,scaler=run.restore();del opt,scaler;model.eval();before=m.tensor_digest(model)
        rows=[];totals=collections.defaultdict(lambda:np.zeros(4,np.int64))
        for index,(original,r) in enumerate(selected):
            row,receipt=r['row'],r['receipt'];path=row['cache'];digest=m.b.digest(path)
            assert digest==receipt['cache_sha256']
            arrays=m.b.load_arrays(row);y,x=receipt['y'],receipt['x']
            crops={k:v[y:y+256,x:x+256] for k,v in arrays.items()}
            d=m.b.to_device(torch.utils.data.default_collate([m.e.recovery.slim_tensors(crops,row)]))
            full=m.b.to_device(torch.utils.data.default_collate([m.e.recovery.slim_tensors(arrays,row)]))
            h,w=full['a'].shape[-2:];ph,pw=(-h)%32,(-w)%32
            for key in ['a','b']:
                assert torch.equal(d[key],full[key][...,y:y+256,x:x+256])
                full[key]=F.pad(full[key],(0,pw,0,ph),mode='reflect')
            top,left=(-y)%32,(-x)%32
            aligned={}
            for key in ['a','b']:
                native=full[key][...,:h,:w]
                aligned[key]=F.pad(native,(left,(-(w+left))%32,top,(-(h+top))%32),mode='reflect')
                assert torch.equal(d[key],aligned[key][...,y+top:y+top+256,x+left:x+left+256])
            assert (y+top)%32==0 and (x+left)%32==0
            with torch.autocast('cuda'):
                small=model(d['a'],d['b']);large=model(full['a'],full['b'])
                phased=model(aligned['a'],aligned['b'])
            metrics={}
            for arm,out in [('crop256',small),('context',large),('aligned_context',phased)]:
                metrics[arm]={}
                for task,maskname in [('new','dv'),('dem','dv'),('stable','sv')]:
                    yy,xx=(y+top,x+left) if arm=='aligned_context' else (y,x)
                    logits=out[task] if arm=='crop256' else out[task][...,yy:yy+256,xx:xx+256]
                    assert logits.shape==d[task].shape
                    p=logits.float().sigmoid()>=.5;g=d[task]>0;v=d[maskname]>0
                    counts=np.array([int((p&g&v).sum()),int((p&~g&v).sum()),int((~p&g&v).sum()),int((~p&~g&v).sum())])
                    totals[arm+'/'+task]+=counts;metrics[arm][task]=m.b.old.scores(counts)
            for task in ['new','dem','stable']:
                assert metrics['crop256'][task]['support']==metrics['context'][task]['support']
                assert metrics['crop256'][task]['pixels']==metrics['context'][task]['pixels']
            assert m.b.digest(path)==digest
            rows.append(dict(index=original,aoi=receipt['aoi'],id=row['id'],y=y,x=x,source_shape=[h,w],reflect_padding=[ph,pw],phase_padding_top_left=[top,left],metrics=metrics))
            m.status(OUT,'context_diagnostic',completed=index+1,total=32)
        assert m.tensor_digest(model)==before
        assert m.b.digest(run.SOURCE/'last.pth')==json.loads((OUT/'PROTOCOL.json').read_text('utf8'))['checkpoint_sha256']
        m.save(OUT/'RESULTS.json',dict(complete=True,rows=rows,metrics={k:m.b.old.scores(v) for k,v in totals.items()},model_unchanged=True,same_target_pixels=True,production_qualified=False))
        m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));raise


if __name__=='__main__':main()
