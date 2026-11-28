"""Full internal SECOND validation for frozen parent and SN7 source candidate."""
import collections
import json
import shutil
import traceback
import numpy as np
import torch
import train_event_zoom as z
import retry_json_write as safe_json

e,t,m=z.e,z.t,z.m
OUT=m.ROOT/'work/temporal_second_full_baseline_20261128_v1'


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False);safe_json.install(m)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        m.b.tensors=m.e.recovery.slim_tensors
        model,opt,scaler=z.restore();del opt,scaler;model.eval()
        source=z.SOURCE/'frozen/last.pth';source_hash=m.b.digest(source)
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        selected=[r for r in rows if r['dataset']=='second' and r['split']=='validation']
        windows=m.b.old.expand_validation(selected)
        loader=torch.utils.data.DataLoader(m.b.Pairs(windows),batch_size=2,num_workers=0)
        m.save(OUT/'PROTOCOL.json',dict(validation_records=len(selected),validation_windows=len(windows),source_checkpoint=str(source),
            source_sha256=source_hash,parent_sha256=m.a.PARENT_SHA,threshold=.5,mask='original valid & dv',
            test_images_read=0,training_updates=0,production_qualified=False))
        counts=collections.defaultdict(lambda:np.zeros(4,np.int64))
        for i,batch in enumerate(loader):
            data=m.b.to_device(batch)
            with torch.autocast('cuda'):
                outputs={'parent':model.student(data['a'],data['b']),'sn7_candidate':model(data['a'],data['b'])}
            valid=(data['valid']>0)&(data['dv']>0)
            for arm,out in outputs.items():
                for task in ['new','dem']:
                    pred=out[task].float().sigmoid()>=.5;gt=data[task]==1
                    counts[arm+'/'+task]+=np.array([int((pred&gt&valid).sum()),int((pred&~gt&valid).sum()),int((~pred&gt&valid).sum()),int((~pred&~gt&valid).sum())])
            if (i+1)%32==0:m.status(OUT,'evaluating_second',batches=i+1,total_batches=len(loader))
        assert m.b.digest(source)==source_hash
        metrics={k:m.b.old.scores(v) for k,v in counts.items()}
        for task in ['new','dem']:assert metrics['parent/'+task]['support']==metrics['sn7_candidate/'+task]['support']
        m.save(OUT/'RESULTS.json',dict(complete=True,metrics=metrics,source_unchanged=True,
            validation_records=len(selected),validation_windows=len(windows),production_qualified=False,
            scope='Full existing internal SECOND validation, not public test or new independent holdout. No stable-building metric is fabricated from unknown unchanged semantic labels.'))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete');print(json.dumps(metrics),flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
