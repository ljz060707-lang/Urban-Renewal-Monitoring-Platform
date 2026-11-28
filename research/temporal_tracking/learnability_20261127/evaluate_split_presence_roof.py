"""Full corrected BANDON roof/presence evaluation of matched shared/split FPN endpoints."""
import argparse
import collections
import json
import shutil
import traceback
import numpy as np
import torch
import train_split_presence as run
import bandon_validation_correction as corrected

m=run.m
SOURCE=m.ROOT/'work/temporal_bandon_without_joint_20261128_v1/last.pth'
OUT=m.ROOT/'work/temporal_bandon_without_joint_roof_20261128_v1'


@torch.no_grad()
def main():
    audit=json.loads((m.ROOT/'work/temporal_split_presence_audit_20261128_v1/RESULTS.json').read_text('utf8'))
    assert audit['both_endpoint_replays_exact']
    assert json.loads((SOURCE.parent/'RESULTS.json').read_text('utf8'))['complete']
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        source_hash=m.b.digest(SOURCE)
        model,opt,scaler=run.probe.restore(args.arm=='split');del opt,scaler
        ck=torch.load(SOURCE,map_location='cpu',weights_only=False);assert ck['updates']==4000
        assert source_hash==audit['checkpoint_sha256'][args.arm]['4000']
        model.presence_single.load_state_dict(ck['presence_single'])
        for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
        del ck;model.eval();before=m.tensor_digest(model)
        rows=[r for r in json.loads((m.b.OLD/'manifest.json').read_text('utf8')) if r['dataset']=='bandon' and r['split']=='validation']
        preparation=m.b.OLD/'bandon_validation_correction/PREPARED.json'
        receipt=json.loads(preparation.read_text('utf8'));assert len(rows)==receipt['native_blocks']==3232
        caches={r['cache']:m.b.digest(r['cache']) for r in rows}
        m.save(OUT/'CACHE_SHA256.json',caches)
        overlays={r['id']:m.b.digest(corrected.label_path(r)) for r in rows}
        m.save(OUT/'OVERLAY_SHA256.json',overlays)
        windows=m.b.old.expand_validation(rows)
        loader=torch.utils.data.DataLoader(corrected.CorrectedPairs(windows),batch_size=2,num_workers=0)
        m.save(OUT/'PROTOCOL.json',dict(source_checkpoint=str(SOURCE),source_sha256=source_hash,validation_records=len(rows),validation_windows=len(windows),
            corrected_preparation_sha256=m.b.digest(preparation),loader_sha256=m.b.digest(corrected.__file__),threshold=.5,optimizer_updates=0,
            scope='Full existing corrected BANDON internal validation, common visible roof stability and native roof presence. No claimed building identity continuity or changed-pixel directional accuracy.',production_qualified=False))
        counts=collections.defaultdict(lambda:np.zeros(4,np.int64))
        for i,batch in enumerate(loader):
            d=m.b.to_device(batch)
            with torch.autocast('cuda'):out=model(d['a'],d['b'])
            for task in ['stable','presence1','presence2']:
                gt=d[task]==1;p=out[task].float().sigmoid()>=.5
                mask=((d['sv']>0)&(d['valid']>0)) if task=='stable' else ((d[task]==0)|(d[task]==1))
                counts[task]+=np.array([int((p&gt&mask).sum()),int((p&~gt&mask).sum()),int((~p&gt&mask).sum()),int((~p&~gt&mask).sum())])
            event=(out['new'].float().sigmoid()>=.5)|(out['dem'].float().sigmoid()>=.5)
            stable=(d['stable']==1)&(d['sv']>0)&(d['valid']>0)
            counts['stable_event_false_alarm']+=np.array([0,int((event&stable).sum()),0,int((~event&stable).sum())])
            if (i+1)%64==0:m.status(OUT,'evaluating_corrected_bandon',batches=i+1,total_batches=len(loader))
        assert m.tensor_digest(model)==before and m.b.digest(SOURCE)==source_hash
        assert all(m.b.digest(corrected.label_path(r))==overlays[r['id']] for r in rows)
        assert all(m.b.digest(p)==sha for p,sha in caches.items())
        metrics={k:m.b.old.scores(v) for k,v in counts.items()}
        expected=receipt['metrics']['bandon/stable'];assert metrics['stable']['support']==expected['support'] and metrics['stable']['pixels']==expected['pixels']
        baseline=json.loads((m.ROOT/'work/temporal_bandon_roof_baseline_20261128_v1/RESULTS.json').read_text('utf8'))
        for k,v in metrics.items():assert v['support']==baseline['metrics'][k]['support'] and v['pixels']==baseline['metrics'][k]['pixels']
        m.save(OUT/'RESULTS.json',dict(complete=True,metrics=metrics,historical_baseline_metrics=baseline['metrics'],checkpoint_sha256=source_hash,cache_unchanged=True,source_unchanged=True,corrected_overlays_unchanged=True,matched_corrected_stable_support=True,production_qualified=False))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete');print(json.dumps(metrics),flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--arm',choices=['control','split'],required=True);args=parser.parse_args()
    SOURCE=m.ROOT/'work/temporal_split_presence_20261128_v1'/args.arm/'last.pth'
    OUT=m.ROOT/('work/temporal_split_presence_roof_'+args.arm+'_20261128_v1')
    main()
