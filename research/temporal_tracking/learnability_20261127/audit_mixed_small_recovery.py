"""Audit fixed capped-sampling endpoints and replay native-scale event-size recall."""
import collections
import json
import shutil
import traceback
import numpy as np
import torch
from scipy import ndimage
import train_event_zoom as z
import small_event_sampler as sampling
import retry_json_write as safe_json

e,t,m,det=z.e,z.t,z.m,z.det
SOURCE=m.ROOT/'work/temporal_mixed_small_20261128_v2'
OUT=m.ROOT/'work/temporal_mixed_small_audit_20261128_v2'


@torch.no_grad()
def main():
    safe_json.install(m)
    assert json.loads((SOURCE/'RESULTS.json').read_text('utf8'))['complete']
    OUT.mkdir(exist_ok=False)
    try:
        torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False
        m.b.tensors=m.e.recovery.slim_tensors
        hashes=json.loads((SOURCE/'SOURCE_RECEIPT.json').read_text('utf8'))
        for k,v in hashes.items():assert m.b.digest(m.ROOT/k)==v and m.b.digest(SOURCE/'source'/k)==v
        protocol=json.loads((SOURCE/'PROTOCOL.json').read_text('utf8'))
        assert m.b.digest(protocol['source_checkpoint'])==protocol['source_sha256']
        records=json.loads(t.PREP.read_text('utf8'))
        samples=t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records])
        rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        valrows=m.b.old.expand_validation([r for r in rows if r['dataset']=='sn7' and r['split']=='validation'])
        loaders={'train':torch.utils.data.DataLoader(samples,batch_size=2,num_workers=0),
                 'validation':torch.utils.data.DataLoader(m.b.Pairs(valrows),batch_size=2,num_workers=0)}
        results={};checks={};histories={}
        for arm in ['control','mixed']:
            folder=SOURCE/arm;histories[arm]=json.loads((folder/'history.json').read_text('utf8'))
            assert [r['step'] for r in histories[arm]]==[2000,2250,2500]
            assert json.loads((folder/'INITIAL_REPLAY.json').read_text('utf8'))['matches_source']
            checks[arm]={}
            for step in [2250,2500]:
                path=folder/f'step_{step}.pth';ck=torch.load(path,map_location='cpu',weights_only=False)
                assert ck['updates']==step and ck['arm']==arm
                assert all(float(v['step'])==step for v in ck['optimizer']['state'].values())
                checks[arm][step]=m.b.digest(path)
            assert checks[arm][2500]==m.b.digest(folder/'last.pth')
            model=e.PrivateEncoder(False).cuda().eval();det.install(model.private_single)
            for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
            del ck;results[arm]={}
            for split,loader in loaders.items():
                counts=collections.defaultdict(lambda:np.zeros(4,np.int64));strata=collections.defaultdict(lambda:np.zeros(3,np.int64))
                for i,batch in enumerate(loader):
                    d=m.b.to_device(batch)
                    with torch.autocast('cuda'):out=model(d['a'],d['b'])
                    for task in ['new','dem']:
                        pred=(out[task].float().sigmoid()>=.5).cpu().numpy();gt=(d[task]==1).cpu().numpy();valid=(d['dv']>0).cpu().numpy()
                        for pp,gg,vv in zip(pred,gt,valid):
                            counts[task]+=np.array([(pp&gg&vv).sum(),(pp&~gg&vv).sum(),(~pp&gg&vv).sum(),(~pp&~gg&vv).sum()])
                            labels,n=ndimage.label(gg&vv,np.ones((3,3)))
                            size=np.bincount(labels.ravel());tp=np.bincount(labels[pp].ravel(),minlength=n+1)
                            for k in range(1,n+1):
                                b='1-16' if size[k]<=16 else '17-64' if size[k]<=64 else '65-256' if size[k]<=256 else '257+'
                                strata[task+'/'+b]+=np.array([tp[k],size[k]-tp[k],1])
                    if (i+1)%64==0:m.status(OUT,'auditing',arm=arm,split=split,batches=i+1,total_batches=len(loader))
                expected=histories[arm][-1][split]['metrics']
                for task,count in counts.items():
                    assert count.tolist()==[expected['sn7/'+task][k] for k in ['tp','fp','fn','tn']]
                    total=sum((v[:2] for k,v in strata.items() if k.startswith(task+'/')),np.zeros(2,np.int64))
                    assert total.tolist()==[int(count[0]),int(count[2])]
                results[arm][split]={k:dict(tp=int(v[0]),fn=int(v[1]),fragments=int(v[2]),recall=float(v[0]/max(1,v[0]+v[1]))) for k,v in strata.items()}
            assert checks[arm][2500]==m.b.digest(folder/'last.pth')
            del model;m.e.recovery.release()
        assert histories['control'][0]==histories['mixed'][0]
        for a,b in zip(histories['control'],histories['mixed']):
            for split in ['train','validation']:
                for k,v in a[split]['metrics'].items():
                    q=b[split]['metrics'][k];assert v['support']==q['support'] and v['pixels']==q['pixels']
        original=z.c.order_for(2500,len(records))
        candidates=json.loads((m.ROOT/'work/temporal_small_event_preparation_20261128_v1/CANDIDATES.json').read_text('utf8'))
        mixed,receipts,check=sampling.make_order(original,records,candidates,m.SEED)
        assert receipts==json.loads((SOURCE/'SAMPLER_RECEIPTS.json').read_text('utf8'))
        assert check==json.loads((SOURCE/'SAMPLER_CHECK.json').read_text('utf8'))
        assert original[4000:5000]==json.loads((SOURCE/'control/SAMPLER_EXPOSURES.json').read_text('utf8'))
        assert mixed[4000:5000]==json.loads((SOURCE/'mixed/SAMPLER_EXPOSURES.json').read_text('utf8'))
        m.save(OUT/'RESULTS.json',dict(complete=True,exact_native_replay=True,strata=results,checkpoint_sha256=checks,
            source_unchanged=True,matched_supports=True,sampler_replay_exact=True,production_qualified=False,
            scope='Original native-scale TRAIN and repeated internal validation, fixed .5 threshold. 8-connected valid fragments are not independent buildings. Recall must be read with global precision/F1.'))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete');print(json.dumps(results),flush=True)
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
