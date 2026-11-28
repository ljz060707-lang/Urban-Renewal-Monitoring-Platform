"""Regional score ranking diagnostics; no fitting, threshold selection or updates."""
import collections
import json
import shutil
import traceback
import numpy as np
import torch
import train_subpixel_feature as run

m = run.m
OUT = m.ROOT/'work/temporal_subpixel_score_audit_20261128_v1'
SPECS = {
    'control': 'temporal_subpixel_feature_20261128_v1/control',
    'subpixel': 'temporal_subpixel_feature_20261128_v1/subpixel',
}


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False)
    run.base.safe_json.install(m)
    shutil.copy2(__file__, OUT/'source.py')
    try:
        torch.set_num_threads(2)
        torch.backends.cudnn.enabled = False
        torch.backends.cuda.matmul.allow_tf32 = False
        m.b.tensors = m.e.recovery.slim_tensors
        review = json.loads((m.ROOT/'work/temporal_subpixel_feature_review_20261128_v1/RESULTS.json').read_text('utf8'))
        assert review['complete']
        rows = json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
        rows = [r for r in rows if r['dataset']=='sn7' and r['split']=='validation']
        hashes = {r['cache']: m.b.digest(r['cache']) for r in rows}
        windows = m.b.old.expand_validation(rows)
        assert len(windows)==896
        loader = torch.utils.data.DataLoader(m.b.Pairs(windows), batch_size=2, num_workers=0)
        m.save(OUT/'PROTOCOL.json', dict(arms=SPECS,windows=len(windows),optimizer_updates=0,
            scope='Repeated internal validation score distributions. PR envelopes are descriptive, not selected thresholds or independent test results.',
            masks='Original dv for new/dem; original sv for stable',cache_sha256=hashes))
        audited = json.loads((m.ROOT/'work/temporal_subpixel_feature_audit_20261128_v1/RESULTS.json').read_text('utf8'))
        assert audited['both_endpoint_replays_exact']
        results = {}
        for arm,folder in SPECS.items():
            model,opt,scaler = run.probe.restore(arm=='subpixel')
            del opt,scaler
            path = m.ROOT/'work'/folder/'last.pth'
            digest = m.b.digest(path)
            assert digest == audited['checkpoint_sha256'][arm]['4000']
            ck = torch.load(path,map_location='cpu',weights_only=False)
            model.subpixel.load_state_dict(ck['subpixel'])
            for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:
                module.load_state_dict(ck[key])
            del ck
            model.eval()
            before = m.tensor_digest(model)
            hist = collections.defaultdict(lambda:np.zeros((2,2048),np.int64))
            counts = collections.defaultdict(lambda:np.zeros(4,np.int64))
            states = collections.defaultdict(lambda:np.zeros(4,np.int64))
            for i,batch in enumerate(loader):
                d = m.b.to_device(batch)
                with torch.autocast('cuda'):
                    out = model(d['a'],d['b'])
                state = out['state_logits'].argmax(1).cpu().numpy()
                for task,mask in [('new','dv'),('dem','dv'),('stable','sv')]:
                    logits = out[task].float().cpu().numpy()
                    pred = (out[task].float().sigmoid()>=.5).cpu().numpy()
                    gt = (d[task]>0).cpu().numpy()
                    valid = (d[mask]>0).cpu().numpy()
                    for j,ident in enumerate(batch['id']):
                        keys = ['sn7/'+task,'aoi/'+ident.rsplit('_',6)[0]+'/'+task]
                        p,g,v = pred[j],gt[j],valid[j]
                        h = m.histogram(logits[j],g,v)
                        c = np.array([(p&g&v).sum(),(p&~g&v).sum(),(~p&g&v).sum(),(~p&~g&v).sum()])
                        s = np.bincount(state[j][g&v],minlength=4)
                        for key in keys:
                            hist[key]+=h; counts[key]+=c; states[key]+=s
                if (i+1)%64==0:
                    m.status(OUT,'regional_score_audit',arm=arm,batches=i+1,total_batches=len(loader))
            expected = json.loads((path.parent/'RESULTS.json').read_text('utf8'))['final']['sn7']['metrics']
            result = {}
            for key,h in hist.items():
                assert counts[key].tolist()==[expected[key][k] for k in ['tp','fp','fn','tn']],key
                assert int(h[0].sum())==int(counts[key][0]+counts[key][2])
                assert int(h[1].sum())==int(counts[key][1]+counts[key][3])
                result[key]=dict(summary=m.summarize(h),exact_counts=dict(zip(['tp','fp','fn','tn'],counts[key].tolist())),gt_argmax_states=states[key].tolist())
            np.savez_compressed(OUT/(arm+'_histograms.npz'),**dict(hist))
            assert m.b.digest(path)==digest
            results[arm]=dict(checkpoint_sha256=digest,metrics=result)
            m.save(OUT/(arm+'.json'),results[arm])
            assert m.tensor_digest(model)==before
            del model
            m.e.recovery.release()
        assert all(m.b.digest(p)==h for p,h in hashes.items())
        assert m.b.digest(m.a.PARENT)==m.a.PARENT_SHA
        m.save(OUT/'RESULTS.json',dict(complete=True,arms=results,all_fixed_counts_exact=True,
            cache_unchanged=True,production_qualified=False,optimizer_updates=0))
        m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
