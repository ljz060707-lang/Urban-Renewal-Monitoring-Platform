"""Full native TRAIN/validation event-size audit for shared and isolated presence FPN endpoints."""
import collections
import json
import shutil
import numpy as np
import torch
from scipy import ndimage
import train_split_presence as run

m=run.m
OUT=m.ROOT/'work/temporal_split_presence_event_sizes_20261128_v1'
SPECS={'control':'temporal_split_presence_20261128_v1/control','split':'temporal_split_presence_20261128_v1/split'}


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m);shutil.copy2(__file__,OUT/'source.py')
    torch.set_num_threads(2);torch.backends.cudnn.enabled=False;torch.backends.cuda.matmul.allow_tf32=False;m.b.tensors=m.e.recovery.slim_tensors
    assert json.loads((m.ROOT/'work/temporal_split_presence_audit_20261128_v1/RESULTS.json').read_text('utf8'))['both_endpoint_replays_exact']
    records=json.loads(run.t.PREP.read_text('utf8'));hashes={}
    for r in records:
        assert r['row']['split']=='train'
        p=r['row']['cache']
        if p not in hashes:hashes[p]=m.b.digest(p)
        assert hashes[p]==r['receipt']['cache_sha256']
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'));val=[r for r in rows if r['dataset']=='sn7' and r['split']=='validation']
    for r in val:hashes[r['cache']]=m.b.digest(r['cache'])
    loaders={'train':torch.utils.data.DataLoader(run.t.r.x.FixedWindows([(r['row'],r['receipt']) for r in records]),batch_size=2,num_workers=0),
        'validation':torch.utils.data.DataLoader(m.b.Pairs(m.b.old.expand_validation(val)),batch_size=2,num_workers=0)}
    m.save(OUT/'PROTOCOL.json',dict(arms=SPECS,cache_sha256=hashes,scope='All1024 fixed TRAIN windows and896 original SN7 internal validation windows.8-connected valid fragments, not independent buildings. Original masks and threshold0.5. No test or optimizer updates.'))
    results={}
    for arm,folder in SPECS.items():
        model,opt,scaler=run.probe.restore(arm=='split');del opt,scaler
        path=m.ROOT/'work'/folder/'last.pth';sha=m.b.digest(path);ck=torch.load(path,map_location='cpu',weights_only=False)
        audited=json.loads((m.ROOT/'work/temporal_split_presence_audit_20261128_v1/RESULTS.json').read_text('utf8'))
        assert audited['checkpoint_sha256'][arm]['4000']==sha
        model.presence_single.load_state_dict(ck['presence_single'])
        for module,key in [(model.head,'head'),(model.private_single,'single'),(model.private_presence,'presence'),(model.private_layer4,'layer4')]:module.load_state_dict(ck[key])
        del ck;model.eval();before=m.tensor_digest(model);results[arm]={}
        expected=json.loads((path.parent/'RESULTS.json').read_text('utf8'))['final']['sn7']['metrics']
        for split,loader in loaders.items():
            totals=collections.defaultdict(lambda:np.zeros(4,np.int64));strata=collections.defaultdict(lambda:np.zeros(6,np.int64));fragments=[]
            native_counts=collections.defaultdict(lambda:np.zeros(4,np.int64))
            for i,batch in enumerate(loader):
                d=m.b.to_device(batch)
                with torch.autocast('cuda'):out=model(d['a'],d['b'])
                # Keep historical metrics untouched; separately evaluate the same
                # native 0/1-known mask used by current presence supervision.
                for task in ['presence1','presence2']:
                    p=(out[task].float().sigmoid()>=.5).cpu().numpy()
                    g=(d[task]==1).cpu().numpy();v=((d[task]==0)|(d[task]==1)).cpu().numpy()
                    for j,ident in enumerate(batch['id']):
                        region=records[i*2+j]['receipt']['aoi'] if split=='train' else ident.rsplit('_',6)[0]
                        c=np.array([(p[j]&g[j]&v[j]).sum(),(p[j]&~g[j]&v[j]).sum(),(~p[j]&g[j]&v[j]).sum(),(~p[j]&~g[j]&v[j]).sum()])
                        for key in [task,region+'/'+task]:native_counts[key]+=c
                native=(2*(out['presence1'].float().sigmoid()>=.5).long()+(out['presence2'].float().sigmoid()>=.5).long()).cpu().numpy()
                valid=(d['dv']>0).cpu().numpy()
                for task,state in [('new',1),('dem',2)]:
                    pp=(out[task].float().sigmoid()>=.5).cpu().numpy();gg=(d[task]>0).cpu().numpy()
                    for j,ident in enumerate(batch['id']):
                        p,g,v=pp[j],gg[j],valid[j];region=records[i*2+j]['receipt']['aoi'] if split=='train' else ident.rsplit('_',6)[0]
                        counts=np.array([(p&g&v).sum(),(p&~g&v).sum(),(~p&g&v).sum(),(~p&~g&v).sum()])
                        for key in [task,region+'/'+task]:totals[key]+=counts
                        labels,n=ndimage.label(g&v,np.ones((3,3)))
                        sizes=np.bincount(labels.ravel());tp=np.bincount(labels[p],minlength=n+1)
                        native_ok=native[j]==state;ntp=np.bincount(labels[native_ok],minlength=n+1);rescue=np.bincount(labels[native_ok&~p],minlength=n+1)
                        for k in range(1,n+1):
                            size=int(sizes[k]);bucket='1-16' if size<=16 else '17-64' if size<=64 else '65-256' if size<=256 else '257+'
                            c=np.array([tp[k],size,1,int(tp[k]>0),ntp[k],rescue[k]])
                            for key in [task+'/'+bucket,region+'/'+task+'/'+bucket]:strata[key]+=c
                            fragments.append(dict(window=i*2+j,id=ident,aoi=region,task=task,component=k,pixels=size,tp=int(tp[k]),native_correct=int(ntp[k]),native_correct_event_missed=int(rescue[k])))
                if (i+1)%64==0:m.status(OUT,'size_audit',arm=arm,split=split,batches=i+1,total_batches=len(loader))
            for task in ['new','dem']:
                a=sum((v for k,v in strata.items() if k.startswith(task+'/')),np.zeros(6,np.int64));assert a[0]==totals[task][0] and a[1]==totals[task][0]+totals[task][2]
                if split=='validation':assert totals[task].tolist()==[expected['sn7/'+task][k] for k in ['tp','fp','fn','tn']]
            for task in ['presence1','presence2']:
                assert np.array_equal(sum(v for k,v in native_counts.items() if k.endswith('/'+task)),native_counts[task])
            result=dict(counts={k:m.b.old.scores(v) for k,v in totals.items()},native_presence_known={k:m.b.old.scores(v) for k,v in native_counts.items()},native_presence_mask='Per-date original native labels 0/1 only; 255 excluded. Separate from historical presence metrics intersected with data.valid.',strata={k:dict(tp=int(v[0]),pixels=int(v[1]),fragments=int(v[2]),hit_fragments=int(v[3]),native_correct=int(v[4]),native_correct_event_missed=int(v[5])) for k,v in strata.items()})
            results[arm][split]=result;m.save(OUT/(arm+'_'+split+'_fragments.json'),fragments)
        assert m.tensor_digest(model)==before and m.b.digest(path)==sha
        results[arm]['checkpoint_sha256']=sha;m.save(OUT/(arm+'.json'),results[arm])
        del model;m.e.recovery.release()
    assert all(m.b.digest(p)==v for p,v in hashes.items())
    m.save(OUT/'RESULTS.json',dict(complete=True,arms=results,validation_counts_exact=True,cache_unchanged=True,production_qualified=False));m.status(OUT,'complete')


if __name__=='__main__':main()
