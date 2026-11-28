"""Prepare auditable native-resolution patches; never open public test images."""
from pathlib import Path
import concurrent.futures as cf
import csv, hashlib, json, os, shutil, time
import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[3]
DATA = Path('F:/亚米遥感系统/04_训练集与标注/公共数据集')
OUT = REPO / 'work/temporal_20261125'
ARCHIVE = Path('F:/亚米遥感系统/05_训练记录与模型/早期通用实验')

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    with Image.open(p) as im:
        return np.asarray(im).copy()

def find_old(name):
    matches = []
    for folder, dirs, files in os.walk(ARCHIVE):
        dirs[:] = [d for d in dirs if not any(s in d.lower() for s in ('pytest','basetemp','test_','cache','tmp'))]
        if name in files:
            matches.append(Path(folder)/name)
    return matches

def patch_record(dataset, split, sid, arrays, sources, counts=None):
    h,w = arrays['a'].shape[:2]
    records=[]
    for y in range(0,h,512):
        for x in range(0,w,512):
            if min(h-y,w-x)<256: continue
            bucket='sn7_maskv2' if dataset=='sn7' else dataset
            p=OUT/'cache'/bucket/split/f'{sid}_{y}_{x}.npz'
            p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():
                temporary=p.with_suffix('.partial.npz')
                np.savez_compressed(temporary,**{k:v[y:y+512,x:x+512] for k,v in arrays.items()})
                temporary.replace(p)
            records.append(dict(dataset=dataset,split=split,id=f'{sid}_{y}_{x}',cache=str(p),sources=sources,
                                target_counts={k:int((arrays[k][y:y+512,x:x+512]==1).sum()) for k in ('new','dem','stable') if k in arrays}))
    return records

def second_job(args):
    p,split=args; r=p.parent.parent; sid=p.stem
    s1,s2=read(p),read(r/'GT_T2'/p.name)
    c=read(r/'GT_CD'/p.name)>0
    valid=(s1!=255)&(s2!=255)
    # 0 is the change-only semantic code, never a non-building land-cover class.
    sem1=np.where(s1==0,255,s1).astype('uint8');sem2=np.where(s2==0,255,s2).astype('uint8')
    directional_valid=valid & ((~c)|((s1>0)&(s2>0)))
    cached=OUT/'cache/second'/split/f'{sid}_0_0.npz'
    stats=dict(pixels=int(c.size),same_class_changed=int((c&(s1==s2)&valid).sum()),
               old_cd_mismatch=int(((s1!=s2)!=c).sum()),unchanged=int((~c).sum()),
               unpaired_unchanged_code=int(((s1==0)^(s2==0)).sum()),
               labels=sorted(set(np.unique(s1).tolist()+np.unique(s2).tolist())))
    sources=[str(r/k/p.name) for k in ('T1','T2','GT_T1','GT_T2','GT_CD')]
    if cached.exists():
        try:
            with np.load(cached) as z:
                counts={k:int((z[k]==1).sum()) for k in ('new','dem','stable')}
            return [dict(dataset='second',split=split,id=f'{sid}_0_0',cache=str(cached),sources=sources,target_counts=counts)],stats
        except Exception:
            cached.rename(cached.with_suffix('.incomplete_'+str(int(time.time()))+'.npz'))
    a,b=read(r/'T1'/p.name),read(r/'T2'/p.name)
    arrays=dict(a=a[...,:3],b=b[...,:3],cd=c.astype('uint8'),valid=valid.astype('uint8'),
                dv=directional_valid.astype('uint8'),new=(c&(s1!=5)&(s2==5)&directional_valid).astype('uint8'),
                dem=(c&(s1==5)&(s2!=5)&directional_valid).astype('uint8'),sem1=sem1,sem2=sem2,
                stable=np.zeros(c.shape,'uint8'),sv=np.zeros(c.shape,'uint8'),
                presence1=np.full(c.shape,255,'uint8'),presence2=np.full(c.shape,255,'uint8'))
    rec=patch_record('second',split,sid,arrays,[str(r/k/p.name) for k in ('T1','T2','GT_T1','GT_T2','GT_CD')])
    return rec,stats

def s2_job(args):
    p,split=args;r=p.parent.parent
    a,b=read(p),read(r/'Image2'/p.name)
    def mask(p):
        v=read(p);return (v.max(2)>0 if v.ndim==3 else v>0)
    n,d=mask(r/'label1'/p.name),mask(r/'label2'/p.name)
    shape=n.shape;valid=np.ones(shape,'uint8');unknown=np.full(shape,255,'uint8');zero=np.zeros(shape,'uint8')
    arrays=dict(a=a[...,:3],b=b[...,:3],cd=(n|d).astype('uint8'),valid=valid,dv=(~(n&d)).astype('uint8'),
                new=n.astype('uint8'),dem=d.astype('uint8'),sem1=unknown,sem2=unknown,stable=zero,sv=zero,
                presence1=unknown,presence2=unknown)
    return patch_record('s2looking',split,p.stem,arrays,[str(p),str(r/'Image2'/p.name),str(r/'label1'/p.name),str(r/'label2'/p.name)]),{}

def sn7_cached_records(aoi,split,root,labels,selected):
    """Resume completed AOIs from atomic caches, reading headers rather than RGB again."""
    import rasterio
    records=[]
    for before,after in zip(selected,selected[1:]):
        lp1,lp2=labels[before],labels[after]
        st1=lp1.name.replace('_Buildings.geojson','');st2=lp2.name.replace('_Buildings.geojson','')
        ip1=root/'images_masked'/(st1+'.tif');ip2=root/'images_masked'/(st2+'.tif')
        with rasterio.open(ip1) as image:h,w=image.height,image.width
        sid=f'{aoi}_{st1[15:22]}_{st2[15:22]}'
        sources=[str(ip1),str(ip2),str(lp1),str(lp2)]
        for y in range(0,h,512):
            for x in range(0,w,512):
                if min(h-y,w-x)<256:continue
                cache=OUT/'cache/sn7_maskv2'/split/f'{sid}_{y}_{x}.npz'
                if not cache.is_file():return None
                with np.load(cache) as z:
                    if z['cd'].shape!=(min(512,h-y),min(512,w-x)):
                        raise ValueError(f'Cached SN7 grid differs from source header: {cache}')
                    counts={key:int((z[key]==1).sum()) for key in ('new','dem','stable')}
                records.append(dict(dataset='sn7',split=split,id=f'{sid}_{y}_{x}',cache=str(cache),sources=sources,target_counts=counts))
    return records

def sn7_job(args):
    aoi,split=args
    import rasterio
    from rasterio.features import rasterize
    from affine import Affine
    import cv2
    cv2.setNumThreads(1)
    r=DATA/'SN7_buildings_train/train'/aoi
    labels=sorted((r/'labels_match_pix').glob('*.geojson'))
    if len(labels)<2:raise ValueError(f'SN7 AOI lacks paired source labels: {aoi}')
    records=[];previous=None
    # Native monthly observations, every second month plus the final date; all AOIs retained.
    selected=sorted(set(list(range(0,len(labels),2))+[len(labels)-1])) if labels else []
    cached=sn7_cached_records(aoi,split,r,labels,selected)
    if cached is not None:
        print('SN7 cache complete',aoi,len(cached),flush=True)
        return cached,dict(reused_complete_aoi=True,records=len(cached))
    for i in selected:
        p=labels[i];stem=p.name.replace('_Buildings.geojson','');ip=r/'images_masked'/(stem+'.tif')
        with rasterio.open(ip) as src:
            im=src.read();shape=(src.height,src.width)
        features=json.loads(p.read_text())['features']
        shapes=[]
        for f in features:
            ident=f['properties'].get('Id',f['properties'].get('id'))
            if ident is None:raise ValueError(f'No canonical ID in {p}')
            if f.get('geometry'):shapes.append((f['geometry'],int(ident)+1))
        ids=rasterize(shapes,out_shape=shape,transform=Affine.identity(),fill=0,dtype='int32') if shapes else np.zeros(shape,'int32')
        valid=(im[3]>0) if len(im)>3 else np.ones(shape,bool)
        current=(im[:3].transpose(1,2,0),ids,valid,ip,p,stem)
        if previous is not None:
            a,i1,v1,ip1,lp1,st1=previous;b,i2,v2,ip2,lp2,st2=current
            if i1.shape!=i2.shape:raise ValueError('SN7 native grids differ')
            v=v1&v2; p1=i1>0;p2=i2>0
            # Exclude boundary displacement ambiguity, and different IDs on overlapping pixels.
            edge=((cv2.dilate(p1.astype('uint8'),np.ones((3,3),'uint8'))!=cv2.erode(p1.astype('uint8'),np.ones((3,3),'uint8')))|
                  (cv2.dilate(p2.astype('uint8'),np.ones((3,3),'uint8'))!=cv2.erode(p2.astype('uint8'),np.ones((3,3),'uint8'))))
            supervised=v&~edge&(~(p1&p2)|(i1==i2));stable=p1&p2&(i1==i2)
            stable_valid=v&(~(p1&p2)|(i1==i2))
            unknown=np.full(shape,255,'uint8')
            arrays=dict(a=a,b=b,cd=(p1^p2).astype('uint8'),valid=supervised.astype('uint8'),dv=supervised.astype('uint8'),
                        new=(~p1&p2).astype('uint8'),dem=(p1&~p2).astype('uint8'),stable=stable.astype('uint8'),sv=stable_valid.astype('uint8'),
                        sem1=unknown,sem2=unknown,presence1=np.where(v,p1,255).astype('uint8'),presence2=np.where(v,p2,255).astype('uint8'))
            records+=patch_record('sn7',split,f'{aoi}_{st1[15:22]}_{st2[15:22]}',arrays,[str(ip1),str(ip2),str(lp1),str(lp2)])
        previous=current
    return records,{}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    print('Disk',shutil.disk_usage(OUT),flush=True)
    # Persist the completed path search so a preparation resume does not scan archives again.
    old_file=OUT/'SECOND_MANIFEST_SEARCH.json'
    if old_file.exists():old=[Path(p) for p in json.loads(old_file.read_text(encoding='utf-8-sig'))]
    else:
        old=[p for p in find_old('SECOND_DEV_VALIDATION_IDS.csv') if 'v2_readiness' in str(p)]
        old_file.write_text(json.dumps([str(p) for p in old],ensure_ascii=False),encoding='utf-8')
    splitfile=ARCHIVE/'temporal_foundation_v8_20260809_120303/00_data_audit/SPACENET7_V8_SPLIT.csv'
    source=list(csv.DictReader(splitfile.open(encoding='utf-8-sig')))
    train=sorted([r['aoi_id'] for r in source if r['split']=='train'],key=lambda x:hashlib.sha256(x.encode()).hexdigest())
    roles={a:('validation' if i<5 else 'evaluation' if i<10 else 'train') for i,a in enumerate(train)}
    shutil.copy2(splitfile,OUT/'INHERITED_SN7_SPLIT.csv')
    files=sorted((DATA/'SECOND/train/GT_T1').glob('*.png'))
    if old:
        rows=list(csv.DictReader(old[0].open(encoding='utf-8-sig')))
        val={r['sample_id'].split(':')[-1] for r in rows if r['development_split']!='train'}
        shutil.copy2(old[0],OUT/'INHERITED_SECOND_SPLIT.csv')
        split_source=str(old[0])
    else:
        # New internal split of historically exposed training data, never an independent test claim.
        ordered=sorted(files,key=lambda p:hashlib.sha256(('20261125:'+p.stem).encode()).hexdigest())
        val={p.stem for p in ordered[:300]};split_source='new internal train split; historical validation manifest not located'
    print('SECOND split',split_source,len(val),flush=True)
    protocol=dict(created=time.time(),seed=20261125,second_split_source=split_source,sn7_roles=roles,
                  test_image_reads=0,sn7_scope='only inherited TRAIN AOIs; new validation/evaluation groups historically exposed',
                  second_semantics='0 unchanged category missing; 1..6 changed-region landcover; building=5',
                  sn7_events='labelled footprint presence transitions, not independently confirmed physical demolition',
                  sources='SECOND native512, S2Looking native1024 tiled512, SN7 native4m tiled512; no nominal-date substitution')
    (OUT/'PROTOCOL.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    jobs=[(second_job,[(p,'validation' if p.stem in val else 'train') for p in files]),
          (s2_job,[(p,split) for folder,split in [('train','train'),('val','validation')] for p in sorted((DATA/'S2Looking'/folder/'Image1').glob('*.png'))]),
          (sn7_job,list(roles.items()))]
    allrows=[];stats={}
    for fn,items in jobs:
        saved=OUT/(fn.__name__+'_records.json')
        audit_path=OUT/'LABEL_AUDIT.json'
        previous_stats=json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.exists() else {}
        if saved.exists() and fn.__name__ in previous_stats:
            subset=json.loads(saved.read_text(encoding='utf-8'));allrows+=subset;stats[fn.__name__]=previous_stats[fn.__name__]
            print('Reusing completed stage',fn.__name__,len(subset),flush=True)
            continue
        print('Preparing',fn.__name__,len(items),flush=True)
        subset=[];audit=[]
        with cf.ThreadPoolExecutor(max_workers=4 if fn!=sn7_job else 6) as pool:
            for i,(records,detail) in enumerate(pool.map(fn,items)):
                subset+=records;audit.append(detail)
                if i%100==0 or fn==sn7_job:print(fn.__name__,i,len(subset),flush=True)
        (OUT/(fn.__name__+'_records.json')).write_text(json.dumps(subset,ensure_ascii=False),encoding='utf-8')
        allrows+=subset;stats[fn.__name__]=audit
        (OUT/'LABEL_AUDIT.json').write_text(json.dumps(stats,ensure_ascii=False),encoding='utf-8')
        (OUT/'manifest.json').write_text(json.dumps(allrows,ensure_ascii=False),encoding='utf-8')
    (OUT/'PREPARED.json').write_text(json.dumps(dict(records=len(allrows),manifest_sha256=digest(OUT/'manifest.json'),completed=time.time()),indent=2))
    print('COMPLETE',len(allrows),flush=True)

if __name__=='__main__':main()
