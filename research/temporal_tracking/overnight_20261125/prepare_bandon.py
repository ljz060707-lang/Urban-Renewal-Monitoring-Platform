"""Add native high-resolution stable roof supervision using the author's pair lists."""
from pathlib import Path
import concurrent.futures as cf
import hashlib,json,subprocess,time
import numpy as np
from prepare import OUT,DATA,read,patch_record,digest

SOURCE=OUT/'BANDON_source'

def masks(s1,s2,c):
    p1=s1==1;p2=s2==1;valid=(s1!=255)&(s2!=255)&(c!=255);changed=c==1
    # Off-nadir pixel differences are NOT directional GT. Only provided binary CD is used.
    stable=valid&~changed&p1&p2
    sv=valid&((p1==p2)|changed)
    return dict(cd=changed.astype('uint8'),valid=valid.astype('uint8'),dv=(valid&~changed).astype('uint8'),
        new=np.zeros(c.shape,'uint8'),dem=np.zeros(c.shape,'uint8'),stable=stable.astype('uint8'),sv=sv.astype('uint8'),
        sem1=np.full(c.shape,255,'uint8'),sem2=np.full(c.shape,255,'uint8'),
        presence1=np.where(s1!=255,p1,255).astype('uint8'),presence2=np.where(s2!=255,p2,255).astype('uint8'))

def job(item):
    line,source_split=item;parts=line.split();root=DATA/'BANDON'/source_split
    paths=[root/p.lstrip('/') for p in parts[:5]]
    if not all(p.is_file() for p in paths):raise FileNotFoundError(str(paths))
    a,b,c,s1,s2=[read(p) for p in paths]
    if not set(np.unique(s1)).issubset({0,1,2,255}) or not set(np.unique(s2)).issubset({0,1,2,255}):raise ValueError('Unrecognized BANDON roof/facade encoding')
    if not set(np.unique(c)).issubset({0,1,255}):raise ValueError('Unrecognized BANDON binary encoding')
    sid='_'.join(Path(parts[2]).parts[-3:]).replace('.png','')
    split='train' if source_split=='train' else 'validation'
    arrays=dict(a=a,b=b,**masks(s1,s2,c))
    return patch_record('bandon',split,sid,arrays,[str(p) for p in paths])

def main():
    if(OUT/'BANDON_READY.json').exists():return
    records=[];lists={}
    for split in ('train','val'):
        p=SOURCE/'lists'/f'list_BANDON_{split}.txt';lines=p.read_text().splitlines()
        lines=[s for s in lines if s.strip()];lists[split]=dict(path=str(p),sha256=digest(p),pairs=len(lines))
        print('BANDON',split,len(lines),flush=True)
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            for i,rs in enumerate(pool.map(job,[(s,split) for s in lines])):
                records+=rs
                if i%50==0:print(split,i,len(records),flush=True)
    (OUT/'bandon_records.json').write_text(json.dumps(records,ensure_ascii=False),encoding='utf-8')
    (OUT/'BANDON_READY.json').write_text(json.dumps(dict(records=len(records),lists=lists,roof_class_id=1,
        source_commit=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip(),
        scope='provided change/nochange GT plus common visible roof stable targets; no directional target from roof differences; train/val only',
        completed=time.time()),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
