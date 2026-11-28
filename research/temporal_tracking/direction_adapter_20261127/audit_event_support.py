"""Read existing training/validation labels; do not consume evaluation or Test."""
from pathlib import Path
import collections,json,time
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OLD=ROOT/'work/temporal_20261125'
OUT=ROOT/'work/temporal_event_support_audit_20261127'


def row_counts(row):
    with np.load(row['cache']) as z:
        new=z['new'];dem=z['dem'];valid=z['valid']>0;dv=z['dv']>0
        p1=z['presence1'];p2=z['presence2']
        if row['dataset']=='s2looking':dv=np.zeros_like(dv)
        if row['dataset']=='bandon':dv=valid&(z['cd']==0)
        mask=valid&dv
        result=dict(pixels=valid.size,direction_valid=int(mask.sum()),new_raw=int((new==1).sum()),dem_raw=int((dem==1).sum()),
                    new_valid=int(((new==1)&mask).sum()),dem_valid=int(((dem==1)&mask).sum()),
                    event_conflict=int(((new==1)&(dem==1)&mask).sum()))
        known=mask&(p1!=255)&(p2!=255)
        result['new_presence_contradiction']=int(((new==1)&known&~((p1==0)&(p2==1))).sum())
        result['dem_presence_contradiction']=int(((dem==1)&known&~((p1==1)&(p2==0))).sum())
    return result


def main():
    OUT.mkdir(exist_ok=True)
    rows=json.loads((OLD/'manifest.json').read_text(encoding='utf-8'))
    rows=[r for r in rows if r['split'] in ('train','validation') and r['dataset'] in ('sn7','second')]
    groups=collections.defaultdict(collections.Counter);details=[]
    for i,row in enumerate(rows):
        counts=row_counts(row);group=groups[(row['dataset'],row['split'])]
        group.update(counts);group['rows']+=1
        for event in ('new','dem'):
            group[event+'_raw_positive_rows']+=int(counts[event+'_raw']>0)
            group[event+'_valid_positive_rows']+=int(counts[event+'_valid']>0)
            group[event+'_raw_pool_invalid_rows']+=int(counts[event+'_raw']>0 and counts[event+'_valid']==0)
        details.append(dict(dataset=row['dataset'],split=row['split'],id=row['id'],**counts))
        if i%200==0:print('AUDIT',i,len(rows),flush=True)
    summary={str(k):dict(v) for k,v in groups.items()}
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (OUT/'ROWS.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    (OUT/'RECEIPT.json').write_text(json.dumps(dict(completed=time.time(),train_validation_only=True,test_images_read=0,evaluation_images_read=0,source_cache_modified=False)),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
