"""Quantify the building-specific part of the confirmed same-class change issue."""
import concurrent.futures as cf
import json
import numpy as np
from train import WORK,save_json

def one(row):
    with np.load(row['cache']) as z:
        mask=(z['cd']>0)&(z['sem1']==5)&(z['sem2']==5)&(z['valid']>0)
        return dict(id=row['id'],pixels=int(mask.sum()))

if __name__=='__main__':
    rows=json.loads((WORK/'second_job_records.json').read_text(encoding='utf-8'))
    with cf.ThreadPoolExecutor(max_workers=4) as pool:stats=list(pool.map(one,rows))
    result=dict(pairs=len(stats),building_same_class_changed_pixels=sum(r['pixels'] for r in stats),affected_pairs=sum(r['pixels']>0 for r in stats),
                interpretation='GT marks change while both endpoint land-cover classes are building; not automatically confirmed demolition-reconstruction',examples=sorted(stats,key=lambda r:r['pixels'],reverse=True)[:10])
    save_json(WORK/'SECOND_BUILDING_LABEL_AUDIT.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
