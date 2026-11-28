"""Audit four-state supervision on the frozen TRAIN windows without changing GT."""
from pathlib import Path
import collections, importlib.util, json
import numpy as np

spec=importlib.util.spec_from_file_location('expanded',Path(__file__).with_name('expand_second.py'))
x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)
m=x.m
OUT=m.ROOT/'work/temporal_joint_state_audit_20261128_v1'
PREP=m.ROOT/'work/temporal_sn7_diversity_preparation_20261128_v1/WINDOWS.json'


def audit(arrays):
    p,q=arrays['presence1'],arrays['presence2']
    known=np.isin(p,[0,1])&np.isin(q,[0,1])
    valid=(arrays['valid']>0)&known
    dv=valid&(arrays['dv']>0)
    sv=valid&(arrays['sv']>0)
    joint=dv&sv
    target=(2*(p==1)+(q==1)).astype(np.int64)
    c=collections.Counter(total_pixels=p.size,unknown_presence=int((~known).sum()),
        valid_known=int(valid.sum()),direction_valid=int(dv.sum()),stable_valid=int(sv.sum()),joint_valid=int(joint.sum()))
    for mask_name,mask in [('joint',joint),('direction',dv),('stable',sv)]:
        for state in range(4):c[f'{mask_name}/state_{state}']=int((mask&(target==state)).sum())
    for task,state,mask in [('new',1,dv),('dem',2,dv),('stable',3,sv)]:
        c[task+'/label_mismatch']=int((mask&((arrays[task]>0)!=(target==state))).sum())
        c[task+'/positive_total']=int(((arrays[task]>0)&mask).sum())
        c[task+'/positive_joint']=int(((arrays[task]>0)&joint).sum())
    c['new_dem_overlap']=int((dv&(arrays['new']>0)&(arrays['dem']>0)).sum())
    return c


def main():
    OUT.mkdir(exist_ok=False)
    records=json.loads(PREP.read_text('utf8'));total=collections.Counter();details=[]
    for r in records:
        row,receipt=r['row'],r['receipt']
        assert row['split']=='train' and row['dataset']=='sn7'
        assert m.b.digest(row['cache'])==receipt['cache_sha256']
        arrays=m.b.load_arrays(row);y,z=receipt['y'],receipt['x']
        arrays={k:v[y:y+256,z:z+256] for k,v in arrays.items()}
        counts=audit(arrays);total.update(counts)
        details.append(dict(id=row['id'],aoi=receipt['aoi'],counts=dict(counts)))
    m.save(OUT/'RESULTS.json',dict(complete=True,windows=len(records),totals=dict(total),windows_detail=details,
        states={'0':'00 background','1':'01 new','2':'10 demolition','3':'11 stable presence'},
        windows_sha256=m.b.digest(PREP),source_sha256=m.b.digest(Path(__file__)),
        scope='TRAIN label consistency only; no images evaluated, no GT changed'))
    print(json.dumps(dict(total),indent=2))


if __name__=='__main__':main()
