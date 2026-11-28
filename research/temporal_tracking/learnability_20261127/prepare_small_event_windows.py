"""Select per-AOI small-event TRAIN windows without changing labels or crops."""
import collections
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import ndimage

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_small_event_preparation_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False)
    source=ROOT/'work/temporal_sn7_1024_preparation_20261128_v1/WINDOWS.json'
    records=json.loads(source.read_text('utf8'));candidates=collections.defaultdict(list);audits=[]
    for r in records:
        row,receipt=r['row'],r['receipt'];assert row['split']=='train';path=Path(row['cache'])
        assert hashlib.sha256(path.read_bytes()).hexdigest()==receipt['cache_sha256']
        y,x=receipt['y'],receipt['x'];counts={};maximum={}
        with np.load(path) as data:
            valid=data['dv'][y:y+256,x:x+256]>0
            for task in ['new','dem']:
                target=(data[task][y:y+256,x:x+256]==1)&valid
                labels,n=ndimage.label(target,np.ones((3,3)))
                sizes=np.bincount(labels.ravel())[1:];counts[task]=int(target.sum());maximum[task]=int(sizes.max()) if n else 0
        eligible=sum(counts.values())>0 and max(maximum.values())<=64
        audit=dict(id=row['id'],aoi=receipt['aoi'],counts=counts,max_component=maximum,eligible=eligible);audits.append(audit)
        if eligible:candidates[receipt['aoi']].append((r,audit))
    selected=[];selection=[]
    for aoi,group in sorted(candidates.items()):
        # Deterministic TRAIN-label criterion; no checkpoint predictions or validation used.
        r,audit=min(group,key=lambda v:(-v[1]['counts']['dem'],-sum(v[1]['counts'].values()),hashlib.sha256(v[0]['row']['id'].encode()).hexdigest()))
        selected.append(r);selection.append(audit)
    allregions={r['receipt']['aoi'] for r in records}
    assert len(selected)>=16 and len({r['row']['id'] for r in selected})==len(selected)
    protocol=dict(complete=True,selected_windows=len(selected),available_aois=len(allregions),selected_aois=len(candidates),
        missing_aois=sorted(allregions-set(candidates)),eligible_windows=sum(a['eligible'] for a in audits),
        selection='One per AOI; both new and dem valid8-connected components <=64 pixels; at least one valid event; rank dem support then total support then ID hash.',
        totals={k:sum(a['counts'][k] for a in selection) for k in ['new','dem']},
        source_windows_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),gt_changed=False,validation_used=False,
        limitation='Valid fragments are not full building instances; labels not certified physical demolition. Selected-set fit is not generalization.',training_started=False)
    for name,value in [('WINDOWS.json',selected),('SELECTION.json',selection),('CANDIDATES.json',audits),('PROTOCOL.json',protocol)]:
        (OUT/name).write_text(json.dumps(value,indent=2),encoding='utf8')
    (OUT/'source.py').write_bytes(Path(__file__).read_bytes());print(json.dumps(protocol),flush=True)


if __name__=='__main__':main()
