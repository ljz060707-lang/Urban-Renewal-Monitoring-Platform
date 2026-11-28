"""TRAIN-only class mass under actual paired SECOND update exposures."""
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'work/temporal_second_joint_20261128_v1'
OUT=ROOT/'work/temporal_second_loss_mass_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False)
    records=json.loads((SOURCE/'SECOND_WINDOWS.json').read_text('utf8'))
    exposures=json.loads((SOURCE/'EXPOSURES.json').read_text('utf8'))['second']
    counts=[]
    for r in records:
        assert r['split']=='train'
        assert hashlib.sha256(Path(r['cache']).read_bytes()).hexdigest()==r['cache_sha256']
        with np.load(r['cache']) as a:
            y,x=r['y'],r['x'];s=(slice(y,y+256),slice(x,x+256))
            valid=(a['valid'][s]>0)&(a['dv'][s]>0)
            n=(a['new'][s]==1)&valid;d=(a['dem'][s]==1)&valid
            assert not (n&d).any()
            counts.append(np.array([int((valid&~n&~d).sum()),int(n.sum()),int(d.sum())]))
    original=np.sum([counts[i] for i in exposures],axis=0)
    paired=original+original[[0,2,1]]
    weighted=paired*np.array([1,20,20])
    result=dict(complete=True,train_windows=len(records),original_exposures=len(exposures),
        classes=['no_direction_event','new','dem'],original_counts=original.tolist(),paired_counts=paired.tolist(),
        paired_fraction=(paired/paired.sum()).tolist(),ce_weighted_mass=weighted.tolist(),
        ce_weighted_fraction=(weighted/weighted.sum()).tolist(),
        scope='Exact TRAIN exposure count, not gradients or a performance estimate; Dice remains a separate term.',
        interpretation='SECOND weight20 was inherited from sparse SN7 event weighting. Large event mass after weighting is a hypothesis for high recall and low precision; requires a controlled experiment, not threshold tuning.',
        test_or_validation_images_read=0,gt_changed=False)
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),'utf8')
    shutil.copy2(__file__,OUT/'source.py');print(json.dumps(result))


if __name__=='__main__':main()
