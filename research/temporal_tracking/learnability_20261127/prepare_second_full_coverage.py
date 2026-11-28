"""Preserve existing256 TRAIN crops and add one fixed crop per remaining pair."""
import collections
import hashlib
import json
import shutil
import traceback
import numpy as np
import train_second_joint_unweighted as run

m=run.m
OUT=m.ROOT/'work/temporal_second_full_preparation_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        rows=[r for r in json.loads((m.b.OLD/'manifest.json').read_text('utf8')) if r['dataset']=='second' and r['split']=='train']
        previous=json.loads((m.ROOT/'work/temporal_second_joint_20261128_v2/SECOND_WINDOWS.json').read_text('utf8'))
        byid={r['id']:r for r in previous};assert len(byid)==256 and len(rows)==2668
        assert len({tuple(r['sources'][:2]) for r in rows})==len(rows)
        windows=[];counts=collections.defaultdict(collections.Counter)
        for i,row in enumerate(sorted(rows,key=lambda r:r['id'])):
            digest=m.b.digest(row['cache']);a=m.b.load_arrays(row);h,w=a['cd'].shape
            if row['id'] in byid:
                receipt=byid[row['id']];assert receipt['cache_sha256']==digest;group='preserved256'
            else:
                seed=hashlib.sha256(('second-full20261128/'+row['id']).encode()).digest()
                y=int.from_bytes(seed[:8],'big')%(h-255);x=int.from_bytes(seed[8:16],'big')%(w-255)
                receipt=dict(id=row['id'],dataset='second',split='train',cache=row['cache'],cache_sha256=digest,
                    y=y,x=x,target='hash_uniform_native_crop',human_reviewed=False,acquisition_precision='no invented acquisition date')
                group='added2412'
            y,x=receipt['y'],receipt['x'];assert 0<=y<=h-256 and 0<=x<=w-256
            s=(slice(y,y+256),slice(x,x+256));v=(a['valid'][s]>0)&(a['dv'][s]>0)
            new=(a['new'][s]==1)&v;dem=(a['dem'][s]==1)&v;assert not (new&dem).any()
            counts[group].update(windows=1,valid=int(v.sum()),new=int(new.sum()),dem=int(dem.sum()),new_positive_windows=int(new.any()),dem_positive_windows=int(dem.any()))
            windows.append(receipt)
            if (i+1)%128==0:m.status(OUT,'preparing',records=i+1,total_records=len(rows))
        assert len(windows)==2668 and all(next(w for w in windows if w['id']==r['id'])==r for r in previous)
        order=run.base.c.order_for(1500,len(windows));assert len(order)==3000 and len(set(order))==2668
        m.save(OUT/'WINDOWS.json',windows)
        m.save(OUT/'RESULTS.json',dict(complete=True,counts=dict(counts),source_pairs=2668,preserved_crops=256,
            updates_per_arm=1500,second_exposures_per_arm=3000,expanded_unique_pairs=len(set(order)),
            scope='One fixed native256 crop per existing TRAIN source pair; full source coverage, not full spatial pixel coverage. Prior256 targeted crops preserved; added crops are hash-uniform without label selection.',
            comparison='Same1500 updates for subset256 and expanded2668 from source2000, identical losses/SN7 order/optimizer; no validation-based sample choice.',
            gt_changed=False,test_or_validation_images_read=0,production_qualified=False))
        shutil.copy2(__file__,OUT/'source.py');m.status(OUT,'complete');print(json.dumps(dict(counts)))
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise


if __name__=='__main__':main()
