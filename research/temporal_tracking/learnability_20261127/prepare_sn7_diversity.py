"""Prepare unchanged-GT SN7 crops across every TRAIN AOI; no GPU inference."""
from pathlib import Path
import collections, hashlib, importlib.util, json

spec=importlib.util.spec_from_file_location('expanded',Path(__file__).with_name('expand_second.py'))
x=importlib.util.module_from_spec(spec);spec.loader.exec_module(x)
m=x.m
OUT=m.ROOT/'work/temporal_sn7_diversity_preparation_20261128_v1'


def aoi(row):return row['id'].rsplit('_',6)[0]


def main():
    OUT.mkdir(exist_ok=False)
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
    rows=[r for r in rows if r['dataset']=='sn7' and r['split']=='train']
    audit=json.loads((m.ROOT/'work/temporal_event_support_audit_20261127/ROWS.json').read_text('utf8'))
    support={r['id']:r for r in audit if r['dataset']=='sn7' and r['split']=='train'}
    groups=collections.defaultdict(list)
    for row in rows:groups[aoi(row)].append(row)
    records=[];targets=collections.Counter();pixels=collections.Counter();fallbacks=0
    for region,group in sorted(groups.items()):
        group=sorted(group,key=lambda r:hashlib.sha256((str(m.SEED)+r['id']).encode()).hexdigest())
        used=set()
        for requested in ('new','dem','stable','ordinary')*2:
            found=None
            for target in dict.fromkeys((requested,'stable','ordinary')):
                for row in group:
                    if row['id'] in used:continue
                    if target in ('new','dem') and support[row['id']][target+'_valid']==0:continue
                    if target=='stable' and row.get('target_counts',{}).get('stable',0)==0:continue
                    found=m.fixed_crop(row,target)
                    if found is not None:break
                if found is not None:break
            if found is None:raise ValueError('Not enough distinct valid training windows in '+region)
            sample,receipt=found
            used.add(row['id']);targets[target]+=1;fallbacks+=target!=requested
            valid=(sample['valid']>0)&(sample['dv']>0)
            counts={key:int(((sample[key]>0)&valid).sum()) for key in ('new','dem')}
            pixels.update(counts)
            receipt.update(aoi=region,requested_target=requested,valid_event_pixels=counts)
            records.append(dict(row=row,receipt=receipt))
    assert len({r['row']['id'] for r in records})==len(records)==len(groups)*8
    m.save(OUT/'WINDOWS.json',records)
    m.save(OUT/'PROTOCOL.json',dict(prepared=True,source='sn7',split='train',aoi_count=len(groups),
        windows=len(records),windows_per_aoi=8,actual_targets=dict(targets),fallback_count=fallbacks,
        valid_event_pixels=dict(pixels),parent_sha256=m.a.PARENT_SHA,manifest_sha256=m.b.MANIFEST_SHA,
        masks='unchanged valid/dv; never reinstate excluded boundary pixels',
        change_from_small_fit='larger pool plus equal AOI allocation; effects not separately identified',
        time='source months, not exact acquisitions',test_images_read=0,evaluation_images_read=0,
        training_started=False,physical_events_independently_confirmed=False))
    print((OUT/'PROTOCOL.json').read_text('utf8'))


if __name__=='__main__':main()
