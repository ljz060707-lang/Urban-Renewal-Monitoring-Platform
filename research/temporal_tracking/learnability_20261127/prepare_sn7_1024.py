"""Expand each TRAIN AOI from8 to32 unique records, retaining prior256 crops."""
from pathlib import Path
import collections,hashlib,importlib.util,json
import torch

spec=importlib.util.spec_from_file_location('prep',Path(__file__).with_name('prepare_sn7_diversity.py'))
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('audit_joint_state.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
m=p.m
OUT=m.ROOT/'work/temporal_sn7_1024_preparation_20261128_v1'


def main():
    OUT.mkdir(exist_ok=False)
    assert m.b.digest(m.b.OLD/'manifest.json')==m.b.MANIFEST_SHA
    rows=json.loads((m.b.OLD/'manifest.json').read_text('utf8'))
    rows=[v for v in rows if v['dataset']=='sn7' and v['split']=='train']
    previous=json.loads((p.OUT/'WINDOWS.json').read_text('utf8'))
    prior={v['row']['id']:v['receipt'] for v in previous}
    audit=json.loads((m.ROOT/'work/temporal_event_support_audit_20261127/ROWS.json').read_text('utf8'))
    support={v['id']:v for v in audit if v['dataset']=='sn7' and v['split']=='train'}
    groups=collections.defaultdict(list)
    for row in rows:groups[p.aoi(row)].append(row)
    availability={region:dict(unique_records=len({v['id'] for v in group}),
        new_valid_records=sum(support[v['id']]['new_valid']>0 for v in group),
        dem_valid_records=sum(support[v['id']]['dem_valid']>0 for v in group)) for region,group in groups.items()}
    m.save(OUT/'AVAILABILITY.json',availability)
    records=[];targets=collections.Counter();totals=collections.Counter();fallbacks=[]
    for region,group in sorted(groups.items()):
        group=sorted(group,key=lambda v:hashlib.sha256((str(m.SEED)+v['id']).encode()).hexdigest());used=set()
        for requested in ('new','dem','stable','ordinary')*8:
            found=None
            for target in dict.fromkeys((requested,'stable','ordinary')):
                for row in group:
                    if row['id'] in used:continue
                    if target in ('new','dem') and support[row['id']][target+'_valid']==0:continue
                    if target=='stable' and row.get('target_counts',{}).get('stable',0)==0:continue
                    found=m.fixed_crop(row,target)
                    if found is not None:break
                if found is not None:break
            if found is None:raise RuntimeError('Insufficient unique valid records: '+region)
            sample,receipt=found;used.add(row['id']);targets[target]+=1
            arrays={k:v.numpy() for k,v in sample.items() if isinstance(v,torch.Tensor)}
            counts=a.audit(arrays);totals.update(counts)
            for task in ('new','dem','stable'):assert counts[task+'/label_mismatch']==0
            if target!=requested:fallbacks.append(dict(id=row['id'],requested=requested,actual=target,aoi=region))
            receipt.update(aoi=region,requested_target=requested,
                valid_event_pixels={k:counts[k+'/positive_total'] for k in ('new','dem')})
            if row['id'] in prior:
                assert all(receipt[k]==prior[row['id']][k] for k in ('x','y','target','cache_sha256'))
            records.append(dict(row=row,receipt=receipt))
        m.save(OUT/'STATUS.json',dict(stage='preparing',completed_aois=len(records)//32,total_aois=len(groups)))
        print('PREPARED',region,len(records),flush=True)
    ids={v['row']['id'] for v in records}
    assert len(ids)==len(records)==1024 and len(groups)==32
    assert set(prior)<=ids
    m.save(OUT/'WINDOWS.json',records)
    m.save(OUT/'PROTOCOL.json',dict(prepared=True,windows=1024,aoi_count=32,windows_per_aoi=32,
        actual_targets=dict(targets),fallbacks=fallbacks,retained_prior_windows=len(prior),prior_crops_unchanged=True,
        totals=dict(totals),manifest_sha256=m.b.MANIFEST_SHA,source_sha256=m.b.digest(Path(__file__)),
        source_split='train only',test_images_read=0,evaluation_images_read=0,validation_images_read=0,
        unique_means='distinct manifest record ids; correlated dates/spatial overlaps are not claimed independent',
        weights='retain256-window baseline loss weights for matched coverage trial, do not recompute automatically',
        training_started=False))
    m.save(OUT/'STATUS.json',dict(stage='complete',windows=1024,training_started=False))
    print(json.dumps(dict(targets=targets,totals=totals,fallback_count=len(fallbacks)),indent=2))


if __name__=='__main__':main()
