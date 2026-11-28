"""TRAIN-only metadata inventory of joinable SN7 monthly source intervals."""
import collections
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_train_sequence_inventory_20261128_v1'
PATTERN=re.compile(r'(.+)_(\d{4}_\d{2})_(\d{4}_\d{2})_(\d+)_(\d+)$')


def main():
    manifest=ROOT/'work/temporal_20261125/manifest.json'
    windows=ROOT/'work/temporal_sn7_1024_preparation_20261128_v1/WINDOWS.json'
    raw=manifest.read_bytes();all_rows=json.loads(raw)
    rows=[r for r in all_rows if r['dataset']=='sn7' and r['split']=='train']
    groups=collections.defaultdict(list)
    for row in rows:
        match=PATTERN.fullmatch(row['id']);assert match
        aoi,first,last,y,x=match.groups();assert first<last
        groups[aoi,y,x].append((first,last,row))
    fixed=json.loads(windows.read_text('utf8'));crops=collections.defaultdict(set)
    for item in fixed:
        assert item['row']['split']=='train'
        receipt=item['receipt'];crops[item['row']['id']].add((receipt['y'],receipt['x']))
    chains=[];aoi_stats=collections.defaultdict(lambda:collections.Counter())
    for (aoi,y,x),items in sorted(groups.items()):
        starts=collections.defaultdict(list)
        for first,last,row in items:starts[first].append((last,row))
        for first,middle,left in items:
            for last,right in starts.get(middle,[]):
                # Exact same middle source image and annotation, not merely the same date token.
                image_equal=left['sources'][1]==right['sources'][0]
                label_equal=left['sources'][3]==right['sources'][2]
                assert image_equal and label_equal
                common=sorted(crops[left['id']]&crops[right['id']])
                chains.append(dict(aoi=aoi,tile=[int(y),int(x)],months=[first,middle,last],left_id=left['id'],right_id=right['id'],middle_image=left['sources'][1],middle_annotation=left['sources'][3],matching_fixed_crop_coordinates=common))
                aoi_stats[aoi]['tile_chains']+=1
                aoi_stats[aoi]['matching_fixed_crop_chains']+=bool(common)
    unique={(v['aoi'],tuple(v['months'])) for v in chains}
    # Source naming gives monthly mosaic identifiers, not exact acquisition dates.
    source_dates=collections.defaultdict(set)
    for (aoi,y,x),items in groups.items():
        for first,last,row in items:source_dates[aoi].update([first,last])
    summary=dict(train_records=len(rows),train_aois=len(source_dates),tile_chains=len(chains),unique_aoi_month_triplets=len(unique),aois_with_chains=len(aoi_stats),chains_with_identical_existing_crop=sum(bool(v['matching_fixed_crop_coordinates']) for v in chains),fixed_training_windows=len(fixed),min_months_per_aoi=min(map(len,source_dates.values())),max_months_per_aoi=max(map(len,source_dates.values())))
    OUT.mkdir(exist_ok=False)
    (OUT/'CHAINS.json').write_text(json.dumps(chains,indent=2),'utf8')
    result=dict(complete=True,summary=summary,aoi_stats=dict(aoi_stats),source_sha256={'manifest':hashlib.sha256(raw).hexdigest(),'windows':hashlib.sha256(windows.read_bytes()).hexdigest()},images_or_labels_read=0,optimizer_updates=0,scope='TRAIN metadata only. Joinable monthly source identities do not prove cached middle pixels/masks agree, valid three-date GT, exact acquisition dates, geometry alignment, or useful sequence supervision. SECOND and BANDON were not treated as dated monthly sequences.',next_required='Verify shared-middle cached pixels and native presence labels on fixed TRAIN chains before introducing triplet supervision; retain unknown/cloud masks and real interval identifiers.')
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),'utf8');print(json.dumps(summary))


if __name__=='__main__':main()
