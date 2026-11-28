"""Deterministic capped TRAIN-only small-demolition sampling, no tensor changes."""
import collections
import random


def make_order(original,records,candidates,seed):
    assert len(original)==5000 and len(records)==1024
    mapping={r['row']['id']:i for i,r in enumerate(records)}
    groups=collections.defaultdict(list)
    for row in candidates:
        if row['eligible'] and row['counts']['dem']>0:
            assert row['id'] in mapping and max(row['max_component'].values())<=64
            groups[row['aoi']].append(mapping[row['id']])
    assert len(groups)==32 and sum(map(len,groups.values()))==200
    rng=random.Random(seed+725);queues={};positions=collections.Counter();mixed=list(original);receipts=[]
    for region,indices in sorted(groups.items()):
        queues[region]=sorted(indices);rng.shuffle(queues[region])
    regions=[]
    for pos in range(4000,5000,4):
        if not regions:
            regions=sorted(groups);rng.shuffle(regions)
        region=regions.pop();cursor=positions[region]
        if cursor and cursor%len(queues[region])==0:rng.shuffle(queues[region])
        chosen=queues[region][cursor%len(queues[region])];positions[region]+=1
        mixed[pos]=chosen
        receipts.append(dict(position=pos,step=pos//2+1,batch_slot=pos%2,aoi=region,
            original_index=original[pos],selected_index=chosen,id=records[chosen]['row']['id']))
    assert len(receipts)==250 and mixed[:4000]==original[:4000]
    assert all(mixed[i]==original[i] for i in range(4000,5000) if i%4)
    eligible={i for v in groups.values() for i in v}
    def summary(order):
        segment=order[4000:5000]
        return dict(exposures=len(segment),unique_windows=len(set(segment)),aois=len({records[i]['receipt']['aoi'] for i in segment}),
                    eligible_small_dem_exposures=sum(i in eligible for i in segment))
    audit=dict(passed=True,control=summary(original),mixed=summary(mixed),replacement_draws=250,
        unchanged_original_slots=750,actually_changed_slots=sum(mixed[i]!=original[i] for i in range(4000,5000)),
        replacement_unique_windows=len({r['selected_index'] for r in receipts}),replacement_draws_by_aoi=dict(positions),
        eligible_windows=200,eligible_aois=32,interpretation='25percent replacement draws, not25percent total small-event frequency; original slots may already contain small events. Native labels and images unchanged.')
    return mixed,receipts,audit
