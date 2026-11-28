"""Train directions on audited event support with one event crop per batch."""
from pathlib import Path
import argparse,collections,hashlib,importlib.util,json,random,sys,traceback

spec=importlib.util.spec_from_file_location('precise_direction',Path(__file__).with_name('spatial_retry.py'))
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
a=p.a
WORK=a.ROOT/'work/temporal_valid_event_sampling_20261127_v1'
AUDIT=a.ROOT/'work/temporal_event_support_audit_20261127'
ORIGINAL_POOLS=a.e.pools_for


def valid_pools(rows,counts):
    pools=ORIGINAL_POOLS(rows)
    for source in ('sn7','second'):
        for event in ('new','dem'):
            pools[(source,event)]=[i for i,r in enumerate(rows) if r['dataset']==source
                and counts[(source,r['id'])][event+'_valid']>0]
    return pools


def plan_for(pools,count,round_number):
    if count%2:raise ValueError('Paired event/context batches require an even sample count')
    rng=random.Random(a.e.SEED+round_number);plan=[]
    for _ in range(count//2):
        # One guaranteed direction-positive crop; order stays matched across arms.
        options=[(s,t) for s in ('sn7','second') for t in ('new','dem') if pools.get((s,t))]
        if not options:raise ValueError('No audited event-positive training rows')
        source,target=rng.choice(options)
        plan.append((rng.choice(pools[(source,target)]),target,rng.randrange(2**31)))
        source=rng.choices(['sn7','second','bandon'],[.35,.35,.3])[0]
        target='stable' if source=='sn7' and pools.get((source,'stable')) else 'ordinary'
        plan.append((rng.choice(pools[(source,target)]),target,rng.randrange(2**31)))
    return plan


class GuaranteedEventPairs(a.e.EventPairs):
    def __getitem__(self,item):
        result=super().__getitem__(item)
        if item[1] in ('new','dem'):
            valid=(result['valid']>0)&(result['dv']>0)
            if not bool((((result['new']>0)|(result['dem']>0))&valid).any()):
                raise ValueError('Audited event crop lost all valid event pixels')
        return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--kind',choices=['linear','spatial'],required=True);args=parser.parse_args()
    records=json.loads((AUDIT/'ROWS.json').read_text(encoding='utf-8'))
    counts={(r['dataset'],r['id']):r for r in records if r['split']=='train'}
    WORK.mkdir(exist_ok=True)
    a.Model=p.PreciseResidualModel;a.WORK=WORK
    a.e.pools_for=lambda rows:valid_pools(rows,counts)
    a.e.sampling_plan=plan_for;a.e.EventPairs=GuaranteedEventPairs
    a.b.SAVE(WORK/('SUPPORT_PROTOCOL_'+args.kind+'.json'),dict(
        audit_sha256=a.b.digest(AUDIT/'ROWS.json'),audit_scope='train+validation labels; sampling uses train only',
        sampling='one audited positive SN7/SECOND event per batch2 plus SN7 stable/SECOND ordinary/BANDON context; S2Looking not used for direction-only updates',
        masks='source valid and dv unchanged; no boundary relaxation or GT editing',
        numerical_protocol='FP32 direction residual fusion in both arms',
        other_settings='same parent, seed, optimizer, loss,8rounds*128batch2,early stop6,selection gates and threshold as sealed direction trial',
        production_qualified=False,test_images_read=0,evaluation_images_read=0))
    a.main()


if __name__=='__main__':
    try:main()
    except Exception:
        if WORK.exists():a.b.SAVE(WORK/'LAST_FAILURE.json',dict(traceback=traceback.format_exc()))
        raise
