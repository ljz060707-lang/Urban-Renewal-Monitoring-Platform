"""Count evaluation GT support without model inference or parameter selection."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import collections,hashlib,json,re,time
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work/temporal_20261125'
TASKS=(('cd','valid'),('new','dv'),('dem','dv'),('stable','sv'))

def count_record(row):
    with np.load(row['cache']) as z:
        arrays={k:z[k] for k in ('cd','valid','dv','new','dem','stable','sv')}
    shape=arrays['cd'].shape
    assert len(shape)==2 and 0<min(shape) and max(shape)<=512
    assert all(a.shape==shape for a in arrays.values())
    if row['dataset']=='bandon':
        # Formal training derives only directional negatives from known no-change.
        arrays['dv']=((arrays['valid']>0)&(arrays['cd']==0))
    counts={row['dataset']+'/'+task:dict(
        support=int(np.count_nonzero((arrays[task]>0)&(arrays[mask]>0))),
        pixels=int(np.count_nonzero(arrays[mask]>0))) for task,mask in TASKS}
    stable=(arrays['stable']>0)&(arrays['sv']>0)
    counts[row['dataset']+'/stable_event_false_alarm']=dict(support=0,pixels=int(stable.sum()))
    quadrants=[q for q in range(4) if (q//2)*256<shape[0] and(q%2)*256<shape[1]]
    observations=[]
    if row['dataset']=='sn7':
        match=re.fullmatch(r'(.+)_(\d{4}_\d{2})_(\d{4}_\d{2})_(\d+)_(\d+)',row['id'])
        assert match is not None
        aoi,t1,t2,y,x=match.groups()
        stable=np.pad(stable,((0,512-shape[0]),(0,512-shape[1])))
        for q in quadrants:
            yy=(q//2)*256;xx=(q%2)*256
            observations.append(((aoi,y,x,q),(t1,t2,stable[yy:yy+256,xx:xx+256])))
    return counts,len(quadrants),observations

def cohort_counts(observations):
    transitions=dates=groups=0
    for rows in observations.values():
        chain=[];chains=[]
        for row in sorted(rows,key=lambda r:r[0]):
            if chain and chain[-1][1]!=row[0]:chains.append(chain);chain=[]
            chain.append(row)
        if chain:chains.append(chain)
        for chain in chains:
            if len(chain)<3:continue
            persistent=int(np.logical_and.reduce([r[2] for r in chain]).sum())
            if not persistent:continue
            groups+=1;transitions+=persistent*len(chain);dates+=persistent*(len(chain)+1)
    return transitions,dates,groups

def audit(rows,progress=False,verify_evaluator_cohort=False):
    totals=collections.defaultdict(lambda:dict(support=0,pixels=0))
    observations=collections.defaultdict(list);windows=0
    with ThreadPoolExecutor(max_workers=2) as pool:
        for n,(counts,count,records) in enumerate(pool.map(count_record,rows),1):
            windows+=count
            for key,values in counts.items():
                for metric,value in values.items():totals[key][metric]+=value
            for key,record in records:observations[key].append(record)
            if progress and n%500==0:print('GT_RECORDS',n,'/',len(rows),flush=True)
    transitions,dates,groups=cohort_counts(observations)
    if verify_evaluator_cohort:
        from train import temporal_stability_counts
        present=np.ones((256,256),bool)
        reference={key:[(a,b,present,present,valid) for a,b,valid in records] for key,records in observations.items()}
        flips,missing,reference_groups=temporal_stability_counts(reference)
        assert int(flips.sum())==transitions and int(missing.sum())==dates and reference_groups==groups
    totals['sn7/temporal_presence_flicker']=dict(support=0,pixels=transitions)
    totals['sn7/temporal_stable_missing']=dict(support=0,pixels=dates)
    return dict(native_records=len(rows),windows=windows,metrics=dict(totals),temporal_stable_groups=groups)

def main():
    start=time.time();raw=(WORK/'manifest.json').read_bytes();rows=json.loads(raw)
    result=dict(scope='GT denominators only; no model predictions or test images read',
        manifest_sha256=hashlib.sha256(raw).hexdigest(),created=start,splits={})
    for split in ('validation','evaluation'):
        result['splits'][split]=audit([r for r in rows if r['split']==split],progress=True,verify_evaluator_cohort=True)
    result['temporal_denominator_crosscheck']=dict(status='matched_evaluator_cohort_counts',
        scope='GT count arithmetic only; all-present placeholders are not model predictions or accuracy results',
        counts={split:dict(groups=data['temporal_stable_groups'],
            pixel_transition_count=data['metrics']['sn7/temporal_presence_flicker']['pixels'],
            pixel_date_count=data['metrics']['sn7/temporal_stable_missing']['pixels']) for split,data in result['splits'].items()})
    validation=[r for r in rows if r['split']=='validation'];monitor=[]
    for dataset in sorted(set(r['dataset'] for r in validation)):
        group=sorted([r for r in validation if r['dataset']==dataset],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest())
        monitor+=group[:24]
    expected=audit(monitor)
    observed=json.loads((WORK/'runs/baseline/initial_metrics.json').read_text())
    for key,values in expected['metrics'].items():
        if '/temporal_' in key:continue
        assert all(observed[key][metric]==value for metric,value in values.items()),key
    result['monitor_support_crosscheck']=dict(status='matched_existing_monitor_metrics',windows=expected['windows'])
    result['seconds']=time.time()-start
    target=WORK/'SUPERVISION_DENOMINATOR_AUDIT.json'
    target.with_suffix('.tmp').write_text(json.dumps(result,indent=2),encoding='utf-8')
    target.with_suffix('.tmp').replace(target)
    print(json.dumps({k:dict(records=v['native_records'],windows=v['windows'],temporal_groups=v['temporal_stable_groups']) for k,v in result['splits'].items()}),flush=True)
    print('MONITOR_SUPPORT_MATCHED',expected['windows'],'SECONDS',result['seconds'],flush=True)

if __name__=='__main__':main()
