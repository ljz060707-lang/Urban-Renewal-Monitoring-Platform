"""Descriptive AOI heterogeneity for fixed continuation; no checkpoint selection."""
from pathlib import Path
import json,time

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work/temporal_brightness_long_20261128_v1'

def summarize(metrics):
    regions=sorted({k.rsplit('/',1)[0] for k in metrics if k.startswith('aoi/')})
    result={}
    for task in ('new','dem','stable'):
        values=[dict(aoi=region[4:],**metrics[region+'/'+task]) for region in regions]
        total_tp=sum(v['tp'] for v in values)
        # Metrics are descriptive for five repeatedly-used internal validation AOIs.
        result[task]=dict(regions=values,regions_with_gt=sum(v['support']>0 for v in values),
            regions_with_tp=sum(v['tp']>0 for v in values),
            max_region_share_of_tp=max((v['tp'] for v in values),default=0)/max(total_tp,1),
            macro_f1_supported=sum(v['f1'] for v in values if v['support']>0)/max(sum(v['support']>0 for v in values),1))
        for name in ('tp','fp','fn','tn'):
            assert sum(v[name] for v in values)==metrics['sn7/'+task][name]
    return result

def main():
    parent=json.loads((ROOT/'work/temporal_presence_features_20261128_v1/PARENT.json').read_text('utf8'))
    source=json.loads((ROOT/'work/temporal_brightness_20261128_v1/trainable_fpn/RESULTS.json').read_text('utf8'))
    history_path=WORK/'history.json'
    history=json.loads(history_path.read_text('utf8')) if history_path.exists() else []
    rows=[dict(model='parent',updates=None,by_task=summarize(parent['metrics'])),
          dict(model='source',updates=1000,by_task=summarize(source['final']['validation']['metrics']))]
    rows.extend(dict(model='continuation',updates=v['updates'],by_task=summarize(v['validation']['metrics'])) for v in history)
    out=dict(generated=time.time(),rows=rows,checkpoint_selection=False,
        scope='same five internal validation AOIs, descriptive heterogeneity, not independent city generalization',
        assertions='AOI tp/fp/fn/tn sums exactly equal global counts for each task and checkpoint')
    temp=WORK/'AOI_PROGRESS.tmp';temp.write_text(json.dumps(out,indent=2),encoding='utf8');temp.replace(WORK/'AOI_PROGRESS.json')
    latest=rows[-1]
    print('step',latest['updates'],{k:dict(tp_regions=v['regions_with_tp'],max_tp_share=v['max_region_share_of_tp'],macro_f1=v['macro_f1_supported']) for k,v in latest['by_task'].items()})

if __name__=='__main__':main()
