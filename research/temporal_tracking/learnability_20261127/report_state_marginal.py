"""Matched marginal occupancy supervision review after full independent replay."""
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_state_marginal_review_20261128_v1'


def main():
    specs={
        'source':('temporal_bandon_without_joint_20261128_v1','temporal_bandon_without_joint_roof_20261128_v1','temporal_bandon_without_joint_audit_20261128_v1','all_three_sn7_second_replays_exact'),
        'duration':('temporal_duration_control_20261128_v1/control','temporal_duration_roof_control_20261128_v1','temporal_duration_control_audit_20261128_v1','all_three_replays_exact'),
        'marginal':('temporal_state_marginal_20261128_v1/marginal','temporal_state_marginal_roof_marginal_20261128_v1','temporal_state_marginal_audit_20261128_v1','all_three_replays_exact')}
    evidence={};arms={};overlays=[]
    def read(path):
        raw=path.read_bytes();evidence[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    for arm,(train,roof,audit,gate) in specs.items():
        folder=ROOT/'work'/train;rf=ROOT/'work'/roof
        result=read(folder/'RESULTS.json');roof_result=read(rf/'RESULTS.json');verified=read(ROOT/'work'/audit/'RESULTS.json')
        assert result['complete'] and roof_result['complete'] and verified['complete'] and verified[gate]
        checkpoint_hash=hashlib.sha256((folder/'last.pth').read_bytes()).hexdigest()
        assert read(rf/'PROTOCOL.json')['source_sha256']==checkpoint_hash
        assert (verified['checkpoint_sha256']['3500'] if arm=='source' else verified['checkpoint_sha256']['marginal' if arm=='marginal' else 'control']['5000'])==checkpoint_hash
        overlays.append(read(rf/'OVERLAY_SHA256.json'));arms[arm]=dict(train=result['final'],roof=roof_result['metrics'])
    assert overlays[0]==overlays[1]==overlays[2]
    assert read(ROOT/'work/temporal_duration_pipeline_20261128_v1/RESULTS.json')['all_training_and_validation_complete']
    assert read(ROOT/'work/temporal_state_marginal_pipeline_20261128_v1/RESULTS.json')['all_training_and_validation_complete']
    exposures={arm:read(ROOT/'work'/specs[arm][0]/'EXPOSURES.json') for arm in ['duration','marginal']}
    assert set(exposures['duration'])=={'sn7','second','bandon'}
    assert all(values==exposures['marginal'][key] for key,values in exposures['duration'].items())
    protocols={arm:read(ROOT/'work'/specs[arm][0]/'PROTOCOL.json') for arm in ['duration','marginal']}
    for key in ['start','end','source_sha256','base_objective']:assert protocols['duration'][key]==protocols['marginal'][key]
    assert all(v['consistency_coefficient']==0 for v in protocols.values())
    assert protocols['duration'].get('marginal_coefficient',0)==0 and protocols['marginal']['marginal_coefficient']==.5
    rows=[];regional=[]
    for dataset,tasks in [('second',['new','dem']),('sn7',['new','dem','stable','temporal_stable_missing','temporal_presence_flicker']),('bandon',['stable','presence1','presence2','stable_event_false_alarm'])]:
        for task in tasks:
            lower=task in ['temporal_stable_missing','temporal_presence_flicker','stable_event_false_alarm']
            metrics={arm:(v['roof'][task] if dataset=='bandon' else v['train']['second'][task] if dataset=='second' else v['train']['sn7']['metrics']['sn7/'+task]) for arm,v in arms.items()}
            assert len({(v['support'],v['pixels']) for v in metrics.values()})==1
            for field in (['f1','recall'] if task in ['new','dem'] else ['false_positive_rate' if lower else 'f1']):
                values={arm:v[field] for arm,v in metrics.items()}
                rows.append(dict(dataset=dataset,task=task,metric=field,lower_is_better=lower,values=values,marginal_minus_duration_pp=100*(values['marginal']-values['duration']),duration_minus_source_pp=100*(values['duration']-values['source'])))
    keys=sorted(k for k in arms['source']['train']['sn7']['metrics'] if k.startswith('aoi/') and k.endswith('/dem'))
    assert len(keys)==5
    for key in keys:regional.append(dict(aoi=key.split('/')[1],metrics={arm:v['train']['sn7']['metrics'][key] for arm,v in arms.items()}))
    for arm,v in arms.items():
        for count in ['tp','fp','fn','tn','support','pixels']:assert sum(r['metrics'][arm][count] for r in regional)==v['train']['sn7']['metrics']['sn7/dem'][count]
    OUT.mkdir(exist_ok=False)
    result=dict(complete=True,rows=rows,regional=regional,source_sha256=evidence,production_qualified=False,scope='Equal1500 updates and identical original-source exposures. Only SN7 marginal occupancy BCE0.5 is added. Internal development validation, not independent generalization.')
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),'utf8')
    body=''
    for r in rows:
        label=html.escape('/'.join([r['dataset'],r['task'],r['metric']]))
        cells=''.join(f'<td>{100*r["values"][arm]:.3f}%</td>' for arm in specs)
        body+=f'<tr><td>{label}</td>{cells}<td>{r["marginal_minus_duration_pp"]:+.3f}</td><td>{r["duration_minus_source_pp"]:+.3f}</td></tr>'
    page='<!doctype html><meta charset="utf-8"><title>Joint-state occupancy supervision</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:9px}</style><h1>Matched joint-state occupancy supervision</h1><p>Same3500 initialization,1500 updates, source exposure order and optimizer restoration. Marginal BCE0.5 on original known SN7 per-date occupancy labels is the sole intervention. Unknown labels excluded independently. No new joint labels or identity labels.</p><table><tr><th>Metric</th><th>Source3500</th><th>Control5000</th><th>Marginal5000</th><th>Marginal minus control pp</th><th>Control minus source pp</th></tr>'+body+'</table><p>All checkpoints independently replayed; full corrected BANDON evaluation complete. Internal development validation only, not independent test or production qualification.</p><h2>Regional demolition</h2><table><tr><th>AOI</th><th>GT pixels</th><th>Source TP</th><th>Control TP</th><th>Marginal TP</th></tr>'
    for r in regional:page+='<tr><td>'+html.escape(r['aoi'])+'</td><td>'+str(r['metrics']['source']['support'])+'</td>'+''.join('<td>'+str(r['metrics'][a]['tp'])+'</td>' for a in specs)+'</tr>'
    (OUT/'comparison.html').write_text(page+'</table>','utf8');print(json.dumps(dict(complete=True,metrics=len(rows))))


if __name__=='__main__':main()
