"""Three-arm comparison, requiring completed independent replay and roof evaluation."""
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_triplet_marginal_review_20261128_v2'


def main():
    specs={
        'source':('temporal_bandon_without_joint_20261128_v1','temporal_bandon_without_joint_roof_20261128_v1','temporal_bandon_without_joint_audit_20261128_v1'),
        'control':('temporal_triplet_marginal_20261128_v2/control','temporal_triplet_roof_control_20261128_v2','temporal_triplet_marginal_audit_20261128_v2'),
        'consistency':('temporal_triplet_marginal_20261128_v2/consistency','temporal_triplet_roof_consistency_20261128_v2','temporal_triplet_marginal_audit_20261128_v2')}
    evidence={};arms={};overlays=[]
    def read(path):
        evidence[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text('utf8'))
    for arm,(train,roof,audit) in specs.items():
        folder=ROOT/'work'/train;rf=ROOT/'work'/roof
        result=read(folder/'RESULTS.json');roof_result=read(rf/'RESULTS.json');verified=read(ROOT/'work'/audit/'RESULTS.json')
        assert result['complete'] and roof_result['complete'] and verified['complete']
        gate='all_three_sn7_second_replays_exact' if arm=='source' else 'all_six_replays_exact'
        assert verified[gate]
        checkpoint_hash=hashlib.sha256((folder/'last.pth').read_bytes()).hexdigest()
        assert read(rf/'PROTOCOL.json')['source_sha256']==checkpoint_hash
        assert (verified['checkpoint_sha256']['3500'] if arm=='source' else verified['checkpoint_sha256'][arm]['5000'])==checkpoint_hash
        overlays.append(read(rf/'OVERLAY_SHA256.json'))
        arms[arm]=dict(train=result['final'],roof=roof_result['metrics'])
    assert overlays[0]==overlays[1]==overlays[2]
    full_exposure=read(ROOT/'work'/specs['control'][0]/'EXPOSURES.json')
    assert full_exposure==read(ROOT/'work'/specs['consistency'][0]/'EXPOSURES.json')
    pipeline=read(ROOT/'work/temporal_triplet_pipeline_20261128_v2/RESULTS.json');assert pipeline['all_training_and_validation_complete']
    protocols={arm:read(ROOT/'work'/specs[arm][0]/'PROTOCOL.json') for arm in ['control','consistency']}
    for key in protocols['control']:
        if key not in ['arm','consistency_coefficient']:assert protocols['control'][key]==protocols['consistency'][key]
    assert protocols['control']['consistency_coefficient']==0 and protocols['consistency']['consistency_coefficient']==.5
    assert protocols['control']['source_sha256']==read(ROOT/'work'/specs['source'][1]/'PROTOCOL.json')['source_sha256']
    rows=[]
    for dataset,tasks in [('second',['new','dem']),('sn7',['new','dem','stable','temporal_stable_missing','temporal_presence_flicker']),('bandon',['stable','presence1','presence2','stable_event_false_alarm'])]:
        for task in tasks:
            lower=task in ['temporal_stable_missing','temporal_presence_flicker','stable_event_false_alarm']
            metrics={arm:(values['roof'][task] if dataset=='bandon' else values['train']['second'][task] if dataset=='second' else values['train']['sn7']['metrics']['sn7/'+task]) for arm,values in arms.items()}
            assert len({(v['support'],v['pixels']) for v in metrics.values()})==1
            for field in (['f1','recall'] if task in ['new','dem'] else ['false_positive_rate' if lower else 'f1']):
                values={arm:v[field] for arm,v in metrics.items()}
                rows.append(dict(dataset=dataset,task=task,metric=field,lower_is_better=lower,values=values,delta_vs_matched_control_pp=100*(values['consistency']-values['control']),delta_vs_source_pp=100*(values['consistency']-values['source'])))
    regional=[]
    for task in ['new','dem','stable']:
        keys=sorted(k for k in arms['source']['train']['sn7']['metrics'] if k.startswith('aoi/') and k.endswith('/'+task))
        assert len(keys)==5
        for key in keys:
            values={arm:v['train']['sn7']['metrics'][key] for arm,v in arms.items()}
            assert len({(v['support'],v['pixels']) for v in values.values()})==1
            regional.append(dict(aoi=key.split('/')[1],task=task,metrics=values))
        for arm,v in arms.items():
            metrics=v['train']['sn7']['metrics']
            for count in ['tp','fp','fn','tn','support','pixels']:
                assert sum(metrics[key][count] for key in keys)==metrics['sn7/'+task][count]
    OUT.mkdir(exist_ok=False)
    (OUT/'REGIONAL.json').write_text(json.dumps(dict(complete=True,rows=regional,all_counts_reconcile=True,scope='Existing five internal SN7 AOIs; pixel counts are not independent buildings.'),indent=2),'utf8')
    (OUT/'RESULTS.json').write_text(json.dumps(dict(complete=True,rows=rows,source_sha256=evidence,production_qualified=False,scope='Three arms, fixed development validation; no independent test or overall winner inferred.'),indent=2),'utf8')
    body=''
    for r in rows:
        label=html.escape('/'.join([r['dataset'],r['task'],r['metric']]))
        cells=''.join(f'<td>{100*r["values"][arm]:.3f}%</td>' for arm in specs)
        body+=f'<tr><td>{label}</td>{cells}<td>{r["delta_vs_matched_control_pp"]:+.3f}</td><td>{r["delta_vs_source_pp"]:+.3f}</td></tr>'
    page='<!doctype html><meta charset="utf-8"><title>Triplet consistency comparison</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:9px}</style><h1>Triplet consistency: matched exposure comparison</h1><p>Source3500 versus control5000 versus consistency5000. Both trained arms use identical data exposure, original supervision and initialization; only consistency coefficient differs. Source comparison includes extra training and cannot isolate the new loss.</p><table><tr><th>Metric</th><th>Source3500</th><th>Control5000</th><th>Consistency5000</th><th>Delta matched / pp</th><th>Delta source / pp</th></tr>'+body+'</table><p>F1 and recall: higher is better. False positive rate: lower is better. All six checkpoints replayed exactly and both full corrected BANDON endpoints verified. Repeated internal development validation, not independent test or production qualification. Regional demolition coverage must be reviewed separately.</p>'
    region_body=''
    for r in regional:
        if r['task']!='dem':continue
        cells=''.join(f'<td>{r["metrics"][arm]["tp"]}</td><td>{100*r["metrics"][arm]["recall"]:.3f}%</td>' for arm in specs)
        region_body+=f'<tr><td>{html.escape(r["aoi"])}</td><td>{r["metrics"]["source"]["support"]}</td>{cells}</tr>'
    page+='<h2>各区域拆除检出</h2><p>比较各区域正确检出像素与召回率，防止总指标掩盖零检出区域。各区域计数已与总体指标核对一致；这里不是独立建筑数量。</p><table><tr><th>AOI</th><th>GT像素</th><th>源模型TP</th><th>源模型召回</th><th>对照TP</th><th>对照召回</th><th>一致性TP</th><th>一致性召回</th></tr>'+region_body+'</table>'
    (OUT/'comparison.html').write_text(page,'utf8')
    print(json.dumps(dict(complete=True,rows=len(rows))))


if __name__=='__main__':main()
