"""Separate continued updates from additional triplet supervision, after full audit."""
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_duration_review_20261128_v1'


def main():
    specs={
        'source':('temporal_bandon_without_joint_20261128_v1','temporal_bandon_without_joint_roof_20261128_v1','temporal_bandon_without_joint_audit_20261128_v1','all_three_sn7_second_replays_exact'),
        'duration':('temporal_duration_control_20261128_v1/control','temporal_duration_roof_control_20261128_v1','temporal_duration_control_audit_20261128_v1','all_three_replays_exact'),
        'triplet':('temporal_triplet_marginal_20261128_v2/control','temporal_triplet_roof_control_20261128_v2','temporal_triplet_marginal_audit_20261128_v2','all_six_replays_exact')}
    evidence={};arms={};overlays=[]
    def read(path):
        raw=path.read_bytes();evidence[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    for arm,(train,roof,audit,gate) in specs.items():
        folder=ROOT/'work'/train;rf=ROOT/'work'/roof
        result=read(folder/'RESULTS.json');roof_result=read(rf/'RESULTS.json');verified=read(ROOT/'work'/audit/'RESULTS.json')
        assert result['complete'] and roof_result['complete'] and verified['complete'] and verified[gate]
        checkpoint_hash=hashlib.sha256((folder/'last.pth').read_bytes()).hexdigest()
        assert read(rf/'PROTOCOL.json')['source_sha256']==checkpoint_hash
        assert (verified['checkpoint_sha256']['3500'] if arm=='source' else verified['checkpoint_sha256']['control']['5000'])==checkpoint_hash
        overlays.append(read(rf/'OVERLAY_SHA256.json'));arms[arm]=dict(train=result['final'],roof=roof_result['metrics'])
    assert overlays[0]==overlays[1]==overlays[2]
    assert read(ROOT/'work/temporal_duration_pipeline_20261128_v1/RESULTS.json')['all_training_and_validation_complete']
    exposures={arm:read(ROOT/'work'/specs[arm][0]/'EXPOSURES.json') for arm in ['duration','triplet']}
    assert set(exposures['duration'])=={'sn7','second','bandon'}
    assert all(values==exposures['triplet'][key] for key,values in exposures['duration'].items())
    protocols={arm:read(ROOT/'work'/specs[arm][0]/'PROTOCOL.json') for arm in ['duration','triplet']}
    for key in ['start','end','source_sha256','base_objective']:assert protocols['duration'][key]==protocols['triplet'][key]
    assert all(v['consistency_coefficient']==0 for v in protocols.values())
    assert protocols['duration']['triplet_supervision_coefficient']==0 and protocols['triplet']['triplet_supervision_coefficient']==.5
    rows=[];regional=[]
    for dataset,tasks in [('second',['new','dem']),('sn7',['new','dem','stable','temporal_stable_missing','temporal_presence_flicker']),('bandon',['stable','presence1','presence2','stable_event_false_alarm'])]:
        for task in tasks:
            lower=task in ['temporal_stable_missing','temporal_presence_flicker','stable_event_false_alarm']
            metrics={arm:(v['roof'][task] if dataset=='bandon' else v['train']['second'][task] if dataset=='second' else v['train']['sn7']['metrics']['sn7/'+task]) for arm,v in arms.items()}
            assert len({(v['support'],v['pixels']) for v in metrics.values()})==1
            for field in (['f1','recall'] if task in ['new','dem'] else ['false_positive_rate' if lower else 'f1']):
                values={arm:v[field] for arm,v in metrics.items()}
                rows.append(dict(dataset=dataset,task=task,metric=field,lower_is_better=lower,values=values,triplet_minus_duration_pp=100*(values['triplet']-values['duration']),duration_minus_source_pp=100*(values['duration']-values['source'])))
    keys=sorted(k for k in arms['source']['train']['sn7']['metrics'] if k.startswith('aoi/') and k.endswith('/dem'))
    assert len(keys)==5
    for key in keys:regional.append(dict(aoi=key.split('/')[1],metrics={arm:v['train']['sn7']['metrics'][key] for arm,v in arms.items()}))
    for arm,v in arms.items():
        for count in ['tp','fp','fn','tn','support','pixels']:assert sum(r['metrics'][arm][count] for r in regional)==v['train']['sn7']['metrics']['sn7/dem'][count]
    OUT.mkdir(exist_ok=False)
    result=dict(complete=True,rows=rows,regional=regional,source_sha256=evidence,production_qualified=False,scope='Equal1500 updates and original-source exposures. Extra triplet supervision also increases examples and compute; does not isolate sample count from loss weight. Internal development validation, not independent generalization.')
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),'utf8')
    body=''
    for r in rows:
        label=html.escape('/'.join([r['dataset'],r['task'],r['metric']]))
        cells=''.join(f'<td>{100*r["values"][arm]:.3f}%</td>' for arm in specs)
        body+=f'<tr><td>{label}</td>{cells}<td>{r["triplet_minus_duration_pp"]:+.3f}</td><td>{r["duration_minus_source_pp"]:+.3f}</td></tr>'
    page='<!doctype html><meta charset="utf-8"><title>训练时长与三期监督对照</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:9px}p{line-height:1.8}</style><h1>继续训练与新增三期监督：完整对照</h1><p>两组从同一3500步权重继续1500步，SN7、SECOND、BANDON原有曝光顺序相同。比较仅继续训练与额外加入三期内原始标签监督；均不加入一致性项。额外监督组计算量和样本量更多，不能进一步区分样本数量与损失权重的作用。</p><table><tr><th>指标</th><th>3500步起点</th><th>仅继续训练5000</th><th>加入三期监督5000</th><th>三期减继续/百分点</th><th>继续减起点/百分点</th></tr>'+body+'</table><p>F1与recall越高越好，false_positive_rate越低越好。全部阶段权重已独立复算，终点完成相同修正标签下的完整BANDON验证。这里仍是反复使用的内部开发验证，不代表独立测试或生产合格。</p><h2>分区域拆除</h2><table><tr><th>AOI</th><th>GT像素</th><th>起点TP</th><th>继续训练TP</th><th>三期监督TP</th></tr>'
    for r in regional:page+='<tr><td>'+html.escape(r['aoi'])+'</td><td>'+str(r['metrics']['source']['support'])+'</td>'+''.join('<td>'+str(r['metrics'][a]['tp'])+'</td>' for a in specs)+'</tr>'
    (OUT/'comparison.html').write_text(page+'</table>','utf8');print(json.dumps(dict(complete=True,metrics=len(rows))))


if __name__=='__main__':main()
