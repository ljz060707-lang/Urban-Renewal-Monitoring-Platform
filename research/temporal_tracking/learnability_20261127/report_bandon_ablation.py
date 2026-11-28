"""Three-arm comparison, requiring completed independent replay and roof evaluation."""
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_bandon_ablation_review_20261128_v1'


def main():
    specs={
        'control':('temporal_second_coverage_expanded_20261128_v1','temporal_bandon_roof_baseline_20261128_v1','temporal_second_coverage_audit_20261128_v1'),
        'full':('temporal_bandon_joint_20261128_v1','temporal_bandon_roof_final_20261128_v1','temporal_bandon_joint_audit_20261128_v1'),
        'without_joint':('temporal_bandon_without_joint_20261128_v1','temporal_bandon_without_joint_roof_20261128_v1','temporal_bandon_without_joint_audit_20261128_v1')}
    evidence={};arms={};overlays=[]
    def read(path):
        evidence[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text('utf8'))
    for arm,(train,roof,audit) in specs.items():
        folder=ROOT/'work'/train;rf=ROOT/'work'/roof
        result=read(folder/'RESULTS.json');roof_result=read(rf/'RESULTS.json');verified=read(ROOT/'work'/audit/'RESULTS.json')
        assert result['complete'] and roof_result['complete'] and verified['complete']
        gate='all_six_checkpoint_validation_replays_exact' if arm=='control' else 'all_three_sn7_second_replays_exact'
        assert verified[gate]
        checkpoint_hash=hashlib.sha256((folder/'last.pth').read_bytes()).hexdigest()
        assert read(rf/'PROTOCOL.json')['source_sha256']==checkpoint_hash
        if arm!='control':assert verified['checkpoint_sha256']['3500']==checkpoint_hash
        overlays.append(read(rf/'OVERLAY_SHA256.json'))
        arms[arm]=dict(train=result['final'],roof=roof_result['metrics'])
    assert overlays[0]==overlays[1]==overlays[2]
    full_exposure=read(ROOT/'work'/specs['full'][0]/'EXPOSURES.json')
    assert full_exposure==read(ROOT/'work'/specs['without_joint'][0]/'EXPOSURES.json')
    rows=[]
    for dataset,tasks in [('second',['new','dem']),('sn7',['new','dem','stable','temporal_stable_missing','temporal_presence_flicker']),('bandon',['stable','presence1','presence2','stable_event_false_alarm'])]:
        for task in tasks:
            lower=task in ['temporal_stable_missing','temporal_presence_flicker','stable_event_false_alarm']
            metrics={arm:(values['roof'][task] if dataset=='bandon' else values['train']['second'][task] if dataset=='second' else values['train']['sn7']['metrics']['sn7/'+task]) for arm,values in arms.items()}
            assert len({(v['support'],v['pixels']) for v in metrics.values()})==1
            for field in (['f1','recall'] if task in ['new','dem'] else ['false_positive_rate' if lower else 'f1']):
                values={arm:v[field] for arm,v in metrics.items()}
                rows.append(dict(dataset=dataset,task=task,metric=field,lower_is_better=lower,values=values,delta_vs_full_pp=100*(values['without_joint']-values['full']),delta_vs_control_pp=100*(values['without_joint']-values['control'])))
    OUT.mkdir(exist_ok=False)
    (OUT/'RESULTS.json').write_text(json.dumps(dict(complete=True,rows=rows,source_sha256=evidence,production_qualified=False,scope='Three arms, fixed development validation; no independent test or overall winner inferred.'),indent=2),'utf8')
    body=''
    for r in rows:
        label=html.escape('/'.join([r['dataset'],r['task'],r['metric']]))
        cells=''.join(f'<td>{100*r["values"][arm]:.3f}%</td>' for arm in specs)
        body+=f'<tr><td>{label}</td>{cells}<td>{r["delta_vs_full_pp"]:+.3f}</td><td>{r["delta_vs_control_pp"]:+.3f}</td></tr>'
    page='<!doctype html><meta charset="utf-8"><title>BANDON三组消融对照</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:9px}p{line-height:1.8}</style><h1>BANDON 三组完整验证对照</h1><p>比较不加BANDON、加入全部BANDON监督、仅移除BANDON四状态项三组。后两组从相同断点按相同数据曝光顺序训练1500步。全部阶段权重已复核，最终BANDON评估使用同一修正标签。</p><table><tr><th>指标</th><th>不加BANDON</th><th>全部监督</th><th>移除四状态项</th><th>相对全部/百分点</th><th>相对不加/百分点</th></tr>'+body+'</table><p>F1和recall越高越好，false_positive_rate越低越好。分别报告拆除召回、稳定漏失和闪烁，不按改善指标个数判断整体升级。不同数据源的stable定义不同。本报告仅为内部开发验证，未证明独立泛化或建筑身份连续，未替换生产权重。</p>'
    (OUT/'comparison.html').write_text(page,'utf8')
    print(json.dumps(dict(complete=True,rows=len(rows))))


if __name__=='__main__':main()
