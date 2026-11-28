"""Require completed replay and corrected roof evaluation before final comparison."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_bandon_joint_review_20261128_v1'


def main():
    paths=dict(control=ROOT/'work/temporal_second_coverage_expanded_20261128_v1/RESULTS.json',
        candidate=ROOT/'work/temporal_bandon_joint_20261128_v1/RESULTS.json',
        audit=ROOT/'work/temporal_bandon_joint_audit_20261128_v1/RESULTS.json',
        roof_control=ROOT/'work/temporal_bandon_roof_baseline_20261128_v1/RESULTS.json',
        roof_candidate=ROOT/'work/temporal_bandon_roof_final_20261128_v1/RESULTS.json')
    data={k:json.loads(p.read_text('utf8')) for k,p in paths.items()}
    assert all(v['complete'] for v in data.values()) and data['audit']['all_three_sn7_second_replays_exact']
    assert data['roof_candidate']['control_metrics']==data['roof_control']['metrics']
    roof_folder=paths['roof_candidate'].parent;base_folder=paths['roof_control'].parent
    assert json.loads((roof_folder/'OVERLAY_SHA256.json').read_text('utf8'))==json.loads((base_folder/'OVERLAY_SHA256.json').read_text('utf8'))
    assert json.loads((roof_folder/'PROTOCOL.json').read_text('utf8'))['source_sha256']==data['audit']['checkpoint_sha256']['3500']
    rows=[]
    for dataset,keys in [('second',['new','dem']),('sn7',['new','dem','stable','temporal_stable_missing','temporal_presence_flicker']),('bandon',['stable','presence1','presence2','stable_event_false_alarm'])]:
        for task in keys:
            lower=task in ['temporal_stable_missing','temporal_presence_flicker','stable_event_false_alarm']
            field='false_positive_rate' if lower else 'f1'
            def metric(arm):
                if dataset=='bandon':return data['roof_'+arm]['metrics'][task]
                r=data[arm]['final']
                return r['second'][task] if dataset=='second' else r['sn7']['metrics']['sn7/'+task]
            control,candidate=metric('control'),metric('candidate')
            assert control['support']==candidate['support'] and control['pixels']==candidate['pixels']
            delta=candidate[field]-control[field]
            rows.append(dict(dataset=dataset,task=task,metric=field,lower_is_better=lower,control=control[field],candidate=candidate[field],delta_percentage_points=100*delta,
                improved=(delta<0 if lower else delta>0),unchanged=delta==0,support=control['support'],pixels=control['pixels']))
    OUT.mkdir(exist_ok=False)
    result=dict(complete=True,rows=rows,all_validation_completed=True,source_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},
        production_qualified=False,scope='Matched1500-update addition of BANDON to existing SN7/fullSECOND schedule; additional data and compute. Repeated internal validation only. No identity tracking metric or independent test claim.')
    (OUT/'RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
    names={'new':'新建','dem':'拆除','stable':'stable / 稳定屋顶','presence1':'前期屋顶存在','presence2':'后期屋顶存在','temporal_stable_missing':'稳定存在漏失','temporal_presence_flicker':'存在状态闪烁','stable_event_false_alarm':'稳定屋顶事件误报'}
    body=''
    for r in rows:
        status='持平' if r['unchanged'] else '改善' if r['improved'] else '退步'
        body+=f"<tr><td>{r['dataset'].upper()}</td><td>{names[r['task']]} {'↓' if r['lower_is_better'] else 'F1 ↑'}</td><td>{100*r['control']:.3f}%</td><td>{100*r['candidate']:.3f}%</td><td>{r['delta_percentage_points']:+.3f}</td><td>{status}</td></tr>"
    html='<!doctype html><meta charset="utf-8"><title>BANDON监督完整对照</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto;color:#203548}p{line-height:1.7}table{border-collapse:collapse;width:100%}th,td{padding:10px;border:1px solid #ccd5dd;text-align:right}td:first-child,td:nth-child(2){text-align:left}th{background:#edf3f7}</style><h1>加入 BANDON 屋顶监督：完整验证对照</h1><p>两组从相同2000步源追加1500步，SN7、SECOND样本顺序相同。候选额外加入0.5倍BANDON有效监督；不是等算力对照。三份候选checkpoint已精确复现SN7/SECOND指标，最终权重已完成全部修正BANDON验证。</p><table><tr><th>数据源</th><th>指标</th><th>原对照</th><th>加入BANDON</th><th>变化/百分点</th><th>方向</th></tr>'+body+'</table><p>需同时看收益与损失，不能只用单项改善认定整体升级。SN7 stable 与 BANDON 共同可见屋顶标签口径不同，不能横向比较数值；BANDON 未提供这里所需的变化区新建/拆除方向GT，也不证明个体建筑身份连续。</p><p>所有结果均为重复使用的内部开发验证。原始标签、缓存及生产权重未修改；此报告不代表独立测试通过或生产可用。</p>'
    (OUT/'comparison.html').write_text(html,'utf8');print(json.dumps(dict(complete=True,improved=sum(r['improved'] for r in rows),total_metrics=len(rows))))


if __name__=='__main__':main()
