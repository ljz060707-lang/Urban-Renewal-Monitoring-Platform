"""Report completed, independently replayed arms; never infer unfinished metrics."""
import datetime
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_scannet_consistency_20261128_v1'


def main():
    evidence={}
    def read(p):
        b=p.read_bytes(); evidence[str(p.relative_to(ROOT))]=hashlib.sha256(b).hexdigest()
        return json.loads(b)
    source=read(ROOT/'work/temporal_scannet_duration_20261128_v1/audit/RESULTS.json')
    old=read(ROOT/'work/temporal_native_feature_transfer_20261128_v1/native/RESULTS.json')['final']['second']
    rows=[('旧模型参照（不同训练预算）',old),('共同起点6000步',source['metrics'])]
    statuses={};completed={};protocols={}
    for arm in ('control','consistent'):
        folder=OUT/arm
        statuses[arm]=read(folder/'STATUS.json') if (folder/'STATUS.json').exists() else {'stage':'not_started'}
        if not (folder/'RESULTS.json').exists():continue
        result=read(folder/'RESULTS.json')
        assert result['complete'] and result['full_validation_replay_exact']
        assert result['checkpoint_sha256']==hashlib.sha256((folder/'last.pth').read_bytes()).hexdigest()
        p=read(folder/'PROTOCOL.json'); assert p['source_sha256']==source['checkpoint_sha256']
        assert p['coefficient']==(0. if arm=='control' else 1.)
        p.pop('arm');p.pop('coefficient');protocols[arm]=p
        for task in ('new','dem'):
            c=result['metrics'][task];r=source['metrics'][task]
            assert c['tp']+c['fn']==r['tp']+r['fn']==old[task]['support']
            assert sum(c[k] for k in ('tp','fp','fn','tn'))==old[task]['pixels']
        completed[arm]=result
        rows.append(('原配置7000步' if arm=='control' else '一致性约束7000步',result['metrics']))
    complete=(OUT/'RESULTS.json').exists()
    deltas={}
    if complete:
        pipeline=read(OUT/'RESULTS.json')
        assert pipeline['complete'] and pipeline['matched_protocols']
        assert len(completed)==2 and protocols['control']==protocols['consistent']
        for task in ('new','dem'):
            a,b=[completed[k]['metrics'][task] for k in ('control','consistent')]
            deltas[task]={k:b[k]-a[k] for k in ('f1','precision','recall','tp','fp','fn')}
    attribution={}
    error_paths={a:ROOT/f'work/temporal_scannet_consistency_errors_{a}_20261128_v1/RESULTS.json' for a in ('control','consistent')}
    if complete and all(p.exists() for p in error_paths.values()):
        for arm,p in error_paths.items():
            r=read(p)
            assert r['complete'] and r['partition_counts_reconcile']
            assert r['checkpoint_sha256']==completed[arm]['checkpoint_sha256']
            for task in ('new','dem'):
                assert all(r['counts'][task][k]==completed[arm]['metrics'][task][k] for k in ('tp','fp','fn','tn'))
            attribution[arm]=r['counts']
    now=datetime.datetime.now().astimezone().isoformat()
    summary=dict(snapshot_at=now,complete=complete,statuses=statuses,completed=completed,
                 treatment_minus_control=deltas,error_attribution=attribution,evidence_sha256=evidence,
                 independent_test=False,production_weights_replaced=False)
    (OUT/'COMPARISON.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>语义一致性对照</title>
<style>body{font:16px system-ui;max-width:1150px;margin:32px auto;line-height:1.7;color:#193348}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #ccd6df;text-align:right}td:first-child,th:first-child{text-align:left}</style>
<h1>语义一致性是否减少伪变化？</h1>'''
    body+=f'<p>报告快照：{html.escape(now)}。两组均已完成并复核：{complete}。</p>'
    body+='<p>共同6000步权重与优化器状态，各续训1000步；相同采样、学习率与0.5变化门限。唯一干预是标签兼容语义一致性：未变化区鼓励预测一致，变化且已知类别不同时鼓励不同；同类别变化区不施加此项。原始GT不改写。</p>'
    for arm,s in statuses.items():body+=f'<p>{arm}：{html.escape(str(s.get("stage")))}；步数{html.escape(str(s.get("step","尚未开始")))}。</p>'
    body+='<table><tr><th>模型／任务</th><th>F1</th><th>精确率</th><th>召回率</th><th>正确识别像素</th><th>误报像素</th></tr>'
    for label,metrics in rows:
        for task,name in [('new','新建'),('dem','拆除')]:
            c=metrics[task]
            body+=f'<tr><td>{label}／{name}</td>'+''.join(f'<td>{c[k]*100:.3f}%</td>' for k in ('f1','precision','recall'))+f'<td>{c["tp"]:,}</td><td>{c["fp"]:,}</td></tr>'
    body+='</table><p>只有完成独立重载全量验证的组才显示分数。300对既有内部开发验证，不是独立测试；旧模型训练预算不同，仅作系统水平参照。SECOND结果不能证明SN7稳定建筑或微小拆除已有改善。</p>'
    if complete:
        body+='<h2>一致性组减去同预算对照组</h2><ul>'
        for task,name in [('new','新建'),('dem','拆除')]:
            d=deltas[task];body+=f'<li>{name}：F1 {100*d["f1"]:+.3f}个百分点；误报像素{d["fp"]:+,}；漏报像素{d["fn"]:+,}。</li>'
        body+='</ul>'
        if attribution:
            body+='<h2>未变化区伪方向的减少</h2><ul>'
            for task,name in [('new','新建'),('dem','拆除')]:
                a,b=[attribution[arm][task] for arm in ('control','consistent')]
                reduction=a['fp_unchanged']-b['fp_unchanged'];total=a['fp']-b['fp']
                body+=f'<li>{name}：未变化区误报由{a["fp_unchanged"]:,}降为{b["fp_unchanged"]:,}，减少{reduction:,}，占该任务全部误报减少量的{100*reduction/total:.2f}%。</li>'
            body+='</ul><p>此分解支持未变化区伪方向减少这一现象，但真实变化漏检也增加；不能只据此宣称全部任务或独立数据泛化改善。</p>'
    else:body+='<p>配对实验尚未完成，暂不判断一致性约束是否有效。</p>'
    (OUT/'comparison.html').write_text(body+'</html>',encoding='utf-8')
    print(json.dumps(dict(complete=complete,completed_arms=list(completed))))


if __name__=='__main__':main()
