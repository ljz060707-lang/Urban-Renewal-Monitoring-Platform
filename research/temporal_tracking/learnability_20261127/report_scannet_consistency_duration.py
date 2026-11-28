"""Snapshot of cumulative paired continuation; intermediate evaluations labelled."""
import datetime
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_scannet_consistency_duration_20261128_v1'
PARENT=ROOT/'work/temporal_scannet_consistency_20261128_v1'


def main():
    evidence={}
    def read(p):
        raw=p.read_bytes();evidence[str(p.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    parent=read(PARENT/'RESULTS.json')
    assert parent['complete'] and parent['matched_protocols']
    statuses={};points={};protocols={}
    for arm in ('control','consistent'):
        folder=OUT/arm
        statuses[arm]=read(folder/'STATUS.json') if (folder/'STATUS.json').exists() else dict(stage='not_started')
        points[arm]={7000:dict(metrics=parent['arms'][arm]['metrics'],replay_exact=True)}
        if (folder/'PROTOCOL.json').exists():
            p=read(folder/'PROTOCOL.json')
            assert p['source_sha256']==parent['arms'][arm]['checkpoint_sha256']
            assert p['coefficient']==(0 if arm=='control' else 1)
            assert p['parent_protocol_sha256']==hashlib.sha256((PARENT/arm/'PROTOCOL.json').read_bytes()).hexdigest()
            for k in ('arm','coefficient','source_sha256','parent_protocol_sha256'):p.pop(k)
            protocols[arm]=p
        for path in sorted(folder.glob('validation_*.json')):
            step=int(path.stem.split('_')[1]);m=read(path)
            if step==7000:
                assert m==points[arm][7000]['metrics'];continue
            assert step in (8000,9000,10000)
            for task in ('new','dem','cd'):
                c=m[task];r=parent['arms'][arm]['metrics'][task]
                assert c['tp']+c['fn']==r['tp']+r['fn']
                assert sum(c[k] for k in ('tp','fp','fn','tn'))==sum(r[k] for k in ('tp','fp','fn','tn'))
                assert abs(c['f1']-2*c['tp']/max(1,2*c['tp']+c['fp']+c['fn']))<1e-12
            points[arm][step]=dict(metrics=m,replay_exact=False)
        if (folder/'RESULTS.json').exists():
            r=read(folder/'RESULTS.json');assert r['complete'] and r['full_validation_replay_exact']
            assert r['checkpoint_sha256']==hashlib.sha256((folder/'last.pth').read_bytes()).hexdigest()
            assert points[arm][10000]['metrics']==r['metrics'];points[arm][10000]['replay_exact']=True
    matched=len(protocols)==2
    if matched:assert protocols['control']==protocols['consistent']
    complete=(OUT/'RESULTS.json').exists()
    if complete:
        r=read(OUT/'RESULTS.json');assert r['complete'] and r['matched_cumulative_contrast'] and matched
        assert all(points[a][10000]['replay_exact'] for a in points)
    deltas={}
    for step in sorted(set(points['control']) & set(points['consistent'])):
        deltas[step]={}
        for task in ('new','dem','cd'):
            c=points['control'][step]['metrics'][task]
            t=points['consistent'][step]['metrics'][task]
            deltas[step][task]={k:t[k]-c[k] for k in ('f1','precision','recall','fp','fn')}
        deltas[step]['both_replayed']=all(points[a][step]['replay_exact'] for a in points)
    now=datetime.datetime.now().astimezone().isoformat()
    summary=dict(snapshot_at=now,complete=complete,statuses=statuses,points=points,
                 both_current_protocols_matched=matched,matched_step_deltas=deltas,
                 evidence_sha256=evidence,independent_test=False)
    (OUT/'COMPARISON.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>一致性累计对照续训</title>
<style>body{font:16px system-ui;max-width:1150px;margin:32px auto;line-height:1.7;color:#193348}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #ccd6df;text-align:right}td:first-child,th:first-child{text-align:left}</style>
<h1>一致性约束的收益能否随训练保持？</h1>'''
    body+=f'<p>快照：{html.escape(now)}；配对续训全部完成并复核：{complete}。</p>'
    body+='<p>两组从共同6000步起点分支，7000步后分别继承各自权重、优化器与随机状态续至10000步。它们在7000步的模型状态不同，这是既有干预的累计结果。采样顺序、学习率和门限保持相同，唯一持续差异为一致性项系数0或1。</p>'
    for arm,s in statuses.items():body+=f'<p>{arm}：{html.escape(str(s.get("stage")))}，记录步数{s.get("step","尚未开始")}。</p>'
    body+='<table><tr><th>组／步数／任务</th><th>F1</th><th>精确率</th><th>召回率</th><th>误报像素</th><th>复核状态</th></tr>'
    for step in (7000,8000,9000,10000):
        for arm in ('control','consistent'):
            if step not in points[arm]:continue
            r=points[arm][step]
            for task,name in [('new','新建'),('dem','拆除')]:
                c=r['metrics'][task];body+=f'<tr><td>{arm}／{step}／{name}</td>'+''.join(f'<td>{100*c[k]:.3f}%</td>' for k in ('f1','precision','recall'))+f'<td>{c["fp"]:,}</td><td>{"独立重载一致" if r["replay_exact"] else "训练内完整验证，未独立重放"}</td></tr>'
    body+='</table><h2>同一步数的净变化</h2><p>以下均为一致性组减普通组。F1、精确率和召回率以百分点表示；误报和漏报以像素数表示，负数表示减少。单项改善不等于整体胜出。</p><table><tr><th>步数／任务</th><th>F1变化</th><th>精确率变化</th><th>召回率变化</th><th>误报变化</th><th>漏报变化</th><th>复核状态</th></tr>'
    for step,d in deltas.items():
        for task,name in [('new','新建'),('dem','拆除')]:
            c=d[task]
            body+=f'<tr><td>{step}／{name}</td>'+''.join(f'<td>{100*c[k]:+.3f}</td>' for k in ('f1','precision','recall'))+''.join(f'<td>{c[k]:+,}</td>' for k in ('fp','fn'))+f'<td>{"双方独立重载一致" if d["both_replayed"] else "训练内完整验证，待独立复核"}</td></tr>'
    body+='</table><p>300对既有内部开发验证，不是独立测试。当前训练步数不等于最新已验证步数。未产生的分数不展示，不跨步数宣称同预算收益；同时关注误报与漏报。正式权重未替换，SECOND结果不代表SN7稳定状态已解决。</p></html>'
    (OUT/'comparison.html').write_text(body,encoding='utf-8')
    print(json.dumps(dict(complete=complete,steps={a:list(p) for a,p in points.items()})))


if __name__=='__main__':main()
