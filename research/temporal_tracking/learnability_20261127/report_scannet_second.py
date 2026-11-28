"""Build a snapshot report with fixed-mask support checks, never claim parity of budgets."""
import datetime
import argparse
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_scannet_second_20261128_v1'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--duration',action='store_true')
    args=parser.parse_args()
    source=OUT
    folder=ROOT/'work/temporal_scannet_duration_20261128_v1' if args.duration else OUT
    evidence={}
    def read(path):
        raw=path.read_bytes()
        evidence[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    protocol=read(folder/'PROTOCOL.json')
    end=protocol['end'] if args.duration else protocol['steps']
    old=read(ROOT/'work/temporal_native_feature_transfer_20261128_v1/native/RESULTS.json')['final']['second']
    status=read(folder/'STATUS.json')
    points=[]
    paths=[(0,source/'initial.json')]+sorted((int(p.stem.split('_')[1]),p) for p in source.glob('validation_*.json'))
    if args.duration:
        assert read(folder/'validation_1000.json')==read(source/'validation_1000.json')
        assert read(source/'audit/RESULTS.json')['checkpoint_sha256']==protocol['source_sha256']
        paths+=sorted((int(p.stem.split('_')[1]),p) for p in folder.glob('validation_*.json') if int(p.stem.split('_')[1])>1000)
    for step,p in paths:
        if not p.exists(): continue
        result=read(p)
        for task in ('new','dem'):
            c=result[task]
            assert c['tp']+c['fn']==old[task]['support']
            assert sum(c[k] for k in ('tp','fp','fn','tn'))==old[task]['pixels']
            assert abs(c['f1']-2*c['tp']/max(1,2*c['tp']+c['fp']+c['fn']))<1e-12
        points.append(dict(step=step,metrics=result))
    complete=(folder/'COMPLETE.json').exists()
    if complete:
        assert read(folder/'COMPLETE.json')['complete']
        assert points[-1]['step']==end
    now=datetime.datetime.now().astimezone().isoformat()
    summary=dict(snapshot_at=now,training_complete=complete,status=status,points=points,
                 contextual_old_model=old,support_and_pixel_totals_match=True,
                 matched_training_budget=False,independent_test=False,evidence_sha256=evidence)
    (folder/'COMPARISON.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>SECOND专项训练</title>
<style>body{font:16px system-ui;max-width:1100px;margin:36px auto;line-height:1.7;color:#183046}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccd6df;padding:8px;text-align:right}th:first-child,td:first-child{text-align:left}</style>
<h1>SECOND 专项训练：完整 SCanNet 适配基线</h1>'''
    body+=f'<p>报告快照：{html.escape(now)}；训练已完成：{complete}。快照记录第{status["step"]}/{end}步，本页不是实时状态。</p>'
    body+=f'<p>全部编码器参数参与训练，ImageNet初始化；计划{end}步、batch2、256裁剪。无伪标签、无相似性损失，使用原始语义CE和均衡CD BCE。这是适配基线，不是官方论文分数复现。</p>'
    if args.duration:
        body+='<p>0至1000步为首轮，1000至6000步完整继承权重、优化器与随机状态，只增加训练时长；每250步保存断点、每1000步完整验证。不要把最新训练步数当作已验证的模型步数。</p>'
    body+='<p>验证为既有300对内部开发影像，共1200固定窗口。新建/拆除GT支持数和有效像素总数已与旧报告核对一致。旧模型有不同训练来源、历史预算及输出结构，只作当前系统水平的参照；不能把差异归因于单一算法。</p>'
    body+='<table><tr><th>模型／步数</th><th>新建 F1</th><th>新建精确率</th><th>新建召回</th><th>拆除 F1</th><th>拆除精确率</th><th>拆除召回</th></tr>'
    rows=[('旧模型参照（native4500）',old)]+[(f'SCanNet {p["step"]}步',p['metrics']) for p in points]
    for label,r in rows:
        body+=f'<tr><td>{html.escape(label)}</td>'+''.join(f'<td>{100*r[t][m]:.3f}%</td>' for t in ('new','dem') for m in ('f1','precision','recall'))+'</tr>'
    body+='</table><h2>如何理解结果</h2><p>训练损失下降不等于验证准确率提升。先看新建与拆除是否同时改善，再看误报与漏报的取舍。SECOND不提供全域稳定建筑GT，本实验不能证明SN7稳定状态或小建筑拆除已有改善。未替换正式模型权重。</p></html>'
    (folder/'comparison.html').write_text(body,encoding='utf-8')
    print(json.dumps(dict(points=len(points),complete=complete,support_matches=True)))


if __name__=='__main__':
    main()
