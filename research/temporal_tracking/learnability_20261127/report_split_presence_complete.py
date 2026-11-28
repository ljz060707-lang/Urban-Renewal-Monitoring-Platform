"""Chinese multi-source review gated on all completed matched evaluations."""
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_split_presence_complete_review_20261128_v1'

def main():
    evidence={}
    def read(name):
        raw=(ROOT/name).read_bytes();evidence[name]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    review=read('work/temporal_split_presence_review_20261128_v1/RESULTS.json')
    roof=read('work/temporal_split_presence_roof_pipeline_20261128_v1/RESULTS.json')
    audit=read('work/temporal_split_presence_audit_20261128_v1/RESULTS.json')
    regions=read('work/temporal_split_presence_review_20261128_v1/REGIONAL_NATIVE_SUMMARY.json')
    assert review['complete'] and roof['complete'] and audit['both_endpoint_replays_exact'] and regions['complete']
    for arm in ['control','split']:
        expected=audit['checkpoint_sha256'][arm]['4000']
        assert review['event_sizes'][arm]['checkpoint_sha256']==expected==roof['arms'][arm]['checkpoint_sha256']
        assert hashlib.sha256((ROOT/f'work/temporal_split_presence_20261128_v1/{arm}/last.pth').read_bytes()).hexdigest()==expected
        assert all(roof['arms'][arm][k] for k in ['source_unchanged','cache_unchanged','corrected_overlays_unchanged','matched_corrected_stable_support'])
    rows=[]
    names={'new':'新建','dem':'拆除','stable':'稳定','presence1':'前期建筑存在','presence2':'后期建筑存在','temporal_stable_missing':'持续漏判率','temporal_presence_flicker':'时序跳变率','stable_event_false_alarm':'稳定屋顶上的事件误报率'}
    for r in review['rows']:
        rows.append(dict(source=r['dataset'].upper(),task=r['task'],metric=r['metric'],control=r['values']['control'],split=r['values']['split'],delta_pp=r['delta_pp'],mask='历史评估口径'))
    for task in ['presence1','presence2']:
        c,s=(review['event_sizes'][a]['validation']['native_presence_known'][task] for a in ['control','split'])
        assert (c['pixels'],c['support'])==(s['pixels'],s['support'])
        rows.append(dict(source='SN7',task=task,metric='f1',control=c['f1'],split=s['f1'],delta_pp=100*(s['f1']-c['f1']),mask='全部原生已知0/1标签'))
    for r in roof['comparison']:rows.append(dict(source='BANDON',mask='纠正后的屋顶口径',**r))
    assert len(rows)==19
    small={a:review['event_sizes'][a]['validation']['strata']['dem/1-16'] for a in ['control','split']}
    zero_regions={a:[v['aoi'] for v in review['regional'] if v['metrics'][a]['tp']==0] for a in ['control','split']}
    body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>分开学习：完整对照评估</title><style>body{font:16px/1.65 system-ui;max-width:1200px;margin:36px auto;color:#172b3a}table{border-collapse:collapse;width:100%;margin:18px 0}th,td{border:1px solid #ccd5dc;padding:8px;text-align:left}th{background:#edf3f7}.note{background:#f4f6f8;padding:16px}</style><h1>建筑存在与事件判别分开学习：完整对照评估</h1><p>从同一3500步权重出发，两组均继续训练500步。对照组共享特征解码器；处理组复制一个解码器专门识别两期建筑是否存在，并继承对应优化器状态。原样本、标签、损失与学习率保持一致。处理组增加了参数与计算量，因此实验检验的是整项改动，不能单独证明梯度冲突的因果作用。</p><div class="note">两组终点已独立复算，完整SN7、SECOND和BANDON评估已完成。以下均为反复使用的内部验证结果，不能当作独立测试集成绩。没有替换正式模型。</div><h2>按数据来源和评估口径比较</h2><p>F1和召回率越高越好；持续漏判、跳变和误报率越低越好。不同掩膜的数值不能直接混比。</p><table><tr><th>来源</th><th>任务/指标</th><th>口径</th><th>对照</th><th>分开学习</th><th>差异（百分点）</th></tr>'''
    for r in rows:
        body+=f'<tr><td>{r["source"]}</td><td>{names[r["task"]]}/{r["metric"]}</td><td>{r["mask"]}</td><td>{100*r["control"]:.3f}%</td><td>{100*r["split"]:.3f}%</td><td>{r["delta_pp"]:+.3f}</td></tr>'
    body+='</table><h2>小拆除事件有没有真正检出来</h2><p>以下是原有效GT中的1–16像素连通片段，不等于独立建筑数量；没有放宽标注或有效掩膜。</p><table><tr><th>组别</th><th>正确事件像素/GT像素</th><th>命中片段/全部片段</th><th>两期原生存在状态正确像素</th><th>拆除零检出区域数</th></tr>'
    for arm,label in [('control','对照'),('split','分开学习')]:
        v=small[arm];body+=f'<tr><td>{label}</td><td>{v["tp"]}/{v["pixels"]}</td><td>{v["hit_fragments"]}/{v["fragments"]}</td><td>{v["native_correct"]}</td><td>{len(zero_regions[arm])}</td></tr>'
    body+='</table><h2>如何理解</h2><p>建筑存在识别和事件判别是不同任务。当前存在分支的特征只进入存在输出，事件头仍使用原事件解码器，因此存在F1提高并不保证拆除识别同步改善。原valid掩膜之外还包含歧义或身份排除区域，不能把全部收益都解释为屋顶边缘变好。</p><p>BANDON指标描述可见屋顶存在和共同稳定屋顶，不代表建筑身份连续性或变化像素的新建、拆除方向准确率。全量评估通过只说明结果可复核，不代表方案已达到正式应用要求。</p><h2>证据</h2><ul>'
    for name,digest in evidence.items():body+=f'<li>{html.escape(name)}<br><code>{digest}</code></li>'
    body+='</ul></html>'
    OUT.mkdir(exist_ok=False)
    (OUT/'RESULTS.json').write_text(json.dumps(dict(complete=True,rows=rows,small_demolition=small,zero_regions=zero_regions,source_sha256=evidence,production_qualified=False),indent=2),encoding='utf8')
    (OUT/'comparison.html').write_text(body,encoding='utf8')
    print(json.dumps(dict(complete=True,metrics=len(rows))))

if __name__=='__main__':main()
