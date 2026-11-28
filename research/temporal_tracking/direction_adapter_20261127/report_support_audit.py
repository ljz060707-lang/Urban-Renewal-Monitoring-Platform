"""Render saved label counts without reopening imagery or changing masks."""
from pathlib import Path
import html,json
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_event_support_audit_20261127'
summary=json.loads((OUT/'SUMMARY.json').read_text(encoding='utf-8'))
body='<meta charset="utf-8"><h1>有效事件监督审计</h1><p>仅检查既有训练和验证标签，不读取evaluation/Test。以下为标签像素和有效监督口径，不能解释为真实物理新建或拆除数量。</p><table border="1"><tr><th>数据/分区</th><th>事件</th><th>原正像素</th><th>有效正像素</th><th>保留比例</th><th>原正例块</th><th>实际无效块</th></tr>'
for group,v in summary.items():
    for event in ('new','dem'):
        body+='<tr><td>'+html.escape(group)+'</td><td>'+event+'</td><td>'+str(v[event+'_raw'])+'</td><td>'+str(v[event+'_valid'])+'</td><td>%.2f%%</td>'%(100*v[event+'_valid']/max(v[event+'_raw'],1))+'<td>'+str(v[event+'_raw_positive_rows'])+'</td><td>'+str(v[event+'_raw_pool_invalid_rows'])+'</td></tr>'
body+='</table><p>SN7有效事件存在/缺席标签未发现冲突。SECOND的presence为未知，本项不能作为SECOND存在状态一致性的验证。有效掩膜剔除了边界与身份歧义，因此不能直接放宽掩膜来追求指标。</p><p>采样修正：按训练来源的有效事件像素建立正例池；每个batch2含一个有效事件裁块和一个上下文裁块。方向适配阶段不使用方向标签关闭的S2Looking，其变化指标继续在验证中检查。验证阈值与标签均不改写。</p><p>两组使用相同FP32残差融合、相同种子和样本预算。若未超过已有候选则保留epoch0；所有指标仍为内部验证内选结果。</p>'
(OUT/'监督审计.html').write_text(body,encoding='utf-8')
