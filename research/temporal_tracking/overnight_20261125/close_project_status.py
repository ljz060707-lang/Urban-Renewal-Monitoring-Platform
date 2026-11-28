# -*- coding: utf-8 -*-
"""Update project status only after canonical-copy and inference postflight."""
from pathlib import Path
import hashlib
import json
import time

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work/temporal_20261125'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def text(path):
    with Path(path).open('r',encoding='utf-8',newline='') as handle:return handle.read()


def write(path,value):
    with Path(path).open('w',encoding='utf-8',newline='') as handle:handle.write(value)


def main():
    audit=read(WORK/'POST_DELIVERY_AUDIT.json')
    assert audit['status']=='canonical_copy_and_selected_inference_verified'
    supervisor=read(WORK/'SUPERVISOR_STATUS.json')
    assert supervisor['stage']=='delivered' and supervisor['status']=='complete'
    report=Path(supervisor['report']);archive=Path(supervisor['weights'])
    status=read(report/'REPORT_STATUS.json');assert status['final'] and status['full_evaluations']==4
    handoff=read(report/'MODEL_HANDOFF.json')
    assert handoff['checkpoint_sha256']==audit['checkpoint_sha256']
    assert handoff['directional_temporal_order_status']=='unqualified_mixed_source_order'
    base_path=archive/'runs/baseline/FULL_EVALUATION.json'
    if not base_path.is_file():base_path=WORK/'runs/baseline/FULL_EVALUATION.json'
    selected_path=Path(handoff['archived_checkpoint']).parent/'FULL_EVALUATION.json'
    if not selected_path.is_file():selected_path=Path(handoff['working_checkpoint']).parent/'FULL_EVALUATION.json'
    base=read(base_path);selected=read(selected_path)
    assert selected['bandon_validation_encoding_corrected']
    b=base['validation']['metrics'];s=selected['validation']['metrics']
    be=base['evaluation']['metrics'];se=selected['evaluation']['metrics']
    report_file=report/'训练报告.html'
    link=f'[最终训练报告](<{report_file.as_posix()}>)'
    summary=(f'2026-11-26 夜间时序训练与完整验收已完成，{link}、指标CSV、训练曲线、四个月份稳定性案例和全部权重已归档。'
             f'本轮按原内选规则保留研究候选 `{handoff["selected_run"]}`；S2Looking作者标签的新建F1由{b["s2looking/new"]["f1"]:.4f}变为{s["s2looking/new"]["f1"]:.4f}，'
             f'拆除F1由{b["s2looking/dem"]["f1"]:.4f}变为{s["s2looking/dem"]["f1"]:.4f}。'
             f'SN7另留历史TRAIN来源AOI评价中的多期跳变率由{be["sn7/temporal_presence_flicker"]["false_positive_rate"]*100:.2f}%变为{se["sn7/temporal_presence_flicker"]["false_positive_rate"]*100:.2f}%，'
             f'持续建筑按日期漏判率由{be["sn7/temporal_stable_missing"]["false_positive_rate"]*100:.2f}%变为{se["sn7/temporal_stable_missing"]["false_positive_rate"]*100:.2f}%；改善与退化并存。'
             'BANDON验证0/255编码已在完整重评中纠正并保留旧记录；训练时的旧监测未纳入这些变化正例，多期跳变和漏判也未参与原F1选模。'
             'S2Looking等来源的真实时间方向尚未统一，方向指标按作者标签口径解释；本轮未认证城市事件方向、跨城市精度或整栋身份追踪，不晋升冻结模型。'
             '下一轮先统一数据协议，再验证GT持续区域的多期一致性训练。')
    path=ROOT/'docs/MODULE_STATUS.md';old=text(path);lines=old.splitlines(keepends=True)
    candidates=[i for i,line in enumerate(lines) if line.startswith('2026-11-26 夜间时序训练')]
    assert len(candidates)==1
    i=candidates[0];ending='\r\n' if lines[i].endswith('\r\n') else '\n'
    lines[i]=summary+ending;write(path,''.join(lines))
    changelog=ROOT/'CHANGELOG.md';old=text(changelog);ending='\r\n' if '\r\n' in old else '\n'
    title='## 2026-11-26 · 时序公开数据训练与验收'
    entry=ending.join([title,'',
        '- 完成三组同预算时序对照及额外续训，保留共同初始化、逐轮记录、最佳/末轮权重与代码来源。',
        '- 完成四组全范围验证、BANDON验证编码重评、固定GT的四个月份存在性案例、独立HTML报告与归档权重实际推理核验。',
        '- 如实保留S2Looking输入时序未统一、原BANDON内选口径缺口和稳定性指标取舍；当前为研究候选，城市冻结模型不替换。',
        f'- 详细指标与边界见{link}。','', ''])
    if title not in old:
        lines=old.splitlines(keepends=True);lines.insert(2,entry);write(changelog,''.join(lines))
    else:assert entry in old
    receipt=dict(status='project_status_updated_after_verified_delivery',completed=time.time(),
        selected_run=handoff['selected_run'],report=str(report_file),
        files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
               for p in (path,changelog)})
    payload=json.dumps(receipt,ensure_ascii=False,indent=2)
    (WORK/'PROJECT_STATUS_UPDATE.json').write_text(payload,encoding='utf-8')
    (archive/'PROJECT_STATUS_UPDATE.json').write_text(payload,encoding='utf-8')
    print(json.dumps(receipt,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
