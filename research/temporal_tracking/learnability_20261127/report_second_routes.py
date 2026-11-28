"""Consolidate verified fixed-endpoint routing comparisons without model selection."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_second_routes_review_20261128_v1'


def main():
    records=[];receipts={};reference=None
    for version,label in [(2,'SECOND 同时更新两部分'),(3,'SECOND 只更新判断层'),(4,'SECOND 只更新特征')]:
        run=ROOT/f'work/temporal_second_joint_20261128_v{version}'
        audit=ROOT/f'work/temporal_second_joint_audit_20261128_v{version}/RESULTS.json'
        check=json.loads(audit.read_text('utf8'));assert check['complete'] and check['full_validation_replay_exact']
        same=[json.loads((run/name).read_text('utf8')) for name in ['EXPOSURES.json','SECOND_WINDOWS.json','INITIAL_REPLAY.json']]
        if reference is None:reference=same
        else:assert same==reference
        result=json.loads((run/'RESULTS.json').read_text('utf8'));assert result['complete'] and result['final']['step']==2500
        if version==2:records.append(('不加入 SECOND',result['control_sn7'],result['control_second']))
        records.append((label,result['final']['sn7'],result['final']['second']))
        receipts[str(audit.relative_to(ROOT))]=hashlib.sha256(audit.read_bytes()).hexdigest()
    rows=[]
    for label,sn7,second in records:
        s=sn7['metrics']
        rows.append(dict(arm=label,second_new=second['new']['f1'],second_dem=second['dem']['f1'],
            sn7_new=s['sn7/new']['f1'],sn7_dem=s['sn7/dem']['f1'],sn7_stable=s['sn7/stable']['f1'],
            stable_missing=s['sn7/temporal_stable_missing']['false_positive_rate'],flicker=s['sn7/temporal_presence_flicker']['false_positive_rate']))
    keys=list(rows[0])[1:];higher=set(keys)-{'stable_missing','flicker'}
    dominates=lambda a,b:all(a[k]>=b[k] if k in higher else a[k]<=b[k] for k in keys) and any(a[k]!=b[k] for k in keys)
    relations=[dict(better=a['arm'],worse=b['arm']) for a in rows for b in rows if a is not b and dominates(a,b)]
    coverage=json.loads((ROOT/'work/temporal_source_coverage_20261128_v1/RESULTS.json').read_text('utf8'))['coverage']
    OUT.mkdir(exist_ok=False)
    result=dict(complete=True,rows=rows,dominance_relations=relations,initialization_and_exposures_matched=True,audit_sha256=receipts,
        recent_training_coverage=coverage,production_qualified=False,
        scope='Fixed2500 endpoints, same source2000,500 updates, native internal validation; no winner selected from scalar averages. Validation reused for development.')
    (OUT/'RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
    labels=['训练方式','SECOND 新建 F1','SECOND 拆除 F1','SN7 新建 F1','SN7 拆除 F1','SN7 stable F1','稳定存在漏失率 ↓','闪烁率 ↓']
    body=''.join('<tr><td>'+r['arm']+'</td>'+''.join(f'<td>{r[k]*100:.3f}%</td>' for k in keys)+'</tr>' for r in rows)
    table='<table><tr>'+''.join('<th>'+k+'</th>' for k in labels)+'</tr>'+body+'</table>'
    (OUT/'comparison.html').write_text('<!doctype html><meta charset="utf-8"><title>四种梯度路径完整对照</title><style>body{font:16px system-ui;max-width:1400px;margin:40px auto;color:#183044}table{border-collapse:collapse}td,th{border:1px solid #ccd5dd;padding:12px;text-align:right}td:first-child{text-align:left}th{background:#eef3f7}p{line-height:1.7}</style><h1>四种梯度路径：固定终点完整对照</h1><p>所有候选均从同一 2000 步源追加 500 步，使用相同 SN7 窗口顺序。三个 SECOND 分支具有相同样本、初始验证和损失；区别仅为梯度更新哪一部分。两份阶段 checkpoint 的完整验证均已精确复现。</p>'+table+'<p>各配置仍存在取舍；不能凭单项最高值认定整体升级。这里是反复使用的内部开发验证，不是独立测试集或官方论文基准。生产权重未替换。</p><h2>下一步的数据证据</h2><p>近期 SECOND 仅覆盖 256 / 2668 对训练影像（9.60%）；SN7 覆盖 375 / 380 对影像，但每个缓存只取固定窗口。现有 S2Looking 3500 对、BANDON 1689 对训练影像未参与这些增量实验；不代表原父模型从未见过它们。</p><p>继续训练前，应先核对监督语义与来源覆盖。BANDON 的共同可见屋顶标签不能解释为物理身份稳定，且验证必须采用已有的编码修正。当前证据不支持继续盲目微调梯度路径，也不证明扩大数据必然改善。</p>','utf8')
    print(json.dumps(dict(complete=True,dominance_relations=relations),ensure_ascii=True))


if __name__=='__main__':main()
