"""Refresh matched-step comparison using completed evaluation records only."""
import argparse
import hashlib
import html
import json
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'work/temporal_component_weight_20261128_v2'
CONTROL=ROOT/'work/temporal_brightness_long_20261128_v1'


def read(path):
    raw=path.read_bytes()
    return json.loads(raw),hashlib.sha256(raw).hexdigest()


def main():
    global WORK
    parser=argparse.ArgumentParser();parser.add_argument('--work',default=str(WORK));parser.add_argument('--label',default='小片段监督')
    args=parser.parse_args();WORK=Path(args.work)
    control,ch=read(CONTROL/'history.json')
    path=WORK/'history.json'
    candidate,nh=read(path) if path.exists() else ([],None)
    lookup={r['updates']:r for r in control};rows=[]
    tasks={'new_f1':('sn7/new','f1'), 'dem_f1':('sn7/dem','f1'),
           'stable_f1':('sn7/stable','f1'),
           'missing':('sn7/temporal_stable_missing','false_positive_rate'),
           'flicker':('sn7/temporal_presence_flicker','false_positive_rate'),
           'stable_event_fp':('sn7/stable_event_false_alarm','fp')}
    for row in candidate:
        step=row['updates'];a=lookup[step]['validation']['metrics'];b=row['validation']['metrics']
        for k in a:
            assert a[k]['pixels']==b[k]['pixels'] and a[k]['support']==b[k]['support']
        result=dict(step=step,values={})
        for name,(key,metric) in tasks.items():
            result['values'][name]=dict(control=a[key][metric],candidate=b[key][metric],delta=b[key][metric]-a[key][metric])
        result['train_f1']={task:row['train']['metrics']['sn7/'+task]['f1'] for task in ('new','dem','stable')}
        rows.append(result)
    receipt=dict(generated=time.time(),control_history_sha256=ch,candidate_history_sha256=nh,
        comparison='Matched completed steps, identical validation pixel counts; descriptive repeated internal validation',
        checkpoint_selection=False,production_qualified=False,rows=rows)
    tmp=WORK/'MATCHED_COMPARISON.tmp';tmp.write_text(json.dumps(receipt,indent=2),encoding='utf8');tmp.replace(WORK/'MATCHED_COMPARISON.json')
    status,_=read(WORK/'STATUS.json')
    body='<meta charset="utf-8"><title>小片段监督对照</title><style>body{font:16px sans-serif;margin:32px}td,th{padding:10px;border:1px solid #ddd}table{border-collapse:collapse}</style>'
    body+='<h1>小片段监督：同步数验证对照</h1><p>静态快照；页面生成时状态：'+html.escape(str(status))+'</p>'
    body+='<p>每格为原方案 → 小片段监督。F1越高越好；漏判、跳变、误报越低越好。内部验证重复使用，不代表独立城市精度；不选择最优检查点。</p>'
    body+='<table><tr><th>步数</th><th>新建F1</th><th>拆除F1</th><th>stable F1</th><th>持续漏判</th><th>跳变</th><th>稳定区事件误报像素</th></tr>'
    for row in rows:
        body+='<tr><td>'+str(row['step'])+'</td>'
        for name in tasks:
            v=row['values'][name]
            value=f"{v['control']} → {v['candidate']}" if name=='stable_event_fp' else f"{v['control']:.2%} → {v['candidate']:.2%}"
            body+='<td>'+value+'</td>'
        body+='</tr>'
    body+='</table>' if rows else '</table><p>首个完整验证尚未完成。</p>'
    body=body.replace('小片段监督',html.escape(args.label))
    tmp=WORK/'comparison.tmp';tmp.write_text(body,encoding='utf8');tmp.replace(WORK/'comparison.html')
    print(json.dumps(dict(completed_evaluations=len(rows),latest=rows[-1] if rows else None)))


if __name__=='__main__':main()
