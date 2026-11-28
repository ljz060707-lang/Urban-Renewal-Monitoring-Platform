"""Matched frozen/trainable probe report, using only completed evaluation rows."""
import argparse,hashlib,html,json,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--work',default=str(ROOT/'work/temporal_private_encoder_full_probe_20261128_v1'));args=parser.parse_args();work=Path(args.work)
    histories={};hashes={}
    for arm in ('frozen','trainable'):
        path=work/arm/'history.json'
        if path.exists():
            raw=path.read_bytes();histories[arm]=json.loads(raw);hashes[arm]=hashlib.sha256(raw).hexdigest()
    rows=[]
    if len(histories)==2:
        lookup={r['step']:r for r in histories['frozen']}
        for b in histories['trainable']:
            a=lookup[b['step']]
            for split in ('train','validation'):
                for key in a[split]['metrics']:
                    assert a[split]['metrics'][key]['support']==b[split]['metrics'][key]['support']
                    assert a[split]['metrics'][key]['pixels']==b[split]['metrics'][key]['pixels']
            rows.append(dict(step=b['step'],frozen=a,trainable=b))
    body='<meta charset="utf-8"><style>body{font:16px sans-serif;margin:32px}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>私有编码器末级匹配对照</h1>'
    body+='<p>静态快照；每格：冻结 → 可训练。仅比较相同步数，不选择最佳点。内部验证不是独立城市验收。</p>'
    body+='<p>已完成评估步数：'+html.escape(str({k:[r['step'] for r in v] for k,v in histories.items()}))+'</p>'
    for split in ('train','validation'):
        body+='<h2>'+split+'</h2><table><tr><th>步数</th><th>新建F1</th><th>拆除F1</th><th>stable F1</th></tr>'
        for row in rows:
            body+='<tr><td>'+str(row['step'])+'</td>'
            for task in ('new','dem','stable'):
                a=row['frozen'][split]['metrics']['sn7/'+task]['f1'];b=row['trainable'][split]['metrics']['sn7/'+task]['f1']
                body+=f'<td>{a:.2%} → {b:.2%}</td>'
            body+='</tr>'
        body+='</table>'
    receipt=dict(generated=time.time(),history_sha256=hashes,matched_steps=[r['step'] for r in rows],checkpoint_selection=False,production_qualified=False)
    (work/'COMPARISON_RECEIPT.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    (work/'comparison.html').write_text(body,encoding='utf8');print(receipt)


if __name__=='__main__':main()
