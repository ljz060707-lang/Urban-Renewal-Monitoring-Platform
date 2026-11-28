"""Matched native-feature transfer review, gated on endpoint replay and size audits."""
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_native_feature_transfer_review_20261128_v1'


def main():
    evidence={}
    def read(path):
        raw=path.read_bytes();evidence[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    audit=read(ROOT/'work/temporal_native_feature_transfer_audit_20261128_v1/RESULTS.json')
    assert audit['complete'] and audit['both_endpoint_replays_exact'] and audit['matched_exposures']
    assert read(ROOT/'work/temporal_native_feature_transfer_pipeline_20261128_v1/RESULTS.json')['training_and_replays_complete']
    arms={};protocols={};orders={}
    sizes=read(ROOT/'work/temporal_native_feature_transfer_event_sizes_20261128_v1/RESULTS.json')
    assert sizes['native_presence_exact_between_arms']
    assert sizes['complete'] and sizes['validation_counts_exact'] and sizes['cache_unchanged']
    for arm in ['control','native']:
        folder=ROOT/'work/temporal_native_feature_transfer_20261128_v1'/arm
        result=read(folder/'RESULTS.json');assert result['complete']
        sha=hashlib.sha256((folder/'last.pth').read_bytes()).hexdigest()
        assert sha==audit['checkpoint_sha256'][arm]
        arms[arm]=result['final'];assert arms[arm]['step']==4500
        protocols[arm]=read(folder/'PROTOCOL.json');protocols[arm].pop('arm')
        orders[arm]=read(folder/'EXPOSURES.json')
        assert sizes['arms'][arm]['checkpoint_sha256']==sha
    assert protocols['control']==protocols['native']
    assert orders['control']==orders['native']
    rows=[]
    for ds,tasks in [('second',['new','dem']),('sn7',['new','dem','stable','presence1','presence2','temporal_stable_missing','temporal_presence_flicker'])]:
        for task in tasks:
            values={a:(r[ds]['metrics']['sn7/'+task] if ds=='sn7' else r[ds][task]) for a,r in arms.items()}
            assert len({(v['support'],v['pixels']) for v in values.values()})==1
            for metric in (['f1','recall'] if task in ['new','dem'] else ['false_positive_rate' if task.startswith('temporal_') else 'f1']):
                v={a:r[metric] for a,r in values.items()}
                rows.append(dict(dataset=ds,task=task,metric=metric,values=v,delta_pp=100*(v['native']-v['control'])))
    regional=[]
    for k in arms['control']['sn7']['metrics']:
        if k.startswith('aoi/') and k.endswith('/dem'):
            regional.append(dict(aoi=k.split('/')[1],metrics={a:r['sn7']['metrics'][k] for a,r in arms.items()}))
    assert len(regional)==5
    for arm in arms:
        for k in ['tp','fp','fn','tn','support','pixels']:
            assert sum(v['metrics'][arm][k] for v in regional)==arms[arm]['sn7']['metrics']['sn7/dem'][k]
    # Contextual references prevent a tiny matched-adapter advantage being
    # mistaken for an improvement over ordinary continued training.
    duration=ROOT/'work/temporal_duration_control_20261128_v1/control'
    oldaudit=read(ROOT/'work/temporal_duration_control_audit_20261128_v1/RESULTS.json')
    assert oldaudit['all_three_replays_exact']
    history=read(duration/'history.json')
    ordinary=next(r for r in history if r['step']==4500)
    source=read(ROOT/'work/temporal_split_presence_20261128_v1/control/RESULTS.json')['final']
    assert source==next(r for r in history if r['step']==4000)
    assert hashlib.sha256((duration/'step_4500.pth').read_bytes()).hexdigest()==oldaudit['checkpoint_sha256']['control']['4500']
    oldorders=read(duration/'EXPOSURES.json')
    assert all(orders['control'][k]==oldorders[k][1000:2000] for k in orders['control'])
    references={'source4000':source,'ordinary4500':ordinary,'adapter_control4500':arms['control'],'native4500':arms['native']}
    reference_rows=[]
    for ds,tasks in [('sn7',['new','dem','stable']),('second',['new','dem'])]:
        for task in tasks:
            values={k:(v[ds]['metrics']['sn7/'+task] if ds=='sn7' else v[ds][task]) for k,v in references.items()}
            assert len({(v['support'],v['pixels']) for v in values.values()})==1
            reference_rows.append(dict(dataset=ds,task=task,f1={k:v['f1'] for k,v in values.items()}))
    OUT.mkdir(exist_ok=False)
    result=dict(complete=True,rows=rows,regional=regional,event_sizes=sizes['arms'],contextual_reference_rows=reference_rows,source_sha256=evidence,
        scope='Repeated internal validation and full1024 TRAIN event-size diagnostics; no independent test. Full BANDON endpoint evaluation not performed. No production qualification.',production_qualified=False)
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    body='<meta charset="utf-8"><title>Matched native-feature transfer training</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}td,th{border:1px solid #bbb;padding:8px}table{border-collapse:collapse}</style><h1>Matched native-feature transfer training:500 updates per arm</h1><p>Equal source exposures and original losses; both arms train the same head and zero-initialized adapter; only adapter input features differ; all feature providers and native outputs are frozen. Both endpoints independently replayed. Internal development validation; BANDON full evaluation pending and no production promotion.</p><table><tr><th>Metric</th><th>Control</th><th>Native features</th><th>Difference pp</th></tr>'
    for r in rows:body+=f'<tr><td>{r["dataset"]}/{r["task"]}/{r["metric"]}</td><td>{100*r["values"]["control"]:.3f}%</td><td>{100*r["values"]["native"]:.3f}%</td><td>{r["delta_pp"]:+.3f}</td></tr>'
    body+='</table><h2>Full native known-label presence</h2><p>Separate mask: per-date native labels 0/1, with 255 excluded, matching current presence supervision. Historical metrics above retain their original valid-mask intersection. Values across these masks are not directly comparable.</p><table><tr><th>Split/task/arm</th><th>F1</th><th>Recall</th><th>Precision</th><th>GT support / evaluated pixels</th></tr>'
    for split in ['train','validation']:
        for task in ['presence1','presence2']:
            counts=[sizes['arms'][arm][split]['native_presence_known'][task] for arm in ['control','native']]
            assert counts[0]['support']==counts[1]['support'] and counts[0]['pixels']==counts[1]['pixels']
            for arm,v in zip(['control','native'],counts):
                body+=f'<tr><td>{split}/{task}/{arm}</td><td>{100*v["f1"]:.3f}%</td><td>{100*v["recall"]:.3f}%</td><td>{100*v["precision"]:.3f}%</td><td>{v["support"]} / {v["pixels"]}</td></tr>'
    body+='</table><h2>SN7 event false positives</h2><p>Pixel counts at the unchanged 0.5 threshold. Increased recall must be assessed together with false positives.</p><table><tr><th>Arm/task</th><th>TP</th><th>FP</th><th>Precision</th></tr>'
    for arm in ['control','native']:
        for task in ['new','dem']:
            v=arms[arm]['sn7']['metrics']['sn7/'+task]
            body+=f'<tr><td>{arm}/{task}</td><td>{v["tp"]}</td><td>{v["fp"]}</td><td>{100*v["precision"]:.3f}%</td></tr>'
    body+='</table><h2>Native-scale demolition size strata</h2><p>Original1024 TRAIN and896 validation windows.8-connected valid fragments, not independent buildings. Source polygon scale audit remains a separate diagnostic.</p><table><tr><th>Arm/split/size</th><th>TP</th><th>GT pixels</th><th>Hit fragments</th><th>Native correct</th></tr>'
    for arm in ['control','native']:
        for split in ['train','validation']:
            for bucket in ['1-16','17-64','65-256','257+']:
                v=sizes['arms'][arm][split]['strata']['dem/'+bucket]
                body+=f'<tr><td>{arm}/{split}/{bucket}</td><td>{v["tp"]}</td><td>{v["pixels"]}</td><td>{v["hit_fragments"]}/{v["fragments"]}</td><td>{v["native_correct"]}</td></tr>'
    body+='</table><h2>Regional demolition coverage</h2><table><tr><th>AOI</th><th>Control TP / FP</th><th>Native features TP / FP</th><th>GT support</th></tr>'
    for r in regional:
        c,s=r['metrics']['control'],r['metrics']['native']
        body+=f'<tr><td>{html.escape(r["aoi"])}</td><td>{c["tp"]} / {c["fp"]}</td><td>{s["tp"]} / {s["fp"]}</td><td>{c["support"]}</td></tr>'
    body+='</table><h2>Source and ordinary continuation context</h2><p>Ordinary4500 has the same original source exposures through4500 but continues training the shared FPN. It differs in trainable modules and compute, so this is a contextual baseline, not the isolated adapter-input contrast above. Source4000 has500 fewer updates.</p><table><tr><th>F1</th><th>Source4000</th><th>Ordinary4500</th><th>Adapter control4500</th><th>Native4500</th></tr>'
    for r in reference_rows:
        body+=f'<tr><td>{r["dataset"]}/{r["task"]}</td>'+''.join(f'<td>{100*r["f1"][k]:.3f}%</td>' for k in references)+'</tr>'
    (OUT/'comparison.html').write_text(body+'</table>',encoding='utf8')
    print(json.dumps(dict(complete=True,metrics=len(rows))))


if __name__=='__main__':main()
