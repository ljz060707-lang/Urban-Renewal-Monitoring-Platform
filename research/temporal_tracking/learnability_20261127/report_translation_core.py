"""Matched translation review, gated on independent endpoint and robustness checks."""
import hashlib
import html
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_translation_core_review_20261128_v1'


def main():
    evidence={}
    def read(path):
        raw=path.read_bytes();evidence[str(path.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    audit=read(ROOT/'work/temporal_translation_core_audit_20261128_v1/RESULTS.json')
    assert audit['complete'] and audit['both_endpoint_replays_exact'] and audit['matched_exposures']
    assert read(ROOT/'work/temporal_translation_core_pipeline_20261128_v1/RESULTS.json')['training_and_sn7_second_replays_complete']
    arms={};protocols={};orders={};robust={}
    for arm in ['core_control','translated_core']:
        folder=ROOT/'work/temporal_translation_core_20261128_v1'/arm
        result=read(folder/'RESULTS.json');assert result['complete']
        sha=hashlib.sha256((folder/'last.pth').read_bytes()).hexdigest()
        assert sha==audit['checkpoint_sha256'][arm]['4000']
        arms[arm]=result['final'];assert arms[arm]['step']==4000
        protocols[arm]=read(folder/'PROTOCOL.json');protocols[arm].pop('arm')
        orders[arm]=read(folder/'EXPOSURES.json')
        rf=ROOT/('work/temporal_translation_endpoint_'+arm+'_20261128_v1')
        robust[arm]=read(rf/'RESULTS.json');assert robust[arm]['complete'] and robust[arm]['model_unchanged'] and robust[arm]['same_central_image_pixels']
        assert read(rf/'PROTOCOL.json')['checkpoint_sha256']==sha
    assert protocols['core_control']==protocols['translated_core']
    assert orders['core_control']==orders['translated_core']
    rows=[]
    for ds,tasks in [('second',['new','dem']),('sn7',['new','dem','stable','temporal_stable_missing','temporal_presence_flicker'])]:
        for task in tasks:
            values={a:(r[ds]['metrics']['sn7/'+task] if ds=='sn7' else r[ds][task]) for a,r in arms.items()}
            assert len({(v['support'],v['pixels']) for v in values.values()})==1
            for metric in (['f1','recall'] if task in ['new','dem'] else ['false_positive_rate' if task.startswith('temporal_') else 'f1']):
                v={a:r[metric] for a,r in values.items()}
                rows.append(dict(dataset=ds,task=task,metric=metric,values=v,delta_pp=100*(v['translated_core']-v['core_control'])))
    regional=[]
    for k in arms['core_control']['sn7']['metrics']:
        if k.startswith('aoi/') and k.endswith('/dem'):
            regional.append(dict(aoi=k.split('/')[1],metrics={a:r['sn7']['metrics'][k] for a,r in arms.items()}))
    assert len(regional)==5
    for arm in arms:
        for k in ['tp','fp','fn','tn','support','pixels']:
            assert sum(v['metrics'][arm][k] for v in regional)==arms[arm]['sn7']['metrics']['sn7/dem'][k]
    sensitivity=[]
    for k,v in robust['core_control']['metrics'].items():
        other=robust['translated_core']['metrics'][k]
        assert (v['support'],v['pixels'])==(other['support'],other['pixels'])
        sensitivity.append(dict(key=k,control=v,translated=other,
            control_positive_flip=robust['core_control']['changes'][k+'/positive'],translated_positive_flip=robust['translated_core']['changes'][k+'/positive']))
    OUT.mkdir(exist_ok=False)
    result=dict(complete=True,rows=rows,regional=regional,sensitivity=sensitivity,source_sha256=evidence,
        scope='Repeated internal validation and32 enriched TRAIN crops; no independent test. Full BANDON endpoint evaluation not performed. No production qualification.',production_qualified=False)
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    body='<meta charset="utf-8"><title>Matched translation training</title><style>body{font:16px system-ui;max-width:1200px;margin:40px auto}td,th{border:1px solid #bbb;padding:8px}table{border-collapse:collapse}</style><h1>Matched translation training:500 updates per arm</h1><p>Equal source exposures, central labels and extra forward passes. Both endpoints independently replayed. Internal development validation; BANDON full evaluation pending and no production promotion.</p><table><tr><th>Metric</th><th>Control</th><th>Translated</th><th>Difference pp</th></tr>'
    for r in rows:body+=f'<tr><td>{r["dataset"]}/{r["task"]}/{r["metric"]}</td><td>{100*r["values"]["core_control"]:.3f}%</td><td>{100*r["values"]["translated_core"]:.3f}%</td><td>{r["delta_pp"]:+.3f}</td></tr>'
    body+='</table><h2>TRAIN translation sensitivity</h2><p>Same32 enriched TRAIN crops; these results are not validation accuracy. All fixed offsets reported. Outer reflection padding can affect context.</p><table><tr><th>Offset/task</th><th>Control F1</th><th>Translated F1</th><th>Control GT flip</th><th>Translated GT flip</th></tr>'
    for r in sensitivity:body+=f'<tr><td>{html.escape(r["key"])}</td><td>{r["control"]["f1"]:.4f}</td><td>{r["translated"]["f1"]:.4f}</td><td>{r["control_positive_flip"]["prediction_flip_rate"]:.4f}</td><td>{r["translated_positive_flip"]["prediction_flip_rate"]:.4f}</td></tr>'
    (OUT/'comparison.html').write_text(body+'</table>',encoding='utf8')
    print(json.dumps(dict(complete=True,metrics=len(rows))))


if __name__=='__main__':main()
