"""Serial full BANDON evaluation of matched audited endpoints; never train/restart."""
import json
import subprocess
import sys
import traceback
from pathlib import Path
import train_split_presence as run
m=run.m
OUT=m.ROOT/'work/temporal_split_presence_roof_pipeline_20261128_v1'

def main():
    OUT.mkdir(exist_ok=False);run.base.safe_json.install(m)
    try:
        assert json.loads((m.ROOT/'work/temporal_split_presence_review_pipeline_20261128_v1/RESULTS.json').read_text('utf8'))['complete']
        results={}
        for arm in ['control','split']:
            with (OUT/(arm+'.stdout.log')).open('w',encoding='utf8') as stdout,(OUT/(arm+'.stderr.log')).open('w',encoding='utf8') as stderr:
                child=subprocess.Popen([sys.executable,str(Path(__file__).with_name('evaluate_split_presence_roof.py')),'--arm',arm],cwd=m.ROOT,stdout=stdout,stderr=stderr,creationflags=subprocess.CREATE_NO_WINDOW)
                m.status(OUT,'evaluating',arm=arm,child_pid=child.pid)
                code=child.wait()
                if code:raise RuntimeError(f'{arm} exitcode {code}; no automatic restart')
            r=json.loads((m.ROOT/f'work/temporal_split_presence_roof_{arm}_20261128_v1/RESULTS.json').read_text('utf8'));assert r['complete']
            results[arm]=r
        rows=[]
        for task in ['stable','presence1','presence2','stable_event_false_alarm']:
            c,s=(results[a]['metrics'][task] for a in ['control','split'])
            assert c['support']==s['support'] and c['pixels']==s['pixels']
            metric='false_positive_rate' if task=='stable_event_false_alarm' else 'f1'
            rows.append(dict(task=task,metric=metric,control=c[metric],split=s[metric],delta_pp=100*(s[metric]-c[metric])))
        m.save(OUT/'RESULTS.json',dict(complete=True,arms=results,comparison=rows,production_qualified=False))
        html='<meta charset="utf-8"><h1>Matched full BANDON evaluation</h1><p>12928 corrected validation windows per arm. Roof stability is common visible roof, not verified building identity. No changed-pixel directional accuracy claim; repeated internal development validation.</p><table><tr><th>Metric</th><th>Control</th><th>Split</th><th>Difference pp</th></tr>'
        for r in rows:html+=f'<tr><td>{r["task"]}/{r["metric"]}</td><td>{100*r["control"]:.4f}%</td><td>{100*r["split"]:.4f}%</td><td>{r["delta_pp"]:+.4f}</td></tr>'
        (OUT/'comparison.html').write_text(html+'</table>',encoding='utf8');m.status(OUT,'complete')
    except Exception:
        m.save(OUT/'FAILURE.json',dict(traceback=traceback.format_exc()));m.status(OUT,'failed');raise

if __name__=='__main__':main()
