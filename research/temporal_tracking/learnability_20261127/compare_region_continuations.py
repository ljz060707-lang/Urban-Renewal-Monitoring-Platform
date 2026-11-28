"""Matched step and region audit; does not select checkpoints or alter training."""
import hashlib
import json
from pathlib import Path
from summarize_continuation_aois import summarize

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'work/temporal_region_comparison_20261128_v1'


def main():
    OUT.mkdir(exist_ok=True)
    paths = [ROOT/'work'/name/'history.json' for name in
             ('temporal_brightness_long_20261128_v1', 'temporal_region_weight_20261128_v2')]
    histories = [json.loads(p.read_text('utf8')) for p in paths]
    assert [r['updates'] for r in histories[0]] == [r['updates'] for r in histories[1]]
    rows = []
    for control, regional in zip(*histories):
        a, b = control['validation']['metrics'], regional['validation']['metrics']
        for key in a:
            assert a[key]['pixels'] == b[key]['pixels'] and a[key]['support'] == b[key]['support']
        rows.append(dict(step=control['updates'],
            f1_delta={task: b['sn7/'+task]['f1']-a['sn7/'+task]['f1'] for task in ('new','dem','stable')},
            control=summarize(a), regional=summarize(b)))
    final = rows[-1]
    out = dict(scope='Repeated internal validation; descriptive matched comparison, not independent validation',
               input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
               checkpoint_selection=False, rows=rows,
               improving_steps={task:sum(r['f1_delta'][task]>0 for r in rows) for task in ('new','dem','stable')})
    (OUT/'COMPARISON.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    lines=['# Matched regional-weight audit', '', '| Task | AOI | GT pixels | Control TP / FP | Regional TP / FP |', '|---|---|---:|---:|---:|']
    for task in ('new','dem','stable'):
        for a,b in zip(final['control'][task]['regions'],final['regional'][task]['regions']):
            assert a['aoi']==b['aoi']
            lines.append(f"| {task} | {a['aoi']} | {a['support']} | {a['tp']} / {a['fp']} | {b['tp']} / {b['fp']} |")
    lines.extend(['', 'No production promotion. Unchanged validation support verified for every matched checkpoint.',
                  'Next: inspect event-size and observability strata before another loss-weight experiment.'])
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf8')
    print(json.dumps(dict(improving_steps=out['improving_steps'],final_delta=final['f1_delta'])))
    print('\n'.join(lines))


if __name__=='__main__':
    main()
