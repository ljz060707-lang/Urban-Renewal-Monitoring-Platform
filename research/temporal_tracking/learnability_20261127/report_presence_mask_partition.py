"""Exact arithmetic partition of already evaluated native-known and valid masks."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'work/temporal_presence_mask_partition_20261128_v1'

def scores(c):
    tp,fp,fn,tn=(c[k] for k in ['tp','fp','fn','tn'])
    return dict(**c,f1=2*tp/max(2*tp+fp+fn,1),precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),support=tp+fn,pixels=tp+fp+fn+tn)

def main():
    OUT.mkdir(exist_ok=False)
    hashes={}
    def read(p):
        raw=p.read_bytes();hashes[str(p.relative_to(ROOT))]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
    reviewed=read(ROOT/'work/temporal_split_presence_review_20261128_v1/RESULTS.json');assert reviewed['complete']
    results={}
    for arm in ['control','split']:
        historical=read(ROOT/'work/temporal_split_presence_20261128_v1'/arm/'RESULTS.json')['final']['sn7']['metrics']
        full=reviewed['event_sizes'][arm]['validation']['native_presence_known']
        result={}
        for key,v in full.items():
            oldkey='sn7/'+key if '/' not in key else 'aoi/'+key
            known={k:v[k] for k in ['tp','fp','fn','tn']}
            inside={k:historical[oldkey][k] for k in known}
            outside={k:known[k]-inside[k] for k in known}
            assert all(x>=0 for x in outside.values())
            result[key]=dict(all_native_known=scores(known),inside_historical_valid=scores(inside),outside_historical_valid=scores(outside))
        for task in ['presence1','presence2']:
            for mask in ['all_native_known','inside_historical_valid','outside_historical_valid']:
                for k in ['tp','fp','fn','tn','support','pixels']:
                    assert sum(v[mask][k] for key,v in result.items() if key.endswith('/'+task))==result[task][mask][k]
        results[arm]=result
    for task in results['control']:
        for mask in results['control'][task]:
            for k in ['support','pixels']:assert results['control'][task][mask][k]==results['split'][task][mask][k]
    note='Same fixed validation predictions and original labels. Outside historical valid is a mask complement, not solely roof edges: it may include original ambiguity/identity exclusions. Arithmetic decomposition, no model run or threshold choice. Repeated internal validation, no independent test.'
    (OUT/'RESULTS.json').write_text(json.dumps(dict(complete=True,arms=results,source_sha256=hashes,scope=note,production_qualified=False),indent=2),encoding='utf8')
    html='<meta charset="utf-8"><h1>Native presence mask partition</h1><p>'+note+'</p><table><tr><th>Task / mask / arm</th><th>F1</th><th>Precision</th><th>Recall</th><th>GT support</th><th>Pixels</th></tr>'
    for task in ['presence1','presence2']:
        for mask in ['all_native_known','inside_historical_valid','outside_historical_valid']:
            for arm in results:
                v=results[arm][task][mask]
                html+=f'<tr><td>{task}/{mask}/{arm}</td><td>{v["f1"]:.6f}</td><td>{v["precision"]:.6f}</td><td>{v["recall"]:.6f}</td><td>{v["support"]}</td><td>{v["pixels"]}</td></tr>'
                print(task,mask,arm,v)
    (OUT/'review.html').write_text(html+'</table>',encoding='utf8')

if __name__=='__main__':main()
