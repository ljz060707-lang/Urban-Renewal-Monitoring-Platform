"""Read-only monthly annotation context for six selected TRAIN visual cases."""
import json
import shutil
from pathlib import Path
from shapely.ops import unary_union
import audit_fragment_polygons as src

ROOT=src.ROOT
OUT=ROOT/'work/temporal_small_miss_lineage_20261128_v1'

def main():
    OUT.mkdir(exist_ok=False);shutil.copy2(__file__,OUT/'source.py')
    path=ROOT/'work/temporal_small_miss_review_20261128_v1/RESULTS.json'
    prior=json.loads(path.read_text('utf8'));assert prior['complete']
    records=[]
    for i,case in enumerate(prior['cases']):
        p1,p2=case['source']['source_labels']
        matches=case['source']['polygon_matches'];assert len(matches)==1
        ident=matches[0]['source_id'];reference=src.source(p1)[4][ident]
        series=[]
        for p in sorted(Path(p1).parent.glob('*.geojson')):
            assert '_Buildings' in p.name
            _,geoms,ids,tree,byid=src.source(str(p))
            g=byid.get(ident)
            intersections=[reference.intersection(geoms[int(j)]) for j in tree.query(reference)]
            coverage=unary_union(intersections).area/reference.area if intersections else 0.
            same=reference.intersection(g).area/reference.area if g is not None else 0.
            series.append(dict(month='_'.join(p.name.split('_')[2:4]),source=str(p),same_id_present=g is not None,same_id_coverage=float(same),all_ids_coverage=float(coverage)))
        assert any(Path(v['source'])==Path(p1) for v in series)
        assert any(Path(v['source'])==Path(p2) for v in series)
        records.append(dict(case=i,aoi=case['fragment']['aoi'],source_id=ident,before=p1,after=p2,reference_area_pixel_units=float(reference.area),series=series))
        print('CASE',i,'MONTHS',len(series),flush=True)
    assert all(src.digest(p)==h for p,h in src.HASHES.items())
    result=dict(complete=True,cases=records,source_label_sha256=src.HASHES,review_sha256=src.digest(path),scope='Selected TRAIN cases only. Monthly source annotation coverage of fixed before polygon, all IDs and same ID separately. Later labels used only for retrospective evidence review, never model inputs or GT corrections. Reappearance does not prove stable identity, label error or absence of real demolition.',production_qualified=False)
    (OUT/'RESULTS.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    body='<meta charset="utf-8"><h1>Small miss annotation context</h1><p>TRAIN-only selected cases. Fraction of fixed before polygon covered by each monthly label. Reappearance is not proof of label error or physical stability. No GT modifications.</p>'
    for r in records:
        body+=f'<h2>Case {r["case"]}: {r["aoi"]}, ID {r["source_id"]}</h2><table><tr><th>Month</th><th>Same ID present</th><th>Same ID coverage</th><th>All IDs coverage</th></tr>'
        for v in r['series']:body+=f'<tr><td>{v["month"]}</td><td>{v["same_id_present"]}</td><td>{v["same_id_coverage"]:.3f}</td><td>{v["all_ids_coverage"]:.3f}</td></tr>'
        body+='</table>'
    (OUT/'review.html').write_text(body,encoding='utf8')

if __name__=='__main__':main()
